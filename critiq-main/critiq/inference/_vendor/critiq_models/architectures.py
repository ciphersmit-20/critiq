"""Model architectures shared by training (Colab), serving (HF Space) and
``hub_local`` inference in ``critiq-main``. No training loops live here.

* :class:`TraceTransformer` — a small GPT-style (causal) Transformer over an actor's
  recent requests. Each request is four categorical tokens whose embeddings are
  summed. Trained generatively to predict the next request, then a head on the
  last position gives the actor's class.
* :class:`BetaVAE` — encoder 60→128→64→(μ32, logvar32), decoder 32→64→128→60,
  auxiliary head 32→32→1 predicting log1p(next-cycle P99 latency). ReLU.
* :class:`PolicyMLP` — 38→64→32→4 (priority logits; softmax gives probabilities).
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .feature_spec import (
    FINGERPRINT_DIM,
    N_CLASSES,
    N_PRIORITIES,
    POLICY_FEATURES,
    SEQ_LEN,
    SYSTEM_STATS,
    TOKEN_VOCAB,
)

VAE_INPUT_DIM = len(SYSTEM_STATS)
POLICY_INPUT_DIM = len(POLICY_FEATURES)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class TraceTransformer(nn.Module):
    """Causal Transformer over request tokens: next-request prediction + actor class.

    Input ``tokens``: integer tensor ``(batch, seq_len, 4)``, left-padded with the
    pad id of each field. Padding is an ordinary token (it tells the model the
    window held fewer requests), so no padding mask is needed.
    """

    def __init__(self, seq_len: int = SEQ_LEN, d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 d_ff: int = 128, dropout: float = 0.1, vocab: tuple[int, ...] = TOKEN_VOCAB,
                 n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.vocab = tuple(int(v) for v in vocab)
        self.field_emb = nn.ModuleList([nn.Embedding(v + 1, d_model) for v in self.vocab])
        self.pos_emb = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.next_heads = nn.ModuleList([nn.Linear(d_model, v) for v in self.vocab])
        self.cls_head = nn.Linear(d_model, n_classes)
        self.register_buffer("causal", torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1),
                             persistent=False)

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        """Hidden state per position, ``(batch, seq_len, d_model)``."""
        tokens = tokens.long()
        x = self.pos_emb.weight[: tokens.shape[1]].unsqueeze(0)
        for i, emb in enumerate(self.field_emb):
            x = x + emb(tokens[..., i])
        length = tokens.shape[1]
        return self.norm(self.encoder(x, mask=self.causal[:length, :length]))

    def next_logits(self, h: torch.Tensor) -> list[torch.Tensor]:
        """Per field, logits for the request that follows each position."""
        return [head(h) for head in self.next_heads]

    def class_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Class logits from the last position (the most recent request)."""
        return self.cls_head(h[:, -1])

    def forward(self, tokens: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        h = self.hidden(tokens)
        return self.next_logits(h), self.class_logits(h)

    @torch.no_grad()
    def predict_proba(self, tokens: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.class_logits(self.hidden(tokens)), dim=-1)


def next_request_loss(logits: list[torch.Tensor], tokens: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Generative loss: cross-entropy of each request given the ones before it.

    Position ``t`` predicts request ``t + 1``; pairs whose input is padding are
    skipped. Returns ``(total, per-field losses)``.
    """
    tokens = tokens.long()
    target = tokens[:, 1:]
    real = tokens[:, :-1, 0] < logits[0].shape[-1]  # input position holds a real request
    per_field = []
    for i, lg in enumerate(logits):
        per_field.append(F.cross_entropy(lg[:, :-1][real], target[..., i][real]))
    return torch.stack(per_field).sum(), per_field


class BetaVAE(nn.Module):
    """beta-VAE over the 60 system statistics with an auxiliary P99 head."""

    def __init__(self, input_dim: int = VAE_INPUT_DIM, latent_dim: int = FINGERPRINT_DIM) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, input_dim)
        )
        self.aux_head = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training forward pass: (reconstruction, μ, logvar, aux prediction)."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode(z), mu, logvar, self.aux_head(z).squeeze(-1)

    @torch.no_grad()
    def infer(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Deterministic inference on standardised input: uses μ as the fingerprint."""
        mu, logvar = self.encode(x)
        recon = self.decode(mu)
        return {
            "mu": mu,
            "logvar": logvar,
            "recon_error": ((recon - x) ** 2).mean(dim=-1),
            "pred_p99_log": self.aux_head(mu).squeeze(-1),
        }


def vae_loss(
    recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
    aux_pred: torch.Tensor, aux_y: torch.Tensor, beta: float, lam: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss = MSE + β·KL + λ·Huber (batch means; KL summed over latent dims)."""
    mse = F.mse_loss(recon, x)
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1)).mean()
    huber = F.huber_loss(aux_pred, aux_y) if lam > 0 else torch.zeros((), device=x.device)
    total = mse + beta * kl + lam * huber
    return total, {"mse": float(mse), "kl": float(kl), "huber": float(huber), "total": float(total)}


def kl_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean KL divergence per latent dimension (for counting active units)."""
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(dim=0)


class PolicyMLP(nn.Module):
    """Priority policy: 38 policy features → logits over P0..P3."""

    def __init__(self, input_dim: int = POLICY_INPUT_DIM, n_out: int = N_PRIORITIES) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, n_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)


def build_model(kind: str, config: dict[str, Any]) -> nn.Module:
    """Instantiate an architecture from its saved ``config.json``."""
    if kind == "seq":
        return TraceTransformer(
            int(config.get("seq_len", SEQ_LEN)), int(config.get("d_model", 64)), int(config.get("n_heads", 4)),
            int(config.get("n_layers", 2)), int(config.get("d_ff", 128)), float(config.get("dropout", 0.1)),
            tuple(config.get("vocab", TOKEN_VOCAB)), int(config.get("n_classes", N_CLASSES)),
        )
    if kind == "vae":
        return BetaVAE(int(config.get("input_dim", VAE_INPUT_DIM)), int(config.get("latent_dim", FINGERPRINT_DIM)))
    if kind == "mlp":
        return PolicyMLP(int(config.get("input_dim", POLICY_INPUT_DIM)), int(config.get("n_out", N_PRIORITIES)))
    raise ValueError(f"unknown model kind {kind!r}")
