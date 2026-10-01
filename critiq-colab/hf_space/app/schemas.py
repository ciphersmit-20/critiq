"""Request/response models. Wrong feature-vector lengths are rejected with HTTP 422."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

from .critiq_models.feature_spec import (
    ACTOR_FEATURES,
    FINGERPRINT_DIM,
    N_CLASSES,
    N_PRIORITIES,
    SEQ_LEN,
    SYSTEM_STATS,
    TOKEN_FIELDS,
)

ActorVector = Annotated[list[float], Field(min_length=len(ACTOR_FEATURES), max_length=len(ACTOR_FEATURES))]
SystemVector = Annotated[list[float], Field(min_length=len(SYSTEM_STATS), max_length=len(SYSTEM_STATS))]
Fingerprint = Annotated[list[float], Field(min_length=FINGERPRINT_DIM, max_length=FINGERPRINT_DIM)]
TokenRow = Annotated[list[int], Field(min_length=len(TOKEN_FIELDS), max_length=len(TOKEN_FIELDS))]
TokenRows = Annotated[list[TokenRow], Field(max_length=SEQ_LEN)]


class ActorIn(BaseModel):
    """One actor: its 12 features and, for the Trace Transformer, its recent request tokens
    (up to SEQ_LEN rows of [op, size, jump, gap] ids, oldest first)."""

    actor_id: int
    features: ActorVector
    tokens: TokenRows | None = None


class ClassifyRequest(BaseModel):
    actors: list[ActorIn]


class ActorClassOut(BaseModel):
    actor_id: int
    class_: int = Field(alias="class")
    confidence: float
    margin: float
    probabilities: Annotated[list[float], Field(min_length=N_CLASSES, max_length=N_CLASSES)]
    priority: int | None = None
    priority_probabilities: list[float] | None = None

    model_config = {"populate_by_name": True}


class ClassifyResponse(BaseModel):
    model_revision: str
    actors: list[ActorClassOut]


class FingerprintRequest(BaseModel):
    system_stats: SystemVector


class FingerprintOut(BaseModel):
    fingerprint: Fingerprint
    recon_error: float
    mahalanobis: float
    nearest_cluster: int
    pred_p99_log: float
    ood_flags: dict[str, bool]


class FingerprintResponse(FingerprintOut):
    model_revision: str


class PolicyActorIn(BaseModel):
    actor_id: int
    class_: int = Field(alias="class", ge=0, lt=N_CLASSES)
    confidence: float = Field(ge=0.0, le=1.0)

    model_config = {"populate_by_name": True}


class PolicyRequest(BaseModel):
    fingerprint: Fingerprint
    actors: list[PolicyActorIn]


class PolicyActorOut(BaseModel):
    actor_id: int
    priority: int = Field(ge=0, lt=N_PRIORITIES)
    probabilities: Annotated[list[float], Field(min_length=N_PRIORITIES, max_length=N_PRIORITIES)]


class PolicyResponse(BaseModel):
    model_revision: str
    actors: list[PolicyActorOut]


class InferCycleRequest(BaseModel):
    cycle_idx: int
    system_stats: SystemVector | None = None
    actors: list[ActorIn]


class InferCycleResponse(BaseModel):
    cycle_idx: int
    model_revision: str
    actors: list[ActorClassOut]
    fingerprint: FingerprintOut | None


class HealthResponse(BaseModel):
    status: str
    model_revision: str
    model_repo: str
    components: dict[str, bool]
