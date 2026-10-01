"""CritiQ v2 inference API (FastAPI, port 7860).

All model execution goes through :class:`critiq_models.runtime.ModelBundle`,
the same code ``critiq-main`` uses in ``hub_local`` mode. The API never makes
FULL / CLASS-ONLY / BYPASS decisions; ``infer_cycle`` returns the MLP priority for
every actor and the Guard in ``critiq-main`` decides whether to use it.

The Tier-2 classifier is the Trace Transformer when the model repo has ``seq/``;
it reads each actor's ``tokens``. A request without them is rejected with HTTP 422.

Auth: when ``PRIVATE_SPACE=1`` every request must carry
``Authorization: Bearer <token>`` (Hugging Face validates the token for private
Spaces). If ``API_TOKEN`` is set the bearer value must equal it.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException

from .critiq_models.runtime import MissingComponent, ModelBundle
from .loader import load_bundle
from .schemas import (
    ClassifyRequest,
    ClassifyResponse,
    FingerprintRequest,
    FingerprintResponse,
    HealthResponse,
    InferCycleRequest,
    InferCycleResponse,
    PolicyRequest,
    PolicyResponse,
)

STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN201
    bundle, repo = load_bundle()  # fail fast: an exception here stops the Space
    STATE["bundle"], STATE["repo"] = bundle, repo
    yield
    STATE.clear()


app = FastAPI(title="CritiQ v2 API", version="2.0.0", lifespan=lifespan)


def check_auth(authorization: str | None = Header(default=None)) -> None:
    if os.environ.get("PRIVATE_SPACE") != "1" and not os.environ.get("API_TOKEN"):
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    expected = os.environ.get("API_TOKEN")
    if expected and authorization.removeprefix("Bearer ").strip() != expected:
        raise HTTPException(status_code=403, detail="invalid token")


def bundle() -> ModelBundle:
    b = STATE.get("bundle")
    if b is None:
        raise HTTPException(status_code=503, detail="models not loaded")
    return b


def _missing(e: MissingComponent) -> HTTPException:
    return HTTPException(status_code=503, detail=f"model component not loaded: {e}")


def _invalid(e: ValueError) -> HTTPException:
    return HTTPException(status_code=422, detail=str(e))


@app.get("/health", response_model=HealthResponse)
def health() -> dict[str, Any]:
    b = bundle()
    return {"status": "ok", "model_revision": b.revision, "model_repo": STATE.get("repo", ""),
            "components": b.components}


@app.get("/v1/spec", dependencies=[Depends(check_auth)])
def spec() -> dict[str, Any]:
    return bundle().spec()


@app.post("/v1/classify", response_model=ClassifyResponse, response_model_by_alias=True,
          dependencies=[Depends(check_auth)])
def classify(req: ClassifyRequest) -> dict[str, Any]:
    b = bundle()
    try:
        actors = b.classify([a.model_dump() for a in req.actors]) if req.actors else []
    except MissingComponent as e:
        raise _missing(e) from e
    except ValueError as e:
        raise _invalid(e) from e
    return {"model_revision": b.revision, "actors": actors}


@app.post("/v1/fingerprint", response_model=FingerprintResponse, dependencies=[Depends(check_auth)])
def fingerprint(req: FingerprintRequest) -> dict[str, Any]:
    b = bundle()
    try:
        return {"model_revision": b.revision, **b.fingerprint(req.system_stats)}
    except MissingComponent as e:
        raise _missing(e) from e


@app.post("/v1/policy", response_model=PolicyResponse, dependencies=[Depends(check_auth)])
def policy(req: PolicyRequest) -> dict[str, Any]:
    b = bundle()
    try:
        acts = [{"actor_id": a.actor_id, "class": a.class_, "confidence": a.confidence} for a in req.actors]
        return {"model_revision": b.revision, "actors": b.policy(req.fingerprint, acts)}
    except MissingComponent as e:
        raise _missing(e) from e


@app.post("/v1/infer_cycle", response_model=InferCycleResponse, response_model_by_alias=True,
          dependencies=[Depends(check_auth)])
def infer_cycle(req: InferCycleRequest) -> dict[str, Any]:
    b = bundle()
    try:
        return b.infer_cycle(req.cycle_idx, req.system_stats, [a.model_dump() for a in req.actors])
    except MissingComponent as e:
        raise _missing(e) from e
    except ValueError as e:
        raise _invalid(e) from e
