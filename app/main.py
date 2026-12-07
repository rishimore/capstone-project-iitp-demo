"""FastAPI service (Part E task 1).

Run from the repository root:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000

The two saved pipelines are loaded once at start-up. Each starts with
FunctionTransformer(build_features, kw_args={"freq_counts": <training counts>}), so a request goes through
exactly the feature code used in training; the restaurant frequency counts come from inside the pickled
step and are never recomputed from request data (no training-serving skew).
"""
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from enum import Enum
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from mlops.monitoring import METRICS, log_prediction
from src.cleaning import CITIES
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLS, build_features, sha256_file

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
EXPERIMENT_LOG = "experiments/experiment_log.csv"
CHROMA_DIR = "chroma_store"

STATE = {}


def _version(name, path):
    return f"{name}@sha256:{sha256_file(path)[:12]}"


def load_models():
    """Load everything from models/ once. Raises if the pipelines do not start with build_features."""
    eta = joblib.load(ETA_PATH)
    cancel = joblib.load(CANCEL_PATH)
    for name, pipe in [("eta", eta), ("cancel", cancel)]:
        first = pipe.steps[0][1]
        if getattr(first, "func", None) is not build_features:
            raise RuntimeError(f"{name} pipeline does not start with build_features")
    with open(THRESHOLD_PATH, encoding="utf-8") as f:
        thr = json.load(f)
    final = pd.read_csv(EXPERIMENT_LOG).set_index("run_id").loc["FINAL"]
    STATE.update({
        "eta": eta, "cancel": cancel, "threshold": float(thr["threshold"]),
        "eta_name": type(eta.steps[-1][1]).__name__, "cancel_name": type(cancel.steps[-1][1]).__name__,
        "eta_version": _version("eta-" + type(eta.steps[-1][1]).__name__.lower(), ETA_PATH),
        "cancel_version": _version("cancel-" + type(cancel.steps[-1][1]).__name__.lower(), CANCEL_PATH),
        # 90% interval half-width from the cross-validated RMSE, logged as the ETA confidence value
        "eta_interval_90": 1.645 * float(final["cv_rmse_mean"]),
        "support_index": os.path.isdir(CHROMA_DIR) and bool(os.listdir(CHROMA_DIR)),
    })


@asynccontextmanager
async def lifespan(app):
    load_models()
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API (synthetic capstone)", version="1.0.0", lifespan=lifespan)


# ------------------------------------------------------------------ request / response schemas
class Weather(str, Enum):
    clear = "clear"
    rain = "rain"
    heavy_rain = "heavy_rain"


# A complete test-set order, shown as the example body in /docs
EXAMPLE_ORDER = {"restaurant_id": 61, "order_ts": "2026-01-22 18:56", "city": "Hyderabad", "items": 3,
                 "order_value_inr": 566.0, "distance_km": 3.63, "rider_load": 1, "weather": "rain",
                 "payment_mode": "card", "promo_used": 0}


class OrderRequest(BaseModel):
    """The fields known when the estimate is produced. prep_time_min is not accepted (decision D4)."""
    model_config = {"extra": "forbid", "json_schema_extra": {"examples": [EXAMPLE_ORDER]}}

    restaurant_id: int = Field(ge=1, le=240)
    order_ts: str = Field(description="YYYY-MM-DD HH:MM[:SS]", examples=["2026-01-22 18:56"])
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0, le=100000)
    distance_km: float = Field(ge=0, le=50)
    rider_load: float = Field(ge=0, le=20)
    weather: Weather
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def _ts(cls, v):
        try:
            datetime.fromisoformat(v)
        except ValueError as e:
            raise ValueError("order_ts must be ISO format, for example 2026-03-01 19:30") from e
        return v


assert sorted(CITIES) == sorted(OrderRequest.model_fields["city"].annotation.__args__)


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class AskRequest(BaseModel):
    model_config = {"extra": "forbid",
                    "json_schema_extra": {"examples": [{"question": "How long do I have to report a missing item?"}]}}
    question: str = Field(min_length=1, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: dict = Field(description="injection levels, harmful-content category, similarity-threshold decision, "
                                         "output-guard actions (whichever stages ran)")


class MessageResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: Literal["ok"]


class InfoResponse(BaseModel):
    models: dict
    request_fields: list[str]
    feature_step: str
    numeric_features: list[str]
    categorical_features: list[str]
    not_accepted: list[str]


class MetricsResponse(BaseModel):
    predictions_total: int
    errors_total: int
    cancel_flagged_share_last_100: float
    latency_count: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_p99_ms: float | None


def to_frame(req: OrderRequest):
    row = req.model_dump()
    row["weather"] = row["weather"].value
    return pd.DataFrame([row], columns=RAW_INPUT_COLS)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:
        METRICS.record_error()
        raise
    if response.status_code >= 400:
        METRICS.record_error()
    return response


# ------------------------------------------------------------------ endpoints
@app.get("/", response_model=MessageResponse)
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API (synthetic data). See /docs."}


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/info", response_model=InfoResponse)
def info():
    return {
        "models": {
            "eta": {"name": STATE["eta_name"], "version": STATE["eta_version"], "target": "delivery_time_min"},
            "cancel_risk": {"name": STATE["cancel_name"], "version": STATE["cancel_version"],
                            "target": "cancelled", "threshold": STATE["threshold"]},
            "support": {"retrieval_index_available": STATE["support_index"]},
        },
        "request_fields": RAW_INPUT_COLS,
        "feature_step": "build_features (same function as training, first step of both pipelines)",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "not_accepted": ["prep_time_min (only known after the food is ready)", "refund_issued (post-outcome)"],
    }


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    eta = float(STATE["eta"].predict(to_frame(req))[0])
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(ms)
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 4), round(STATE["eta_interval_90"], 3), ms)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk", response_model=CancelResponse)
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(to_frame(req))[0, 1])
    flag = int(p >= STATE["threshold"])
    ms = (time.perf_counter() - t0) * 1000
    METRICS.record_prediction(ms, flagged=flag)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], flag, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"],
            "model_version": STATE["cancel_version"]}


@app.post("/support/ask", response_model=AskResponse)
def support_ask(req: AskRequest):
    """Input guard -> similarity-threshold guard -> retrieval and generation -> output guard."""
    from app.rag import REFUSAL
    from guardrails.input_guard import check_harm, check_injection
    from guardrails.output_guard import clean_output

    t0 = time.perf_counter()
    q = req.question
    decisions = {}

    def done(answer, refused, sources, top_similarity=None):
        ms = (time.perf_counter() - t0) * 1000
        METRICS.record_prediction(ms)
        log_prediction("/support/ask", "rag:" + decisions.get("backend", "none"),
                       "refused" if refused else "answered", top_similarity, ms)
        return {"answer": answer, "refused": refused, "sources": sources, "guardrails": decisions}

    inj = check_injection(q)
    decisions["injection"] = inj
    if inj["blocked"]:
        return done(REFUSAL, True, [])
    harm = check_harm(q)
    decisions["harmful_content"] = {"category": harm["category"], "action": harm["action"]}
    if harm["response"] is not None:
        return done(harm["response"], True, [])

    if not STATE["support_index"]:
        decisions["threshold_guard"] = "retrieval index unavailable (chroma_store missing) - refused"
        return done(REFUSAL, True, [])
    from app import llm
    from app.rag import answer
    decisions["backend"] = llm.backend()
    res = answer(q)
    decisions["threshold_guard"] = {"top_similarity": round(res["top_similarity"], 4),
                                    "passed": not res["refused"]}
    text, actions = clean_output(res["answer"])
    decisions["output_guard"] = actions or ["nothing to mask"]
    return done(text, res["refused"], res["doc_ids"], round(res["top_similarity"], 4))


@app.exception_handler(KeyError)
async def missing_state(request, exc):
    return JSONResponse(status_code=503, content={"detail": "models not loaded"})
