"""Model-serving API.

Loads whichever version currently holds the `champion` alias in the MLflow
registry. `POST /admin/reload` picks up a newly promoted version without a
restart. Prometheus metrics are exposed at `/metrics`.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .data import FEATURES, validate
from .train import CHAMPION, MODEL_NAME

logger = logging.getLogger("churn.serve")
DEFAULT_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))

PREDICTIONS = Counter("churn_predictions_total", "Predictions served", ["model_version", "label"])
LATENCY = Histogram("churn_predict_latency_seconds", "Prediction latency",
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
ERRORS = Counter("churn_predict_errors_total", "Prediction errors", ["kind"])


class Customer(BaseModel):
    tenure_months: float = Field(..., ge=0, le=120)
    monthly_charges: float = Field(..., ge=0, le=5000)
    support_tickets_90d: int = Field(..., ge=0, le=100)
    logins_30d: float = Field(..., ge=0, le=1000)
    seats: int = Field(..., ge=1, le=10000)
    price_increase_pct: float = Field(..., ge=0, le=100)
    nps_score: float = Field(..., ge=-100, le=100)
    contract_type: Literal["month_to_month", "annual", "two_year"]
    plan_tier: Literal["basic", "pro", "enterprise"]
    region: Literal["na", "emea", "apac", "latam"]
    payment_method: Literal["card", "invoice", "bank_transfer"]


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_band: Literal["low", "medium", "high"]
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


class ModelHolder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.version: str | None = None
        self.loaded_at: float | None = None
        self.model_type: str | None = None
        self.threshold = DEFAULT_THRESHOLD

    def load(self) -> None:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
        with self._lock:
            self.model, self.version = model, str(mv.version)
            self.model_type = mv.tags.get("model_type")
            # the threshold tuned at training time travels with the model version
            self.threshold = float(mv.tags.get("decision_threshold", DEFAULT_THRESHOLD))
            self.loaded_at = time.time()
        logger.info("loaded %s v%s (%s)", MODEL_NAME, mv.version, self.model_type)

    def predict(self, frame: pd.DataFrame) -> tuple[list[float], str]:
        with self._lock:
            if self.model is None:
                raise RuntimeError("no model loaded")
            return self.model.predict_proba(frame[FEATURES])[:, 1].tolist(), str(self.version)


holder = ModelHolder()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        holder.load()
    except Exception as exc:  # service still starts; /health reports not ready
        logger.warning("no champion model available at startup: %s", exc)
    yield


app = FastAPI(title="Churn Model Serving", version="1.0.0", lifespan=lifespan)


def _band(p: float) -> Literal["low", "medium", "high"]:
    return "high" if p >= 0.6 else "medium" if p >= 0.3 else "low"


def _score(customers: list[Customer]) -> list[Prediction]:
    frame = pd.DataFrame([c.model_dump() for c in customers])
    report = validate(frame, require_target=False)
    if not report.passed:
        ERRORS.labels("validation").inc()
        raise HTTPException(422, report.errors)
    start = time.perf_counter()
    try:
        probs, version = holder.predict(frame)
    except RuntimeError:
        ERRORS.labels("not_ready").inc()
        raise HTTPException(503, "model not loaded") from None
    LATENCY.observe(time.perf_counter() - start)
    out = []
    for p in probs:
        will = p >= holder.threshold
        PREDICTIONS.labels(version, "churn" if will else "retain").inc()
        out.append(Prediction(churn_probability=round(p, 4), will_churn=will,
                              risk_band=_band(p), model_version=version))
    return out


@app.get("/health")
def health() -> dict:
    ready = holder.model is not None
    return {"status": "ok" if ready else "not_ready", "model_version": holder.version}


@app.get("/model-info")
def model_info() -> dict:
    if holder.model is None:
        raise HTTPException(503, "model not loaded")
    return {"name": MODEL_NAME, "alias": CHAMPION, "version": holder.version,
            "model_type": holder.model_type, "loaded_at": holder.loaded_at,
            "decision_threshold": holder.threshold, "features": FEATURES}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    return _score([customer])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest) -> list[Prediction]:
    return _score(req.customers)


@app.post("/admin/reload")
def reload_model() -> dict:
    try:
        holder.load()
    except Exception as exc:
        raise HTTPException(503, f"reload failed: {exc}") from None
    return {"reloaded": True, "version": holder.version}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
