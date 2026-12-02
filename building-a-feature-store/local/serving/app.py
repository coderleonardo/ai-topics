"""Phase 8: real-time fraud scoring service (FastAPI + Feast online store + MLflow model).

Request flow (docs/07-serving.md §2):
  POST /predict {transaction_id, customer_id, merchant_id, amount, txn_country}
    -> store.get_online_features(feature_service=fraud_model_v1, entity_rows=[...])
    -> enforce per-feature-view TTL using the returned event timestamps
    -> prepare_features() (same missing-value policy as training)
    -> model.predict_proba -> decision
    -> append the served vector to data/logs/served_features.jsonl (monitoring/skew)

Run:
  uvicorn serving.app:app --port 8000          (from local/)
Env:
  FEAST_REPO_PATH       default: <local>/feature_repo
  FEAST_FS_YAML         optional alternative feature_store yaml (docker uses feature_store.docker.yaml)
  MLFLOW_TRACKING_URI   default: http://localhost:5000
  MODEL_URI             default: models:/fraud_model@champion
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

LOCAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOCAL_DIR))
from common.model_features import FEATURE_SERVICE, MODEL_FEATURES, prepare_features  # noqa: E402

LOG_PATH = Path(os.getenv("SERVED_LOG_PATH", LOCAL_DIR / "data" / "logs" / "served_features.jsonl"))
BLOCK_THRESHOLD, REVIEW_THRESHOLD = 0.8, 0.5


class Transaction(BaseModel):
    transaction_id: str = Field(examples=["live-0001"])
    customer_id: int = Field(examples=[42])
    merchant_id: int = Field(examples=[7])
    amount: float = Field(gt=0, examples=[899.9])
    txn_country: str = Field(min_length=2, max_length=2, examples=["US"])


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: str
    model_uri: str
    feature_service: str
    features: dict[str, float | None]
    latency_ms: dict[str, float]


class FeatureFetcher:
    """Wraps Feast online retrieval + TTL enforcement (Feast's online read does not apply TTL)."""

    def __init__(self, store):
        self.store = store
        self.service = store.get_feature_service(FEATURE_SERVICE)
        self.ttl_by_feature: dict[str, float] = {}
        for proj in self.service.feature_view_projections:
            try:
                fv = store.get_feature_view(proj.name)
            except Exception:  # on-demand views have no TTL
                continue
            if fv.ttl and fv.ttl.total_seconds() > 0:
                for f in proj.features:
                    self.ttl_by_feature[f.name] = fv.ttl.total_seconds()

    def fetch(self, row: dict[str, Any], now: float | None = None) -> dict[str, Any]:
        now = now or time.time()
        resp = self.store.get_online_features(features=self.service, entity_rows=[row])
        data = resp.to_dict(include_event_timestamps=True)
        out: dict[str, Any] = {}
        for name, values in data.items():
            if name.endswith("__ts"):
                continue
            value = values[0]
            ts = data.get(f"{name}__ts", [0])[0]
            ttl = self.ttl_by_feature.get(name)
            if ttl is not None and value is not None and ts and now - ts > ttl:
                value = None  # expired: behave like the offline PIT join (null beyond TTL)
            out[name] = value
        return out


def decide(p: float) -> str:
    return "block" if p >= BLOCK_THRESHOLD else "review" if p >= REVIEW_THRESHOLD else "approve"


def log_served(record: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _load_dependencies():
    import mlflow
    from feast import FeatureStore

    repo = os.getenv("FEAST_REPO_PATH", str(LOCAL_DIR / "feature_repo"))
    yaml_file = os.getenv("FEAST_FS_YAML")
    store = FeatureStore(repo_path=repo, fs_yaml_file=Path(yaml_file) if yaml_file else None)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    model_uri = os.getenv("MODEL_URI", "models:/fraud_model@champion")
    model = mlflow.sklearn.load_model(model_uri)
    return FeatureFetcher(store), model, model_uri


STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "fetcher" not in STATE:  # tests inject fakes before startup
        STATE["fetcher"], STATE["model"], STATE["model_uri"] = _load_dependencies()
    yield


app = FastAPI(title="Fraud scoring service", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_uri": STATE.get("model_uri"), "feature_service": FEATURE_SERVICE}


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction) -> Prediction:
    t0 = time.perf_counter()
    row = {
        "customer_id": txn.customer_id,
        "merchant_id": txn.merchant_id,
        "amount": txn.amount,
        "txn_country": txn.txn_country.upper(),
    }
    try:
        features = STATE["fetcher"].fetch(row)
    except Exception as exc:  # online store down: fail loudly, never score on garbage
        raise HTTPException(status_code=503, detail=f"feature store unavailable: {exc}") from exc
    t1 = time.perf_counter()

    frame = pd.DataFrame([{**features, **row}])
    X = prepare_features(frame)
    proba = float(STATE["model"].predict_proba(X)[:, 1][0])
    t2 = time.perf_counter()

    vector = {k: (None if pd.isna(v) else float(v)) for k, v in X.iloc[0].items()}
    log_served(
        {
            "served_at": datetime.now(timezone.utc).isoformat(),
            "transaction_id": txn.transaction_id,
            "customer_id": txn.customer_id,
            "merchant_id": txn.merchant_id,
            "fraud_probability": proba,
            **vector,
        }
    )
    return Prediction(
        transaction_id=txn.transaction_id,
        fraud_probability=round(proba, 6),
        decision=decide(proba),
        model_uri=STATE["model_uri"],
        feature_service=FEATURE_SERVICE,
        features={k: vector[k] for k in MODEL_FEATURES},
        latency_ms={"features": round((t1 - t0) * 1e3, 2), "model": round((t2 - t1) * 1e3, 2)},
    )
