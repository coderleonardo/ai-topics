"""Serving (online path): API contract, TTL enforcement, null policy, logging (docs/07)."""

import json
import time
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from common.model_features import MODEL_FEATURES
from serving import app as app_module
from streaming.push_events import SlidingWindowCounter


class FakeModel:
    def __init__(self, p):
        self.p, self.seen = p, None

    def predict_proba(self, X):
        self.seen = X
        return np.array([[1 - self.p, self.p]])


class FakeFetcher:
    def __init__(self, features=None, fail=False):
        self.features, self.fail = features or {}, fail

    def fetch(self, row):
        if self.fail:
            raise ConnectionError("redis down")
        return dict(self.features)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "LOG_PATH", tmp_path / "served.jsonl")

    def make(p=0.9, features=None, fail=False):
        app_module.STATE.update(fetcher=FakeFetcher(features, fail), model=FakeModel(p), model_uri="models:/fake@test")
        return TestClient(app_module.app)

    yield make
    app_module.STATE.clear()


TXN = {"transaction_id": "t1", "customer_id": 42, "merchant_id": 7, "amount": 900.0, "txn_country": "us"}


@pytest.mark.parametrize("p,decision", [(0.95, "block"), (0.6, "review"), (0.1, "approve")])
def test_predict_decision(client, p, decision):
    with client(p=p) as c:
        r = c.post("/predict", json=TXN)
    assert r.status_code == 200
    assert r.json()["decision"] == decision


def test_predict_applies_training_null_policy_and_order(client):
    with client(features={"txn_count_10m": None, "amount_avg_30d": 50.0}) as c:
        r = c.post("/predict", json=TXN)
        model = app_module.STATE["model"]
    assert list(model.seen.columns) == MODEL_FEATURES
    assert model.seen["txn_count_10m"].iloc[0] == 0  # zero-filled like in training
    assert model.seen["amount"].iloc[0] == 900.0  # request data reaches the model
    assert r.json()["features"]["amount_avg_30d"] == 50.0


def test_served_vectors_are_logged(client):
    with client() as c:
        c.post("/predict", json=TXN)
    rec = json.loads(app_module.LOG_PATH.read_text().splitlines()[0])
    assert rec["transaction_id"] == "t1" and "fraud_probability" in rec


def test_store_outage_returns_503(client):
    with client(fail=True) as c:
        assert c.post("/predict", json=TXN).status_code == 503


def test_invalid_request_rejected(client):
    with client() as c:
        assert c.post("/predict", json={**TXN, "amount": -1}).status_code == 422


def test_fetcher_enforces_ttl():
    now = time.time()

    class FakeResp:
        def to_dict(self, include_event_timestamps=False):
            return {
                "txn_count_10m": [5], "txn_count_10m__ts": [int(now - 3600)],  # 1h old > 10 min TTL
                "amount_avg_30d": [40.0], "amount_avg_30d__ts": [int(now - 3600)],  # within 2d TTL
                "is_foreign_txn": [1], "is_foreign_txn__ts": [0],  # on-demand: no TTL
            }

    proj = lambda name, feats: SimpleNamespace(name=name, features=[SimpleNamespace(name=f) for f in feats])  # noqa: E731
    store = SimpleNamespace(
        get_feature_service=lambda n: SimpleNamespace(feature_view_projections=[
            proj("customer_realtime", ["txn_count_10m"]),
            proj("customer_txn_stats", ["amount_avg_30d"]),
            proj("txn_request_features", ["is_foreign_txn"]),
        ]),
        get_feature_view=lambda n: {
            "customer_realtime": SimpleNamespace(ttl=timedelta(minutes=10)),
            "customer_txn_stats": SimpleNamespace(ttl=timedelta(days=2)),
        }[n],
        get_online_features=lambda **kw: FakeResp(),
    )
    out = app_module.FeatureFetcher(store).fetch({"customer_id": 1}, now=now)
    assert out == {"txn_count_10m": None, "amount_avg_30d": 40.0, "is_foreign_txn": 1}


def test_stream_window_counter():
    from datetime import datetime, timezone

    w = SlidingWindowCounter(timedelta(minutes=10))
    t = datetime(2026, 11, 1, tzinfo=timezone.utc)
    assert w.add(1, t, 10.0) == (1, 10.0)
    assert w.add(1, t + timedelta(minutes=5), 5.0) == (2, 15.0)
    assert w.add(1, t + timedelta(minutes=12), 1.0) == (2, 6.0)  # first event expired
    assert w.add(2, t, 3.0) == (1, 3.0)  # keys are independent
