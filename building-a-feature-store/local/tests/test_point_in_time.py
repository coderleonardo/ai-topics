"""Training (offline path): Feast point-in-time join must never return future values (docs/05 §6)."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from feast import Entity, FeatureStore, FeatureView, Field, FileSource, ValueType
from feast.types import Float64

T = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def store(tmp_path):
    (tmp_path / "feature_store.yaml").write_text(
        "project: pit_test\nprovider: local\n"
        f"registry: {tmp_path / 'registry.db'}\n"
        "offline_store:\n  type: file\n"
        f"online_store:\n  type: sqlite\n  path: {tmp_path / 'online.db'}\n"
        "entity_key_serialization_version: 3\n"
    )
    feats = pd.DataFrame(
        {
            "customer_id": [42, 42, 42],
            "event_timestamp": [T - timedelta(days=1), T - timedelta(hours=1), T + timedelta(hours=1)],
            "amount_avg_30d": [40.0, 41.5, 999.0],  # 999 is in the FUTURE relative to T
            "created_timestamp": [T] * 3,
        }
    )
    feats["event_timestamp"] = feats["event_timestamp"].astype("datetime64[us, UTC]")
    feats["created_timestamp"] = feats["created_timestamp"].astype("datetime64[us, UTC]")
    path = tmp_path / "stats.parquet"
    feats.to_parquet(path)

    customer = Entity(name="customer", join_keys=["customer_id"], value_type=ValueType.INT64)
    fv = FeatureView(
        name="stats",
        entities=[customer],
        ttl=timedelta(days=2),
        schema=[Field(name="amount_avg_30d", dtype=Float64)],
        source=FileSource(path=str(path), timestamp_field="event_timestamp",
                          created_timestamp_column="created_timestamp"),
    )
    fs = FeatureStore(repo_path=str(tmp_path))
    fs.apply([customer, fv])
    return fs


def _get(store, ts):
    entity_df = pd.DataFrame({"customer_id": [42], "event_timestamp": [pd.Timestamp(ts)]})
    return store.get_historical_features(entity_df=entity_df, features=["stats:amount_avg_30d"]).to_df()


def test_future_value_is_never_used(store):
    assert _get(store, T)["amount_avg_30d"].iloc[0] == pytest.approx(41.5)


def test_value_at_exact_timestamp_is_used(store):
    assert _get(store, T + timedelta(hours=1))["amount_avg_30d"].iloc[0] == pytest.approx(999.0)


def test_value_older_than_ttl_is_null(store):
    assert pd.isna(_get(store, T + timedelta(hours=1, days=2, minutes=1))["amount_avg_30d"].iloc[0])


def test_before_any_value_is_null(store):
    assert pd.isna(_get(store, T - timedelta(days=3))["amount_avg_30d"].iloc[0])
