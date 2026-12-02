"""Transformation layer: window edges, label delay and snapshot boundaries (docs/04, docs/05)."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from pipelines.build_features import LABEL_DELAY_DAYS, build_features

D = datetime(2026, 11, 20, tzinfo=timezone.utc)  # a snapshot boundary (midnight UTC)


def _txn(tid, cid, mid, amount, ts, fraud=0):
    return dict(transaction_id=tid, customer_id=cid, merchant_id=mid, amount=amount,
                txn_country="BR", channel="pos", event_timestamp=ts, is_fraud=fraud)


@pytest.fixture()
def features(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame([dict(customer_id=1, home_country="BR", credit_limit=1000.0,
                       signup_timestamp=D - timedelta(days=400))]).to_parquet(raw / "customers.parquet")
    pd.DataFrame([dict(merchant_id=10, category="grocery", country="BR", is_risky=False)]).to_parquet(
        raw / "merchants.parquet")
    txns = [
        _txn("a", 1, 10, 10.0, D - timedelta(days=40)),  # starts the data range
        _txn("b", 1, 10, 20.0, D - timedelta(hours=23)),  # inside 24h window of snapshot D
        _txn("c", 1, 10, 30.0, D - timedelta(days=3)),  # inside 7d/30d, outside 24h
        _txn("d", 1, 10, 999.0, D),  # exactly AT the snapshot: must be excluded from snapshot D
        _txn("e", 1, 10, 50.0, D + timedelta(minutes=5)),  # realtime window test
        _txn("f", 1, 10, 60.0, D + timedelta(minutes=12)),
        # labels: fraud 3 days before D (too recent to be known) and 10 days before D (known)
        _txn("g", 1, 10, 5.0, D - timedelta(days=3, hours=1), fraud=1),
        _txn("h", 1, 10, 5.0, D - timedelta(days=10), fraud=1),
        _txn("i", 1, 10, 5.0, D - timedelta(days=11), fraud=0),
        _txn("z", 1, 10, 1.0, D + timedelta(days=1, hours=6)),  # ends the data range mid-day
    ]
    df = pd.DataFrame(txns)
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True).astype("datetime64[us, UTC]")
    df.to_parquet(raw / "transactions.parquet")
    out = tmp_path / "features"
    build_features(raw, out)
    return {n: pd.read_parquet(out / f"{n}.parquet") for n in
            ["customer_profile", "customer_txn_stats", "merchant_risk", "customer_realtime"]}


def _at(df, ts):
    return df[df.event_timestamp == pd.Timestamp(ts)].iloc[0]


def test_snapshot_excludes_events_at_or_after_snapshot_time(features):
    row = _at(features["customer_txn_stats"], D)
    assert row.txn_count_24h == 1  # only "b"; "d" (at D) is excluded
    assert row.amount_sum_24h == pytest.approx(20.0)
    assert 999.0 not in [row.amount_sum_24h]


def test_window_lengths(features):
    row = _at(features["customer_txn_stats"], D)
    assert row.txn_count_7d == 3  # b, c, g


def test_no_snapshot_in_the_future_or_from_partial_day(features):
    last_event = D + timedelta(days=1, hours=6)
    for name in ("customer_profile", "customer_txn_stats", "merchant_risk"):
        assert features[name].event_timestamp.max() <= pd.Timestamp(last_event)
        assert features[name].event_timestamp.max() == pd.Timestamp(D + timedelta(days=1))


def test_label_derived_feature_is_delayed(features):
    row = _at(features["merchant_risk"], D)
    # window [D-37d, D-7d): sees "h" (fraud) and "i" (legit) and "a" (40d ago is outside) -> 1/2
    assert LABEL_DELAY_DAYS == 7
    assert row.merchant_fraud_rate_30d == pytest.approx(0.5)


def test_realtime_window_includes_current_event(features):
    rt = features["customer_realtime"].set_index("event_timestamp")
    assert rt.loc[pd.Timestamp(D + timedelta(minutes=5)), "txn_count_10m"] == 2  # d + e
    assert rt.loc[pd.Timestamp(D + timedelta(minutes=12)), "txn_count_10m"] == 2  # e + f (d is 12 min old)


def test_profile_account_age(features):
    assert _at(features["customer_profile"], D).account_age_days == 400
