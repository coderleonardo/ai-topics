"""Feature views: groups of features sharing entity + source + schedule (docs/03 §3).

TTL rule of thumb: schedule interval x 2 (daily views -> 2 days).
"""

from datetime import timedelta

from feast import FeatureView, Field
from feast.types import Float64, Int64, String

from data_sources import (
    customer_profile_source,
    customer_realtime_push_source,
    customer_txn_stats_source,
    merchant_risk_source,
)
from entities import customer, merchant

customer_profile_fv = FeatureView(
    name="customer_profile",
    entities=[customer],
    ttl=timedelta(days=365),
    schema=[
        Field(name="home_country", dtype=String, description="ISO country of the card holder"),
        Field(name="credit_limit", dtype=Float64),
        Field(name="account_age_days", dtype=Int64, description="Days since signup, as of snapshot"),
    ],
    source=customer_profile_source,
    online=True,
    owner="fraud-ds@example.com",
    description="Slowly changing customer attributes (daily batch).",
    tags={"domain": "payments", "mode": "batch", "freshness": "daily", "pii": "false", "tier": "gold"},
)

customer_txn_stats_fv = FeatureView(
    name="customer_txn_stats",
    entities=[customer],
    ttl=timedelta(days=2),
    schema=[
        Field(name="txn_count_24h", dtype=Int64, description="# txns in [D-1d, D)"),
        Field(name="amount_sum_24h", dtype=Float64, description="Sum of amounts in [D-1d, D)"),
        Field(name="txn_count_7d", dtype=Int64, description="# txns in [D-7d, D)"),
        Field(name="amount_avg_30d", dtype=Float64, description="Mean amount in [D-30d, D)"),
        Field(name="amount_std_30d", dtype=Float64, description="Std of amount in [D-30d, D)"),
        Field(name="distinct_merchants_30d", dtype=Int64, description="# distinct merchants in [D-30d, D)"),
    ],
    source=customer_txn_stats_source,
    online=True,
    owner="fraud-ds@example.com",
    description="Customer spending behaviour aggregates (daily batch snapshots).",
    tags={"domain": "payments", "mode": "batch", "freshness": "daily", "pii": "false", "tier": "gold"},
)

merchant_risk_fv = FeatureView(
    name="merchant_risk",
    entities=[merchant],
    ttl=timedelta(days=2),
    schema=[
        Field(name="merchant_txn_count_7d", dtype=Int64),
        Field(
            name="merchant_fraud_rate_30d",
            dtype=Float64,
            description="Fraud rate over [D-37d, D-7d): label-delayed to avoid leakage",
        ),
    ],
    source=merchant_risk_source,
    online=True,
    owner="fraud-ds@example.com",
    description="Merchant risk aggregates (daily batch, label-delayed).",
    tags={"domain": "payments", "mode": "batch", "freshness": "daily", "pii": "false", "tier": "gold"},
)

customer_realtime_fv = FeatureView(
    name="customer_realtime",
    entities=[customer],
    ttl=timedelta(minutes=10),
    schema=[
        Field(name="txn_count_10m", dtype=Int64, description="# txns in [t-10m, t], incl. current"),
        Field(name="amount_sum_10m", dtype=Float64, description="Sum of amounts in [t-10m, t], incl. current"),
    ],
    source=customer_realtime_push_source,
    online=True,
    owner="fraud-ds@example.com",
    description="Short-window counters updated by the stream processor (push).",
    tags={"domain": "payments", "mode": "streaming", "freshness": "seconds", "pii": "false", "tier": "gold"},
)
