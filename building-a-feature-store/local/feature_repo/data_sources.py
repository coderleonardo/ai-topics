"""Data sources: where Feast reads feature values from (offline store = Parquet files).

The Parquet files are produced by pipelines/build_features.py (our Transformation layer).
"""

from pathlib import Path

from feast import FileSource, PushSource, RequestSource, Field
from feast.types import Float64, String

FEATURES_DIR = Path(__file__).resolve().parents[1] / "data" / "features"

customer_profile_source = FileSource(
    name="customer_profile_source",
    path=str(FEATURES_DIR / "customer_profile.parquet"),
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Daily customer profile snapshots.",
)

customer_txn_stats_source = FileSource(
    name="customer_txn_stats_source",
    path=str(FEATURES_DIR / "customer_txn_stats.parquet"),
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Daily snapshots of customer transaction aggregates, window [D-w, D).",
)

merchant_risk_source = FileSource(
    name="merchant_risk_source",
    path=str(FEATURES_DIR / "merchant_risk.parquet"),
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Daily merchant aggregates; fraud rate uses labels older than 7 days.",
)

# Streaming feature: historical values (backfill / logged stream) live in a file,
# fresh values are PUSHED by the stream processor (streaming/push_events.py).
customer_realtime_batch_source = FileSource(
    name="customer_realtime_batch_source",
    path=str(FEATURES_DIR / "customer_realtime.parquet"),
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

customer_realtime_push_source = PushSource(
    name="customer_realtime_push",
    batch_source=customer_realtime_batch_source,
    description="Short-window counters emitted by the stream processor after each transaction.",
)

# Request data: only exists at prediction time (the transaction being scored).
txn_request = RequestSource(
    name="txn_request",
    schema=[
        Field(name="amount", dtype=Float64),
        Field(name="txn_country", dtype=String),
    ],
    description="Fields of the authorization request.",
)
