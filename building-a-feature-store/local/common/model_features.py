"""Shared model contract: feature order + missing-value policy.

Imported by BOTH training/train.py and serving/app.py so the model sees the same
inputs in training and serving (docs/07-serving.md §3).
"""

from __future__ import annotations

import pandas as pd

FEATURE_SERVICE = "fraud_model_v1"
LABEL = "is_fraud"

# Order matters: this is the column order the model is trained with.
MODEL_FEATURES: list[str] = [
    "amount",
    "credit_limit",
    "account_age_days",
    "txn_count_24h",
    "amount_sum_24h",
    "txn_count_7d",
    "amount_avg_30d",
    "amount_std_30d",
    "distinct_merchants_30d",
    "merchant_txn_count_7d",
    "merchant_fraud_rate_30d",
    "txn_count_10m",
    "amount_sum_10m",
    "amount_vs_avg_30d_ratio",
    "amount_zscore_30d",
    "is_foreign_txn",
]

# Streaming counters: "no event in the window" means 0, not unknown.
ZERO_FILL = ["txn_count_10m", "amount_sum_10m"]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the missing-value policy and return columns in model order.

    Other NaNs are kept: HistGradientBoosting handles them natively.
    """
    X = df.reindex(columns=MODEL_FEATURES).apply(pd.to_numeric, errors="coerce").astype("float64")
    X[ZERO_FILL] = X[ZERO_FILL].fillna(0.0)
    return X
