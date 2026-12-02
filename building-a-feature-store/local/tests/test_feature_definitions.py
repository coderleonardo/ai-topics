"""Registry contract: definitions follow the framework's governance rules (docs/08)."""

import numpy as np
import pandas as pd
import pytest

from common.model_features import MODEL_FEATURES, ZERO_FILL, prepare_features
from feature_services import fraud_model_v1
from features import customer_profile_fv, customer_realtime_fv, customer_txn_stats_fv, merchant_risk_fv
from on_demand import txn_request_features

FEATURE_VIEWS = [customer_profile_fv, customer_txn_stats_fv, merchant_risk_fv, customer_realtime_fv]
REQUEST_FIELDS = {"amount", "txn_country"}


@pytest.mark.parametrize("fv", FEATURE_VIEWS, ids=lambda f: f.name)
def test_feature_views_are_governed(fv):
    assert fv.owner, "owner is mandatory"
    assert fv.description, "description is mandatory"
    assert fv.ttl and fv.ttl.total_seconds() > 0, "TTL is mandatory"
    assert {"domain", "mode", "tier", "pii"} <= set(fv.tags)


def test_feature_service_covers_every_model_feature():
    served = {f.name for proj in fraud_model_v1.feature_view_projections for f in proj.features}
    missing = set(MODEL_FEATURES) - served - REQUEST_FIELDS
    assert not missing, f"model features not provided by the feature service: {missing}"


def test_feature_names_unique_across_views():
    names = [f.name for fv in FEATURE_VIEWS for f in fv.schema]
    assert len(names) == len(set(names))


def _udf(df):
    return txn_request_features.feature_transformation.udf(df)


def test_on_demand_features_values():
    out = _udf(pd.DataFrame({
        "amount": [100.0, 50.0],
        "amount_avg_30d": [25.0, np.nan],
        "amount_std_30d": [10.0, np.nan],
        "home_country": ["BR", "BR"],
        "txn_country": ["US", "BR"],
    }))
    assert out["amount_vs_avg_30d_ratio"].tolist() == [4.0, -1.0]
    assert out["amount_zscore_30d"].tolist() == [7.5, -1.0]
    assert out["is_foreign_txn"].tolist() == [1, 0]


def test_on_demand_handles_zero_and_missing_home():
    out = _udf(pd.DataFrame({
        "amount": [10.0], "amount_avg_30d": [0.0], "amount_std_30d": [0.0],
        "home_country": [None], "txn_country": ["US"],
    }))
    assert out.iloc[0].to_dict() == {"amount_vs_avg_30d_ratio": -1.0, "amount_zscore_30d": -1.0, "is_foreign_txn": 0}


def test_prepare_features_order_and_null_policy():
    X = prepare_features(pd.DataFrame([{"amount": 10.0, "txn_count_10m": None, "extra": 1}]))
    assert list(X.columns) == MODEL_FEATURES
    assert (X[ZERO_FILL] == 0).all().all()
    assert X["amount_avg_30d"].isna().all()  # other NaNs are left for the model
