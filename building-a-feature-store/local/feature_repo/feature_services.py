"""Feature services: the versioned set of features one model consumes (docs/03 §6).

Training (get_historical_features) and serving (get_online_features) both read
through `fraud_model_v1`, so the model always sees the same features.
"""

from feast import FeatureService

from features import customer_profile_fv, customer_realtime_fv, customer_txn_stats_fv, merchant_risk_fv
from on_demand import txn_request_features

fraud_model_v1 = FeatureService(
    name="fraud_model_v1",
    features=[
        customer_profile_fv,
        customer_txn_stats_fv,
        merchant_risk_fv,
        customer_realtime_fv,
        txn_request_features,
    ],
    owner="fraud-ds@example.com",
    description="All features used by fraud_model (v1).",
    tags={"model": "fraud_model", "stage": "production"},
)
