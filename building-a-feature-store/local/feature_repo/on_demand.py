"""On-demand feature view: computed at request time AND re-run identically offline.

The same UDF runs inside get_historical_features (training) and
get_online_features (serving), which is what removes training-serving skew.
Imports live inside the function so the serialized UDF is self-contained.
"""

import pandas as pd
from feast import Field
from feast.on_demand_feature_view import on_demand_feature_view
from feast.types import Float64, Int64

from data_sources import txn_request
from features import customer_profile_fv, customer_txn_stats_fv


@on_demand_feature_view(
    sources=[customer_txn_stats_fv, customer_profile_fv, txn_request],
    schema=[
        Field(name="amount_vs_avg_30d_ratio", dtype=Float64),
        Field(name="amount_zscore_30d", dtype=Float64),
        Field(name="is_foreign_txn", dtype=Int64),
    ],
    mode="pandas",
    description="Compares the request with the customer's stored behaviour.",
    owner="fraud-ds@example.com",
    tags={"domain": "payments", "mode": "on_demand"},
)
def txn_request_features(inputs: pd.DataFrame) -> pd.DataFrame:
    import numpy as np
    import pandas as pd

    out = pd.DataFrame(index=inputs.index)
    amount = inputs["amount"].astype("float64")
    avg = inputs["amount_avg_30d"].astype("float64").replace(0.0, np.nan)
    std = inputs["amount_std_30d"].astype("float64").replace(0.0, np.nan)
    # -1.0 = "not computable" (no history); the same sentinel is used offline and online
    out["amount_vs_avg_30d_ratio"] = (amount / avg).fillna(-1.0).astype("float64")
    out["amount_zscore_30d"] = ((amount - avg) / std).fillna(-1.0).astype("float64")
    home = inputs["home_country"].astype("string")
    out["is_foreign_txn"] = (
        (inputs["txn_country"].astype("string") != home) & home.notna()
    ).fillna(False).astype("int64")
    return out
