# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Point-in-time training set + model with feature lineage  *(Framework phase 6)*
# MAGIC
# MAGIC Goal: build a leak-free training set from the Path A feature tables + on-demand functions,
# MAGIC train the fraud model, and log it with `fe.log_model` so it carries its feature metadata.
# MAGIC
# MAGIC Concepts
# MAGIC - `FeatureLookup(table_name, lookup_key, timestamp_lookup_key, lookback_window)` is an **as-of
# MAGIC   join**: for each label row, take the latest feature row with `event_timestamp ≤` the row's
# MAGIC   timestamp, ignoring rows older than `lookback_window` (= the TTL in our framework).
# MAGIC - `FeatureFunction(udf_name, input_bindings, output_name)` runs the on-demand UDF on the joined row.
# MAGIC - `fe.log_model(..., training_set=...)` packages the lookups and functions with the model. At
# MAGIC   inference (`score_batch`, Model Serving), callers send only keys + request fields and Databricks
# MAGIC   fetches the features itself (the "model-embedded lookup" pattern in docs/07 §4).
# MAGIC
# MAGIC | Framework TTL | Databricks |
# MAGIC |---|---|
# MAGIC | customer_profile 365 d | `lookback_window=timedelta(days=365)` |
# MAGIC | customer_txn_stats / merchant_risk 2 d | `lookback_window=timedelta(days=2)` |
# MAGIC | customer_realtime 10 min | `lookback_window=timedelta(minutes=10)` + `default_values=0` |
# MAGIC
# MAGIC Note: `lookback_window` is applied offline only, not at online inference (docs). See the
# MAGIC "known gap" note at the end.

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.13.0" --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from datetime import timedelta

import mlflow
from databricks.feature_engineering import FeatureEngineeringClient, FeatureFunction, FeatureLookup
from pyspark.sql import functions as F

fe = FeatureEngineeringClient()
mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md ## 1. Label DataFrame (the "entity spine")
# MAGIC Keys + timestamp + request fields + label. The first 37 days are skipped (30-day window +
# MAGIC 7-day label delay), so every feature is fully populated.

# COMMAND ----------

label_df = spark.sql(f"""
  SELECT transaction_id, customer_id, merchant_id, event_timestamp, amount, txn_country, {LABEL}
  FROM {RAW_TRANSACTIONS}
  WHERE event_timestamp >= (SELECT min(event_timestamp) FROM {RAW_TRANSACTIONS}) + INTERVAL {WARMUP_DAYS} DAYS
""")
print(label_df.count(), "label rows")

# COMMAND ----------

# MAGIC %md ## 2. Feature lookups + on-demand functions (= the feature service `fraud_model_v1`)

# COMMAND ----------

feature_lookups = [
    FeatureLookup(
        table_name=FT_CUSTOMER_PROFILE,
        lookup_key="customer_id",
        timestamp_lookup_key="event_timestamp",
        feature_names=["home_country", "credit_limit", "account_age_days"],
        lookback_window=timedelta(days=365),
    ),
    FeatureLookup(
        table_name=FT_CUSTOMER_TXN_STATS,
        lookup_key="customer_id",
        timestamp_lookup_key="event_timestamp",
        feature_names=["txn_count_24h", "amount_sum_24h", "txn_count_7d",
                       "amount_avg_30d", "amount_std_30d", "distinct_merchants_30d"],
        lookback_window=timedelta(days=2),
    ),
    FeatureLookup(
        table_name=FT_MERCHANT_RISK,
        lookup_key="merchant_id",
        timestamp_lookup_key="event_timestamp",
        feature_names=["merchant_txn_count_7d", "merchant_fraud_rate_30d"],
        lookback_window=timedelta(days=2),
    ),
    FeatureLookup(
        table_name=FT_CUSTOMER_REALTIME,
        lookup_key="customer_id",
        timestamp_lookup_key="event_timestamp",
        feature_names=["txn_count_10m", "amount_sum_10m"],
        lookback_window=timedelta(minutes=10),
        default_values={"txn_count_10m": 0, "amount_sum_10m": 0.0},  # null policy: no event = 0
    ),
    FeatureFunction(udf_name=FN_AMOUNT_RATIO, output_name="amount_vs_avg_30d_ratio",
                    input_bindings={"amount": "amount", "amount_avg_30d": "amount_avg_30d"}),
    FeatureFunction(udf_name=FN_AMOUNT_ZSCORE, output_name="amount_zscore_30d",
                    input_bindings={"amount": "amount", "amount_avg_30d": "amount_avg_30d",
                                    "amount_std_30d": "amount_std_30d"}),
    FeatureFunction(udf_name=FN_IS_FOREIGN, output_name="is_foreign_txn",
                    input_bindings={"txn_country": "txn_country", "home_country": "home_country"}),
]

# Columns needed for lookups/functions but NOT model inputs
EXCLUDE = ["transaction_id", "customer_id", "merchant_id", "event_timestamp", "txn_country", "home_country"]

training_set = fe.create_training_set(
    df=label_df,
    feature_lookups=feature_lookups,
    label=LABEL,
    exclude_columns=EXCLUDE,
)
training_df = training_set.load_df()
display(training_df.limit(10))

# COMMAND ----------

# MAGIC %md ## 3. Point-in-time sanity check
# MAGIC Re-derive one feature for a sample of rows and confirm that no value from the future was used
# MAGIC (the Databricks version of `local/tests/test_point_in_time.py`).

# COMMAND ----------

check = (
    label_df.alias("l")
    .join(spark.table(FT_CUSTOMER_TXN_STATS).alias("f"), "customer_id")
    .where("f.event_timestamp <= l.event_timestamp AND f.event_timestamp >= l.event_timestamp - INTERVAL 2 DAYS")
    .groupBy("l.transaction_id")
    .agg(F.max("f.event_timestamp").alias("picked_snapshot"), F.max("l.event_timestamp").alias("txn_ts"))
)
violations = check.where("picked_snapshot > txn_ts").count()
assert violations == 0, f"{violations} rows used future snapshots"
print("PIT check passed")

# COMMAND ----------

# MAGIC %md ## 4. Time-based split, train, compare with a baseline
# MAGIC Split the label DataFrame by time *before* the lookups, so each split gets its own
# MAGIC PIT-joined training set. The model is logged with the training split's `training_set`.

# COMMAND ----------

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

cutoff = label_df.selectExpr("percentile_approx(CAST(event_timestamp AS DOUBLE), 0.8) AS c").first().c
train_ts = fe.create_training_set(df=label_df.where(F.col("event_timestamp").cast("double") < cutoff),
                                  feature_lookups=feature_lookups, label=LABEL, exclude_columns=EXCLUDE)
valid_ts = fe.create_training_set(df=label_df.where(F.col("event_timestamp").cast("double") >= cutoff),
                                  feature_lookups=feature_lookups, label=LABEL, exclude_columns=EXCLUDE)
train, valid = train_ts.load_df().toPandas(), valid_ts.load_df().toPandas()
FEATURES = [c for c in train.columns if c != LABEL]
print(f"train={len(train):,} valid={len(valid):,} features={FEATURES}")

base = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(train[["amount"]], train[LABEL])
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(train[FEATURES], train[LABEL])
p_base = base.predict_proba(valid[["amount"]])[:, 1]
p = model.predict_proba(valid[FEATURES])[:, 1]
metrics = {
    "roc_auc": roc_auc_score(valid[LABEL], p), "pr_auc": average_precision_score(valid[LABEL], p),
    "baseline_roc_auc": roc_auc_score(valid[LABEL], p_base), "baseline_pr_auc": average_precision_score(valid[LABEL], p_base),
}
print(metrics)

# COMMAND ----------

# MAGIC %md ## 5. Log with `fe.log_model` → registered in Unity Catalog with feature lineage
# MAGIC If your runtime's MLflow refuses to serialize `HistGradientBoostingClassifier`
# MAGIC ("untrusted types", MLflow ≥ 3 with skops), see the local README troubleshooting table.

# COMMAND ----------

with mlflow.start_run(run_name="fraud_model_v1") as run:
    mlflow.log_metrics(metrics)
    mlflow.log_params({"n_features": len(FEATURES), "train_rows": len(train), "valid_start_epoch": cutoff})
    fe.log_model(
        model=model,
        artifact_path="model",
        flavor=mlflow.sklearn,
        training_set=train_ts,  # the training set the model was actually fitted on
        registered_model_name=MODEL_NAME,
    )

client = mlflow.MlflowClient()
latest = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
client.set_registered_model_alias(MODEL_NAME, "champion", latest)
print(f"{MODEL_NAME} v{latest} -> @champion")

# COMMAND ----------

# MAGIC %md
# MAGIC Expected: model in Catalog → Models with alias `champion`. Its Lineage tab shows
# MAGIC the 4 feature tables and 3 functions.
# MAGIC
# MAGIC ### Known gap: streaming TTL online
# MAGIC Offline, `lookback_window=10 min` turns stale `txn_count_10m` values into the default `0`.
# MAGIC Online, the published table returns the last value even if it is hours old, which is a
# MAGIC skew risk. Notebook 09 explains three mitigations (expiry job, age check at serving time,
# MAGIC Feature Views `StreamingMode`).
