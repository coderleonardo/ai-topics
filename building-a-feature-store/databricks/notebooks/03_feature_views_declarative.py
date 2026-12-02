# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Path B: Feature Views (declarative features)  *(Framework phases 5–7)*
# MAGIC
# MAGIC Goal: define the same aggregations declaratively and let Databricks build and run
# MAGIC the pipelines (batch, incremental and streaming), materialize them, and join them point-in-time
# MAGIC for training.
# MAGIC
# MAGIC Concepts
# MAGIC - A `Feature` = source (`DeltaTableSource`, `StreamSource`, `RequestSource`, …) + entity +
# MAGIC   timeseries column + function (`AggregationFunction(op, window)`, `ColumnSelection`, `CustomUDF`).
# MAGIC - You describe *what* (e.g. "sum of amount over a rolling 7-day window"). Databricks generates the
# MAGIC   *how* (pipelines, backfills, incremental updates). This is a managed feature store, unlike
# MAGIC   Path A / Feast, where you write the pipelines.
# MAGIC - Docs call Feature Views the recommended authoring strategy for new projects.
# MAGIC
# MAGIC | Path A (notebook 02) | Path B (this notebook) |
# MAGIC |---|---|
# MAGIC | You write Spark SQL + jobs | You declare features; Databricks runs pipelines |
# MAGIC | Feature table (Delta + PK) | Feature (UC object) + materialized tables |
# MAGIC | `FeatureLookup` / `create_training_set(feature_lookups=…)` | `create_training_set(features=…)` |
# MAGIC | `publish_table` | `materialize_features(online_config=…)` |
# MAGIC
# MAGIC Note: Don't mix Feature Views with `FeatureLookup`/`FeatureFunction` in the same training set or
# MAGIC feature spec. Pick one path per model.
# MAGIC
# MAGIC Requirements: serverless or DBR 17.0 ML+, `databricks-feature-engineering>=0.16.0`.
# MAGIC Privileges: `CREATE FEATURE` on the schema (register), `READ FEATURE` (train), `MANAGE` (materialize).
# MAGIC
# MAGIC > Verification status: constructors and `create_feature` / `create_training_set(features=…)` /
# MAGIC > `log_model` follow the docs (checked 2026-12-01). The exact signatures of
# MAGIC > `materialize_features`, `OfflineStoreConfig` and the import path of `CronSchedule` were **not
# MAGIC > confirmed** in the docs we read. Check the
# MAGIC > [Feature Views API reference](https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-views-api-reference)
# MAGIC > before running section 5.

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.16.0" --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from datetime import timedelta

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    AggregationFunction,
    Avg,
    Count,
    DeltaTableSource,
    Feature,
    RollingWindow,
    StddevSamp,
    Sum,
)

fe = FeatureEngineeringClient()
txn_source = DeltaTableSource(catalog_name=CATALOG, schema_name=SCHEMA, table_name="raw_transactions")

# COMMAND ----------

# MAGIC %md ## 1. Declare the customer aggregations
# MAGIC `RollingWindow(window_duration=…)` = exactly the last N units before each lookup time,
# MAGIC computed by Databricks. Compare with Path A, where we approximated long windows with daily
# MAGIC snapshots (`[D − w, D)`). Both are valid. Rolling is fresher, snapshots are cheaper.

# COMMAND ----------

def customer_agg(op, window, name, description):
    return Feature(
        source=txn_source,
        entity=["customer_id"],
        timeseries_column="event_timestamp",
        function=AggregationFunction(op, RollingWindow(window_duration=window)),
        name=name,
        description=description,
    )


customer_features = [
    customer_agg(Count(input="transaction_id"), timedelta(days=1), "fv_txn_count_24h", "# txns, rolling 24h"),
    customer_agg(Sum(input="amount"), timedelta(days=1), "fv_amount_sum_24h", "Sum of amounts, rolling 24h"),
    customer_agg(Count(input="transaction_id"), timedelta(days=7), "fv_txn_count_7d", "# txns, rolling 7d"),
    customer_agg(Avg(input="amount"), timedelta(days=30), "fv_amount_avg_30d", "Mean amount, rolling 30d"),
    customer_agg(StddevSamp(input="amount"), timedelta(days=30), "fv_amount_std_30d", "Std amount, rolling 30d"),
    customer_agg(Count(input="transaction_id"), timedelta(minutes=10), "fv_txn_count_10m", "# txns, rolling 10 min"),
]

merchant_features = [
    Feature(
        source=txn_source,
        entity=["merchant_id"],
        timeseries_column="event_timestamp",
        function=AggregationFunction(Count(input="transaction_id"), RollingWindow(window_duration=timedelta(days=7))),
        name="fv_merchant_txn_count_7d",
        description="# txns at merchant, rolling 7d",
    ),
    # Label-delayed fraud rate: window of 30 days that ENDS 7 days before the lookup time.
    # `delay` shifts the window end back (RollingWindow(window_duration, delay=None, start_time=None)).
    Feature(
        source=txn_source,
        entity=["merchant_id"],
        timeseries_column="event_timestamp",
        function=AggregationFunction(
            Avg(input="is_fraud"),
            RollingWindow(window_duration=timedelta(days=30), delay=timedelta(days=LABEL_DELAY_DAYS)),
        ),
        name="fv_merchant_fraud_rate_30d",
        description="Fraud rate over [t-37d, t-7d): label-delayed",
    ),
]

# COMMAND ----------

# MAGIC %md ## 2. Register the features in Unity Catalog
# MAGIC `register_feature` validates the definition and stores it as a governed UC object
# MAGIC (it appears in Catalog Explorer with lineage to `raw_transactions`).

# COMMAND ----------

registered = []
for f in customer_features + merchant_features:
    try:
        registered.append(fe.register_feature(feature=f, catalog_name=CATALOG, schema_name=SCHEMA))
        print("registered", f.name)
    except Exception as e:  # already exists → fetch it
        print(f"{f.name}: {e.__class__.__name__}: using existing definition")
        registered.append(fe.get_feature(full_name=f"{FQ}.{f.name}"))

# COMMAND ----------

# MAGIC %md ## 3. Point-in-time training set from Feature Views
# MAGIC The labeled DataFrame must contain the entity columns, the timeseries column and the
# MAGIC label. Databricks computes each aggregation as of each row's `event_timestamp`, which is
# MAGIC the PIT guarantee.

# COMMAND ----------

labeled_df = spark.sql(f"""
  SELECT customer_id, merchant_id, event_timestamp, amount, {LABEL}
  FROM {RAW_TRANSACTIONS}
  WHERE event_timestamp >= (SELECT min(event_timestamp) FROM {RAW_TRANSACTIONS}) + INTERVAL {WARMUP_DAYS} DAYS
""")

training_set = fe.create_training_set(df=labeled_df, features=registered, label=LABEL)
training_df = training_set.load_df()
display(training_df.limit(10))

# COMMAND ----------

# MAGIC %md ## 4. Train and log (lineage to the Feature Views is recorded)

# COMMAND ----------

import mlflow
from sklearn.ensemble import HistGradientBoostingClassifier

mlflow.set_registry_uri("databricks-uc")
pdf = training_df.toPandas().sort_values("event_timestamp")
X = pdf.drop(columns=[LABEL, "customer_id", "merchant_id", "event_timestamp"])
y = pdf[LABEL]
model_fv = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(X, y)

with mlflow.start_run(run_name="fraud_model_feature_views"):
    fe.log_model(
        model=model_fv,
        artifact_path="model",
        flavor=mlflow.sklearn,
        training_set=training_set,
        registered_model_name=f"{FQ}.fraud_model_fv",
    )

# COMMAND ----------

# MAGIC %md ## 5. Materialize offline + online  Note: verify signatures first
# MAGIC Materialization makes Databricks run the pipelines on a schedule and keep the results in an
# MAGIC offline Delta table and/or the online store (Lakebase). Requires the online store from
# MAGIC notebook 07 (`fe.create_online_store`). Features from the same source should be
# MAGIC materialized in one call.

# COMMAND ----------

RUN_MATERIALIZATION = False  # flip after checking the API reference

if RUN_MATERIALIZATION:
    # Import path below is an assumption, so check the API reference.
    from databricks.feature_engineering.entities import CronSchedule, OfflineStoreConfig, OnlineStoreConfig

    fe.materialize_features(
        features=registered,
        offline_config=OfflineStoreConfig(catalog_name=CATALOG, schema_name=SCHEMA, table_name_prefix="fv_mat"),
        online_config=OnlineStoreConfig(
            catalog_name=CATALOG, schema_name=SCHEMA, table_name_prefix="fv_online", online_store_name=ONLINE_STORE
        ),
        trigger=CronSchedule(quartz_cron_expression="0 15 0 * * ?", timezone_id="UTC"),
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ### Streaming variant (sub-second freshness)
# MAGIC For the 10-minute counter in production you would read the transactions stream and
# MAGIC materialize online only (streaming features cannot use `offline_config`):
# MAGIC ```python
# MAGIC from databricks.feature_engineering.entities import StreamingMode
# MAGIC fe.materialize_features(features=[txn_count_10m], online_config=OnlineStoreConfig(...), trigger=StreamingMode())
# MAGIC ```
# MAGIC With a `DeltaTableSource`, streaming requires CDF on the source (enabled in notebook 01) and
# MAGIC supports only bounded `RollingWindow`s. A Kafka `StreamSource` gives sub-second updates.
# MAGIC
# MAGIC ### Serving Feature Views
# MAGIC - Model Serving: serve `fraud_model_fv` exactly as in notebook 08. Features are looked up
# MAGIC   automatically from the materialized online tables.
# MAGIC - Feature Serving: `fe.create_feature_spec(name=..., features=[fe.get_feature(full_name=...)])`, then
# MAGIC   `fe.create_feature_serving_endpoint(...)`. A spec built from Feature Views cannot also contain
# MAGIC   `FeatureLookup`/`FeatureFunction`.
