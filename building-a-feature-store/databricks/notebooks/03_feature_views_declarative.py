# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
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
# MAGIC > `materialize_features`, `OfflineStoreConfig` and the import path of `CronSchedule` were not
# MAGIC > confirmed in the docs we read. Check the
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

txn_source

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

print(LABEL)

# COMMAND ----------

for fr in registered:
    print(fr)

# COMMAND ----------

labeled_df = spark.sql(f"""
  SELECT customer_id, merchant_id, event_timestamp, amount, {LABEL}
  FROM {RAW_TRANSACTIONS}
  WHERE event_timestamp >= (SELECT min(event_timestamp) FROM {RAW_TRANSACTIONS}) + INTERVAL {WARMUP_DAYS} DAYS
""")

# COMMAND ----------

display(labeled_df)

# COMMAND ----------

training_set = fe.create_training_set(df=labeled_df, features=registered, label=LABEL, exclude_columns=["customer_id", "merchant_id", "event_timestamp", "amount"])
training_df = training_set.load_df()
display(training_df.limit(10))

# COMMAND ----------

# MAGIC %md ## 4. Train and log (lineage to the Feature Views is recorded)

# COMMAND ----------

import pandas as pd
import mlflow
from sklearn.ensemble import HistGradientBoostingClassifier

mlflow.set_registry_uri("databricks-uc")


class OrderSafeHGB(HistGradientBoostingClassifier):
    """Model Serving (Feature Views) feeds features in online-table order,
    which differs from the training-set order. Reorder any DataFrame input
    back to fit-time column order before predicting."""

    def fit(self, X, y):
        if hasattr(X, "columns"):
            self._fit_columns = list(X.columns)
        return super().fit(X, y)

    def predict(self, X):
        if isinstance(X, pd.DataFrame) and getattr(self, "_fit_columns", None):
            X = X[self._fit_columns]
        return super().predict(X)


pdf = training_df.toPandas()  # .sort_values("event_timestamp")
X = pdf.drop(columns=[LABEL])
y = pdf[LABEL]
model_fv = OrderSafeHGB(max_iter=300, learning_rate=0.05).fit(X, y)

with mlflow.start_run(run_name="fraud_model_feature_views"):
    fe.log_model(
        model=model_fv,
        artifact_path="model",
        flavor=mlflow.sklearn,
        training_set=training_set,
        registered_model_name=f"{FQ}.fraud_model_fv",
    )

# COMMAND ----------

# MAGIC %md ## 5. Materialize online (streaming)
# MAGIC Non-`Last` RollingWindow aggregations over a batch `DeltaTableSource` can only be materialized
# MAGIC to the online store (Lakebase), and only continuously: `trigger=StreamingMode()` runs a
# MAGIC micro-batch pipeline over the source's CDF (enabled in notebook 01), so aggregates update
# MAGIC both when new events arrive and when old events age out of the window. No `offline_config` —
# MAGIC `create_training_set` already computes point-in-time values directly from the source.
# MAGIC Requires the online store from notebook 07 (`fe.create_online_store`). Features from the same
# MAGIC source should be materialized in one call.

# COMMAND ----------

registered = fe.list_features(catalog_name=CATALOG, schema_name=SCHEMA)

# COMMAND ----------

print("Creating the online store")
fe.create_online_store(
    name=ONLINE_STORE,
    capacity="CU_2",  # options: "CU_1", "CU_2", "CU_4", "CU_8"
)

# COMMAND ----------

online_store = fe.get_online_store(name=ONLINE_STORE)

# COMMAND ----------

# Provisioning takes a few minutes; materialize_features needs state == "AVAILABLE"
online_store = fe.get_online_store(name=ONLINE_STORE)
while online_store.state.value != "AVAILABLE":
    print(online_store.state, "… waiting")
    time.sleep(10)
    online_store = fe.get_online_store(name=ONLINE_STORE)

# COMMAND ----------

RUN_MATERIALIZATION = True  # flip to enable/disable materialization

if RUN_MATERIALIZATION:
    # Streaming online-only materialization: batch DeltaTableSource + RollingWindow
    # aggregations (Count/Sum/Avg/Std) can't be materialized on a cron trigger —
    # only `Last` can. StreamingMode keeps the online tables continuously fresh
    # (requires CDF on raw_transactions, enabled in notebook 01).
    from databricks.feature_engineering.entities import OnlineStoreConfig, StreamingMode

    fe.materialize_features(
        features=registered,
        online_config=OnlineStoreConfig(
            catalog_name=CATALOG, schema_name=SCHEMA, table_name_prefix="fv_online", online_store_name=ONLINE_STORE
        ),
        trigger=StreamingMode(),
    )

# COMMAND ----------

# DBTITLE 1,Simulate live traffic
# MAGIC %md ### Simulate live traffic and watch the online store fill
# MAGIC `StreamingMode` materialization starts at the source's **latest version** — the historical
# MAGIC rows are never backfilled, so the online tables only fill as *new* transactions commit.
# MAGIC Inject one transaction per run below, then inspect the online store: each entity keeps a
# MAGIC single row with the latest aggregate (not history). Note `fv_merchant_fraud_rate_30d` stays
# MAGIC empty for its first 7 days: its label-delayed window `[t−37d, t−7d)` only counts events once
# MAGIC they are a week old.

# COMMAND ----------

# DBTITLE 1,Inject one new transaction
# Inject one new transaction (random legit customer) — imitates live traffic.
# The streaming pipeline picks up each commit through the source's change data feed.
sample = spark.sql(
    f"SELECT customer_id, merchant_id, txn_country FROM {RAW_TRANSACTIONS} WHERE is_fraud = 0 ORDER BY rand() LIMIT 1"
).first()

spark.sql(f"""
  INSERT INTO {RAW_TRANSACTIONS}
  VALUES (concat('live-sim-', uuid()), {sample.customer_id}, {sample.merchant_id},
          round(rand() * 195 + 5, 2), '{sample.txn_country}',
          CASE WHEN rand() < 0.3 THEN 'online' ELSE 'card' END, current_timestamp(), 0)
""")
print(f"Inserted 1 transaction: customer {sample.customer_id} at merchant {sample.merchant_id}")

# COMMAND ----------

# DBTITLE 1,Inspect online store tables
# Give the streaming pipeline ~30s to process the new commit, then look at the online store.
import time

time.sleep(30)

for r in spark.sql(f"""
    SELECT table_name FROM {CATALOG}.information_schema.tables
    WHERE table_schema = '{SCHEMA}' AND table_name LIKE 'fv_online%'
""").collect():
    t = r.table_name
    n = spark.sql(f"SELECT COUNT(*) FROM {FQ}.{t}").first()[0]
    print(f"\n--- {t}: {n} row(s) ---")
    spark.sql(f"SELECT * FROM {FQ}.{t} ORDER BY commit_time DESC").show(5, truncate=False)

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
