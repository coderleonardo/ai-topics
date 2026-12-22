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
# MAGIC | `FeatureFunction` (UC UDF) | `RequestSource` + `CustomUDF` over a `FeatureViewSource` (same UC UDF) |
# MAGIC
# MAGIC Three kinds of feature in this notebook, and where each one's value comes from:
# MAGIC
# MAGIC | Kind | Example | Training (`create_training_set`) | Real-time serving |
# MAGIC |---|---|---|---|
# MAGIC | Aggregation (`DeltaTableSource`) | `fv_amount_avg_30d` | computed point-in-time from `raw_transactions` | read from the materialized online table (Lakebase) |
# MAGIC | Request field (`RequestSource` + `ColumnSelection`) | `amount` | taken from the labeled DataFrame row | taken from the request payload |
# MAGIC | On-demand (`CustomUDF` over `FeatureViewSource`) | `fv_amount_vs_avg_30d_ratio` | UC UDF on the row | same UC UDF, run by the endpoint per request |
# MAGIC
# MAGIC Note: Don't mix Feature Views with `FeatureLookup`/`FeatureFunction` in the same training set or
# MAGIC feature spec. Pick one path per model.
# MAGIC
# MAGIC Run order: notebook 01 (source data, CDF), notebook 04 (the UC functions used by `CustomUDF`), then this one.
# MAGIC
# MAGIC Requirements: serverless (environment version 6+) or DBR 17.0 ML+, `databricks-feature-engineering>=0.18.0`
# MAGIC (`CustomUDF` with `RequestSource` needs 0.17.0, `FeatureViewSource` needs 0.18.0).
# MAGIC Privileges: `CREATE FEATURE` on the schema (register), `READ FEATURE` (train), `MANAGE` (materialize),
# MAGIC `EXECUTE` on the UC functions.
# MAGIC
# MAGIC > Verification status: sections 1–5 were run end to end in a workspace (2026-12-22) with the aggregation
# MAGIC > features only. The request and on-demand features (section 1b) follow the
# MAGIC > [Feature Views API reference](https://docs.databricks.com/aws/en/machine-learning/feature-store/feature-views-api-reference)
# MAGIC > (checked 2026-12-22) but have not been run yet. Note: the docs don't show the `input_bindings` syntax
# MAGIC > for `FeatureViewSource` upstream features. This notebook binds by feature name. If registration fails,
# MAGIC > section 1b prints the error and the model trains without the derived features.

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.18.0" --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import time
from datetime import timedelta

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.feature_engineering.entities import (
    AggregationFunction,
    Avg,
    ColumnSelection,
    Count,
    CustomUDF,
    DeltaTableSource,
    Feature,
    FeatureViewSource,
    FieldDefinition,
    RequestSource,
    RollingWindow,
    ScalarDataType,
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

def register(f):
    try:
        out = fe.register_feature(feature=f, catalog_name=CATALOG, schema_name=SCHEMA)
        print("registered", f.name)
        return out
    except Exception as e:  # already exists → fetch it
        print(f"{f.name}: {e.__class__.__name__}: using existing definition")
        return fe.get_feature(full_name=f"{FQ}.{f.name}")


# Aggregations: the only features that get materialized to the online store (section 5).
AGG_NAMES = [f.name for f in customer_features + merchant_features]
agg_registered = {f.name: register(f) for f in customer_features + merchant_features}

# COMMAND ----------

# MAGIC %md ## 1b. Request-time and on-demand features
# MAGIC The aggregations above describe the customer's *past*. Fraud also depends on the transaction being
# MAGIC scored, whose values exist only in the request. Feature Views model this with:
# MAGIC - `RequestSource`: the schema of the request fields. `ColumnSelection("amount")` passes `amount`
# MAGIC   through as a feature. In training it comes from the labeled DataFrame, online from the request payload.
# MAGIC - `CustomUDF` over a `FeatureViewSource`: runs a UC Python function (notebook 04) on other features. Here
# MAGIC   it combines the request `amount` with the stored `fv_amount_avg_30d` / `fv_amount_std_30d`. The
# MAGIC   endpoint runs the same function per request, so training and serving don't diverge.
# MAGIC
# MAGIC These features are never materialized. Only their upstream aggregations are.
# MAGIC `is_foreign_txn` is left to Path A because it needs `home_country`, a profile attribute that Path B
# MAGIC would have to materialize from `raw_customers` (CDF off in this tutorial).

# COMMAND ----------

request_source = RequestSource(schema=[FieldDefinition(name="amount", data_type=ScalarDataType.DOUBLE)])
amount_feature = register(Feature(
    source=request_source,
    function=ColumnSelection("amount"),  # training requires the feature name == the selected column
    name="amount",
    description="Transaction amount, from the request (RequestSource)",
))

on_demand_registered = []
try:
    avg_30d, std_30d = agg_registered["fv_amount_avg_30d"], agg_registered["fv_amount_std_30d"]
    on_demand_registered = [
        register(Feature(
            source=FeatureViewSource(features=[amount_feature, avg_30d]),
            function=CustomUDF(function_name=FN_AMOUNT_RATIO,
                               input_bindings={"amount": "amount", "amount_avg_30d": "fv_amount_avg_30d"}),
            name="fv_amount_vs_avg_30d_ratio",
            description="amount / customer 30d average (UC UDF, computed per request)",
        )),
        register(Feature(
            source=FeatureViewSource(features=[amount_feature, avg_30d, std_30d]),
            function=CustomUDF(function_name=FN_AMOUNT_ZSCORE,
                               input_bindings={"amount": "amount", "amount_avg_30d": "fv_amount_avg_30d",
                                               "amount_std_30d": "fv_amount_std_30d"}),
            name="fv_amount_zscore_30d",
            description="(amount - avg) / std over the customer 30d window (UC UDF, computed per request)",
        )),
    ]
except Exception as e:
    print(f"WARNING: derived on-demand features not registered ({e.__class__.__name__}: {e}).\n"
          "Check the CustomUDF/FeatureViewSource input_bindings syntax in the API reference. "
          "The model will train with the aggregations + request amount only.")

registered = list(agg_registered.values()) + [amount_feature] + on_demand_registered

# COMMAND ----------

# MAGIC %md ## 3. Point-in-time training set from Feature Views
# MAGIC The labeled DataFrame must contain the entity columns, the timeseries column, every `RequestSource`
# MAGIC column (`amount`) and the label. Databricks computes each aggregation as of each row's
# MAGIC `event_timestamp` (the PIT guarantee), takes `amount` from the row, and runs the UDFs.
# MAGIC Keys and timestamps are lookup columns, not model inputs, so they are excluded. `amount` must **not**
# MAGIC be excluded: it is a request feature the model needs (an earlier run excluded it, so the model never
# MAGIC saw the transaction being scored).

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

training_set = fe.create_training_set(
    df=labeled_df,
    features=registered,
    label=LABEL,
    exclude_columns=["customer_id", "merchant_id", "event_timestamp"],  # keep `amount`: request feature
)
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


pdf = training_df.toPandas()
X = pdf.drop(columns=[LABEL])
y = pdf[LABEL]
print("model inputs:", list(X.columns))  # expect the fv_* aggregations, amount and the fv_*_ratio/zscore
assert "amount" in X.columns, "amount (request feature) is missing: check exclude_columns"
model_fv = OrderSafeHGB(max_iter=300, learning_rate=0.05).fit(X, y)

with mlflow.start_run(run_name="fraud_model_feature_views"):
    fe.log_model(
        model=model_fv,
        artifact_path="model",
        flavor=mlflow.sklearn,
        training_set=training_set,
        registered_model_name=MODEL_NAME_FV,
    )

client = mlflow.MlflowClient()
latest = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME_FV}'"))
client.set_registered_model_alias(MODEL_NAME_FV, "champion", latest)
print(f"{MODEL_NAME_FV} v{latest} -> @champion  (notebooks 06/08 serve it with model_path=B)")

# COMMAND ----------

# MAGIC %md ## 5. Materialize online (streaming)
# MAGIC Non-`Last` RollingWindow aggregations over a batch `DeltaTableSource` can only be materialized
# MAGIC to the online store (Lakebase), and only continuously: `trigger=StreamingMode()` runs a
# MAGIC micro-batch pipeline over the source's CDF (enabled in notebook 01), so aggregates update
# MAGIC both when new events arrive and when old events age out of the window. No `offline_config` —
# MAGIC `create_training_set` already computes point-in-time values directly from the source.
# MAGIC Only the aggregations are materialized: `RequestSource`, `FeatureViewSource` and `CustomUDF` features
# MAGIC can't be, because the endpoint computes them per request. The online store is the same Lakebase store
# MAGIC notebook 07 uses for Path A; this cell creates it only if it doesn't exist yet.

# COMMAND ----------

# Fetch by name (works after a Python restart, and skips the request/on-demand features).
to_materialize = [fe.get_feature(full_name=f"{FQ}.{name}") for name in AGG_NAMES]

if ONLINE_STORE not in {s.name for s in fe.list_online_stores()}:
    print("Creating the online store")
    fe.create_online_store(name=ONLINE_STORE, capacity="CU_2")  # options: "CU_1", "CU_2", "CU_4", "CU_8"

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
        features=to_materialize,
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
          CASE WHEN rand() < 0.3 THEN 'online' ELSE 'pos' END, current_timestamp(), 0)
""")
print(f"Inserted 1 transaction: customer {sample.customer_id} at merchant {sample.merchant_id}")

# COMMAND ----------

# DBTITLE 1,Inspect online store tables
# Give the streaming pipeline ~30s to process the new commit, then look at the online store.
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
# MAGIC - Batch: notebook 06 with widget `model_path=B` (`fe.score_batch` computes the aggregations
# MAGIC   point-in-time from the source, takes `amount` from the DataFrame and runs the UDFs).
# MAGIC - Model Serving: notebook 08 with `model_path=B`. Per request the endpoint reads the aggregations
# MAGIC   from the materialized online tables (`fv_online*`), takes `amount` from the payload and runs the
# MAGIC   UC UDFs. The payload must contain `customer_id`, `merchant_id`, `event_timestamp` and `amount`.
# MAGIC - Feature Serving: notebook 08 builds `fraud_features_spec_fv` from these Feature Views. A spec built
# MAGIC   from Feature Views cannot also contain `FeatureLookup`/`FeatureFunction`.
