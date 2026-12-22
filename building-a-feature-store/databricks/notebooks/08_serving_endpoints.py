# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 08 · Real-time serving: Model Serving + Feature Serving  *(Framework phase 8, online path)*
# MAGIC
# MAGIC Two ways to serve online (docs/07 §4):
# MAGIC
# MAGIC | | A. Model Serving with automatic feature lookup | B. Feature Serving endpoint |
# MAGIC |---|---|---|
# MAGIC | Returns | the prediction | the feature vector |
# MAGIC | Caller sends | keys + request fields | keys + request fields |
# MAGIC | Who looks up features | the endpoint, using metadata from `fe.log_model` | the endpoint, using a `FeatureSpec` |
# MAGIC | Use when | the model runs on Databricks | the model/rules engine runs outside Databricks |
# MAGIC
# MAGIC ```
# MAGIC app ──{customer_id, merchant_id, event_timestamp, amount, txn_country}──▶ endpoint
# MAGIC        endpoint ──lookup by key──▶ online store (Lakebase): latest value per key
# MAGIC        endpoint ──UC UDFs(request fields + looked-up values)──▶ on-demand features
# MAGIC        endpoint ──model.predict(stored + request + on-demand features)──▶ {"predictions": [...]}
# MAGIC ```
# MAGIC
# MAGIC The widget `model_path` (notebook 00) picks the model and the online tables behind it:
# MAGIC
# MAGIC | `model_path` | Model | Online tables it reads | On-demand at request time | Prerequisites |
# MAGIC |---|---|---|---|---|
# MAGIC | A | `fraud_model` | `customer_profile_online`, `customer_txn_stats_online`, `merchant_risk_online`, `customer_realtime_online` (`publish_table`, notebook 07) | ratio, z-score, is_foreign (`FeatureFunction`) | 02, 04, 05, 07 (+ 09 for `txn_count_10m`) |
# MAGIC | B | `fraud_model_fv` | `fv_online*` (`materialize_features` + `StreamingMode`, notebook 03) | ratio, z-score (`CustomUDF`) | 01, 04, 03 |
# MAGIC
# MAGIC The online store holds only the latest value per key, so `event_timestamp` in the payload is not
# MAGIC used to go back in time online. Point-in-time lookups happen offline only (notebooks 05, 06).
# MAGIC
# MAGIC Requirements: `databricks-sdk`. Feature Serving: DBR 14.2 ML+. Endpoint creation takes several minutes.

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.18.0" "databricks-sdk>=0.40.0" --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

mlflow.set_registry_uri("databricks-uc")
w = WorkspaceClient()

# SERVING_MODEL comes from the model_path widget: fraud_model (A) or fraud_model_fv (B).
# Notebooks 05 and 03 set @champion after logging, so the alias exists once the path's training ran.
MODEL = SERVING_MODEL
client = mlflow.MlflowClient()
champion = client.get_model_version_by_alias(MODEL, "champion").version
print(f"serving {MODEL} v{champion} (model_path={MODEL_PATH})")

# COMMAND ----------

# MAGIC %md ## A. Model Serving endpoint with automatic feature lookup

# COMMAND ----------

served = [ServedEntityInput(entity_name=MODEL, entity_version=str(champion),
                            workload_size="Small", scale_to_zero_enabled=True)]
existing = {e.name for e in w.serving_endpoints.list()}

# Switching model_path re-points the same endpoint at the other model (update_config, no downtime).
if MODEL_ENDPOINT in existing:
    w.serving_endpoints.update_config_and_wait(name=MODEL_ENDPOINT, served_entities=served)
else:
    w.serving_endpoints.create_and_wait(
        name=MODEL_ENDPOINT, config=EndpointCoreConfigInput(name=MODEL_ENDPOINT, served_entities=served)
    )
print(w.serving_endpoints.get(MODEL_ENDPOINT).state)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Query it
# MAGIC Send only keys + request fields; the endpoint fetches everything else.
# MAGIC - Keys (`customer_id`, `merchant_id`) select the online rows. `event_timestamp` is part of the model
# MAGIC   signature (the timestamp lookup key), but online lookups always return the latest value.
# MAGIC - Request fields feed the on-demand UDFs: `amount` (both paths) and `txn_country` (Path A,
# MAGIC   `is_foreign_txn`). Without them the model never sees the transaction being scored.
# MAGIC
# MAGIC The two records differ only in the transaction (a large foreign amount vs a small domestic one),
# MAGIC so a difference in prediction comes from the request-time features.

# COMMAND ----------

from datetime import datetime, timezone

now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
home = spark.sql(f"SELECT home_country FROM {RAW_CUSTOMERS} WHERE customer_id = 42").first().home_country
foreign = "US" if home != "US" else "BR"
records = [
    {"customer_id": 42, "merchant_id": 7, "event_timestamp": now, "amount": 1500.0, "txn_country": foreign},
    {"customer_id": 42, "merchant_id": 7, "event_timestamp": now, "amount": 20.0, "txn_country": home},
]
response = w.serving_endpoints.query(name=MODEL_ENDPOINT, dataframe_records=records)
print(records)
print(response.predictions)

# COMMAND ----------

# MAGIC %md
# MAGIC Same call over REST, from any application:
# MAGIC ```bash
# MAGIC curl -X POST "https://<workspace-host>/serving-endpoints/fraud-model-endpoint/invocations" \
# MAGIC   -H "Authorization: Bearer $DATABRICKS_TOKEN" -H "Content-Type: application/json" \
# MAGIC   -d '{"dataframe_records": [{"customer_id": 42, "merchant_id": 7, "amount": 1500.0, "txn_country": "US", "event_timestamp": "2026-12-01T12:00:00"}]}'
# MAGIC ```
# MAGIC Production auth: OAuth M2M with a service principal (not personal tokens).

# COMMAND ----------

# MAGIC %md ## B. Feature Serving endpoint (features only)
# MAGIC A FeatureSpec is a named, versioned set of lookups + functions stored in UC, the
# MAGIC Databricks equivalent of Feast's `FeatureService`. It returns the feature vector, including the
# MAGIC on-demand features computed from the request, without running a model.
# MAGIC A spec holds either Path A objects (`FeatureLookup`/`FeatureFunction`) or Feature Views, never
# MAGIC both, so each path gets its own spec: `fraud_features_spec` (A) or `fraud_features_spec_fv` (B).

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient, FeatureFunction, FeatureLookup
from databricks.feature_engineering.entities.feature_serving_endpoint import EndpointCoreConfig, ServedEntity

fe = FeatureEngineeringClient()

spec_features_a = [
    FeatureLookup(table_name=FT_CUSTOMER_PROFILE, lookup_key="customer_id",
                  feature_names=["home_country", "credit_limit", "account_age_days"]),
    FeatureLookup(table_name=FT_CUSTOMER_TXN_STATS, lookup_key="customer_id",
                  feature_names=["txn_count_24h", "amount_sum_24h", "txn_count_7d", "amount_avg_30d",
                                 "amount_std_30d", "distinct_merchants_30d"]),
    FeatureLookup(table_name=FT_MERCHANT_RISK, lookup_key="merchant_id",
                  feature_names=["merchant_txn_count_7d", "merchant_fraud_rate_30d"]),
    FeatureLookup(table_name=FT_CUSTOMER_REALTIME, lookup_key="customer_id",
                  feature_names=["txn_count_10m", "amount_sum_10m"],
                  default_values={"txn_count_10m": 0, "amount_sum_10m": 0.0}),
    FeatureFunction(udf_name=FN_AMOUNT_RATIO, output_name="amount_vs_avg_30d_ratio",
                    input_bindings={"amount": "amount", "amount_avg_30d": "amount_avg_30d"}),
    FeatureFunction(udf_name=FN_IS_FOREIGN, output_name="is_foreign_txn",
                    input_bindings={"txn_country": "txn_country", "home_country": "home_country"}),
]

# Path B: the Feature Views from notebook 03 (materialized aggregations + request amount + UDF features).
FV_NAMES = ["fv_txn_count_24h", "fv_amount_sum_24h", "fv_txn_count_7d", "fv_amount_avg_30d",
            "fv_amount_std_30d", "fv_txn_count_10m", "fv_merchant_txn_count_7d", "fv_merchant_fraud_rate_30d",
            "amount", "fv_amount_vs_avg_30d_ratio", "fv_amount_zscore_30d"]


def spec_features_b():
    out = []
    for name in FV_NAMES:
        try:
            out.append(fe.get_feature(full_name=f"{FQ}.{name}"))
        except Exception:
            print(f"skipping {name}: not registered (see notebook 03, section 1b)")
    return out


spec_name = FEATURE_SPEC if MODEL_PATH == "A" else FEATURE_SPEC_FV
try:
    fe.create_feature_spec(name=spec_name, features=spec_features_a if MODEL_PATH == "A" else spec_features_b())
except Exception as e:
    print(f"feature spec exists or failed: {e}")  # specs are immutable: create _v2 to change

endpoint_served = [ServedEntityInput(entity_name=spec_name, workload_size="Small", scale_to_zero_enabled=True)]
if FEATURE_ENDPOINT not in {e.name for e in w.serving_endpoints.list()}:
    fe.create_feature_serving_endpoint(
        name=FEATURE_ENDPOINT,
        config=EndpointCoreConfig(served_entities=ServedEntity(
            feature_spec_name=spec_name, workload_size="Small", scale_to_zero_enabled=True)),
    )
else:  # switching model_path re-points the endpoint at the other spec
    current = [e.entity_name for e in (w.serving_endpoints.get(FEATURE_ENDPOINT).config.served_entities or [])]
    if current != [spec_name]:
        w.serving_endpoints.update_config_and_wait(name=FEATURE_ENDPOINT, served_entities=endpoint_served)

# COMMAND ----------

w.serving_endpoints.wait_get_serving_endpoint_not_updating(FEATURE_ENDPOINT)
features = w.serving_endpoints.query(
    name=FEATURE_ENDPOINT,
    dataframe_records=[{"customer_id": 42, "merchant_id": 7, "event_timestamp": now, "amount": 1500.0,
                        "txn_country": foreign}],
)
print(features.outputs if hasattr(features, "outputs") else features)

# COMMAND ----------

# MAGIC %md
# MAGIC Consistency check (phase 7 exit gate):
# MAGIC - Path A: `amount_avg_30d` in this response must equal the latest offline row printed at the end of
# MAGIC   notebook 07.
# MAGIC - Path B: `fv_amount_avg_30d` must equal the value in the `fv_online*` table shown at the end of
# MAGIC   notebook 03. Keys with no event since materialization started have no online row yet
# MAGIC   (`StreamingMode` doesn't backfill), so pick a customer from the simulated traffic.
# MAGIC
# MAGIC In both paths `amount_vs_avg_30d_ratio` / `fv_amount_vs_avg_30d_ratio` should equal
# MAGIC `1500 / <avg>`: the UDF ran at request time on the request `amount` and the looked-up average.
# MAGIC
# MAGIC Permissions: the endpoint's identity needs `SELECT` on the published tables and `EXECUTE`
# MAGIC on the functions. `fe.grant_feature_serving_access(..., dry_run=True)` previews the grants.
# MAGIC
# MAGIC Change management: don't delete and recreate a live endpoint. Use `update_config`. Never
# MAGIC modify a UDF or recreate an online table in place under a live endpoint. Use versioned names.
