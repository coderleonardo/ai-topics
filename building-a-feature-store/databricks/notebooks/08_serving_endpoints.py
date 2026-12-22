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
# MAGIC app ──{customer_id, merchant_id, amount, txn_country}──▶ endpoint
# MAGIC        endpoint ──lookup──▶ online store (Lakebase): profile, stats, risk, realtime
# MAGIC        endpoint ──UDFs──▶ ratio, z-score, is_foreign
# MAGIC        endpoint ──model.predict──▶ {"predictions": [...]}
# MAGIC ```
# MAGIC
# MAGIC Requirements: model registered in UC (notebook 05), tables published (notebook 07),
# MAGIC `databricks-sdk`. Feature Serving: DBR 14.2 ML+.
# MAGIC Endpoint creation takes several minutes.

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.13.0" "databricks-sdk>=0.40.0" --quiet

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

# Only the Path B model exists; fraud_model (Path A) was never registered.
MODEL = f"{FQ}.fraud_model_fv"
client = mlflow.MlflowClient()

try:
    champion = client.get_model_version_by_alias(MODEL, "champion").version
except Exception:
    # No champion alias yet: promote the newest version (v2 = the re-logged model
    # from the training-set fix) so later updates are a one-line alias move.
    champion = str(max(int(mv.version) for mv in client.search_model_versions(f"name='{MODEL}'")))
    client.set_registered_model_alias(MODEL, "champion", champion)

print(f"serving {MODEL} v{champion}")

# COMMAND ----------

# MAGIC %md ## A. Model Serving endpoint with automatic feature lookup

# COMMAND ----------

served = [ServedEntityInput(entity_name=MODEL, entity_version=str(champion),
                            workload_size="Small", scale_to_zero_enabled=True)]
existing = {e.name for e in w.serving_endpoints.list()}
existing

# COMMAND ----------

MODEL_ENDPOINT, served

# COMMAND ----------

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
# MAGIC Send only keys + request fields. `event_timestamp` is included because it is the
# MAGIC `timestamp_lookup_key` in the training set. Online lookups return the latest published value
# MAGIC (check the endpoint's input schema in the UI if it rejects or ignores it).

# COMMAND ----------

records = [
    {"customer_id": 42, "merchant_id": 7, "amount": 1500.0, "txn_country": "US", "event_timestamp": "2026-12-01T12:00:00"},
    {"customer_id": 7, "merchant_id": 3, "amount": 20.0, "txn_country": "BR", "event_timestamp": "2026-12-01T12:00:00"},
]
response = w.serving_endpoints.query(name=MODEL_ENDPOINT, dataframe_records=records)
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
# MAGIC Databricks equivalent of Feast's `FeatureService`.

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient, FeatureFunction, FeatureLookup
from databricks.feature_engineering.entities.feature_serving_endpoint import EndpointCoreConfig, ServedEntity

fe = FeatureEngineeringClient()

spec_features = [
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

try:
    fe.create_feature_spec(name=FEATURE_SPEC, features=spec_features)
except Exception as e:
    print(f"feature spec exists or failed: {e}")  # specs are immutable: create _v2 to change

if FEATURE_ENDPOINT not in {e.name for e in w.serving_endpoints.list()}:
    fe.create_feature_serving_endpoint(
        name=FEATURE_ENDPOINT,
        config=EndpointCoreConfig(served_entities=ServedEntity(
            feature_spec_name=FEATURE_SPEC, workload_size="Small", scale_to_zero_enabled=True)),
    )

# COMMAND ----------

w.serving_endpoints.wait_get_serving_endpoint_not_updating(FEATURE_ENDPOINT)
features = w.serving_endpoints.query(
    name=FEATURE_ENDPOINT,
    dataframe_records=[{"customer_id": 42, "merchant_id": 7, "amount": 1500.0, "txn_country": "US"}],
)
print(features.outputs if hasattr(features, "outputs") else features)

# COMMAND ----------

# MAGIC %md
# MAGIC Consistency check (phase 7 exit gate): compare `amount_avg_30d` in this response with the
# MAGIC latest offline row printed at the end of notebook 07. They must match.
# MAGIC
# MAGIC Permissions: the endpoint's identity needs `SELECT` on the published tables and `EXECUTE`
# MAGIC on the functions. `fe.grant_feature_serving_access(..., dry_run=True)` previews the grants.
# MAGIC
# MAGIC Change management: don't delete and recreate a live endpoint. Use `update_config`. Never
# MAGIC modify a UDF or recreate an online table in place under a live endpoint. Use versioned names.
