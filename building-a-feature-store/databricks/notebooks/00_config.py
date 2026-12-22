# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00 · Configuration (shared by every notebook via `%run ./00_config`)
# MAGIC
# MAGIC Change `catalog` / `schema` with the widgets. Everything the tutorial creates lives under
# MAGIC `<catalog>.<schema>`, so `99_cleanup` can remove it in one place.
# MAGIC This single-schema layout is a tutorial convenience. In production, keep feature tables and
# MAGIC functions in shared domain schemas and the model in a use-case schema (docs/08 §6).

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_fs", "Unity Catalog catalog")
dbutils.widgets.text("schema", "feature_store", "Schema")
dbutils.widgets.text("online_store", "fraud-online-store", "Online store name")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ONLINE_STORE = dbutils.widgets.get("online_store")
FQ = f"{CATALOG}.{SCHEMA}"

print(FQ)

# COMMAND ----------

# Raw (source) tables
RAW_TRANSACTIONS = f"{FQ}.raw_transactions"
RAW_CUSTOMERS = f"{FQ}.raw_customers"
RAW_MERCHANTS = f"{FQ}.raw_merchants"

# Feature tables (Path A)
FT_CUSTOMER_PROFILE = f"{FQ}.customer_profile"
FT_CUSTOMER_TXN_STATS = f"{FQ}.customer_txn_stats"
FT_MERCHANT_RISK = f"{FQ}.merchant_risk"
FT_CUSTOMER_REALTIME = f"{FQ}.customer_realtime"
FEATURE_TABLES = [FT_CUSTOMER_PROFILE, FT_CUSTOMER_TXN_STATS, FT_MERCHANT_RISK, FT_CUSTOMER_REALTIME]

# On-demand functions (UC Python UDFs)
FN_AMOUNT_RATIO = f"{FQ}.amount_vs_avg_ratio"
FN_AMOUNT_ZSCORE = f"{FQ}.amount_zscore"
FN_IS_FOREIGN = f"{FQ}.is_foreign_txn"

# Model / serving
MODEL_NAME = f"{FQ}.fraud_model"
FEATURE_SPEC = f"{FQ}.fraud_features_spec"
MODEL_ENDPOINT = "fraud-model-endpoint"
FEATURE_ENDPOINT = "fraud-features-endpoint"
PREDICTIONS_TABLE = f"{FQ}.fraud_predictions"

LABEL = "is_fraud"
LABEL_DELAY_DAYS = 7
WARMUP_DAYS = 37

print(f"catalog={CATALOG} schema={SCHEMA} online_store={ONLINE_STORE}")
