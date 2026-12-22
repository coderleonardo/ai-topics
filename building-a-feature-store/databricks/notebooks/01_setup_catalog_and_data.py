# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 · Setup: catalog, schema and source data  *(Framework phases 1–2)*
# MAGIC
# MAGIC Goal: create the Unity Catalog namespace and land the raw source tables the feature
# MAGIC pipelines will read.
# MAGIC
# MAGIC | Table | Role in the architecture |
# MAGIC |---|---|
# MAGIC | `raw_transactions` | event source (in production: a stream or CDC table) |
# MAGIC | `raw_customers` | OLTP dimension (CDC) |
# MAGIC | `raw_merchants` | reference table |
# MAGIC
# MAGIC Concept: the feature store does not own the sources. It reads them. Every source
# MAGIC needs an event-time column (`event_timestamp`) so features can be computed "as of" a time.
# MAGIC
# MAGIC Compute: serverless, or Databricks Runtime 16.4 LTS ML or above.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md ## 1. Create catalog and schema
# MAGIC You need `CREATE CATALOG` on the metastore (or ask an admin to create it and grant you
# MAGIC `USE CATALOG`, `CREATE SCHEMA`). If you can't create catalogs, set the widget to an existing one.

# COMMAND ----------

print(CATALOG, FQ)

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {FQ} COMMENT 'Fraud detection feature store tutorial'")

# COMMAND ----------

# MAGIC %md ## 2. Generate synthetic data
# MAGIC Same generator as the local template (`fraud_data.py` next to this notebook): 90 days ending
# MAGIC now, ~140k transactions, ~1.9 % fraud planted as bursts, foreign transactions, unusual amounts
# MAGIC and risky merchants.

# COMMAND ----------

from fraud_data import generate

customers_pd, merchants_pd, txns_pd = generate(days=90, n_customers=2000, n_merchants=300, seed=42)
merchants_pd = merchants_pd.drop(columns=["is_risky"])  # hidden ground truth, never a feature
print(len(customers_pd), len(merchants_pd), len(txns_pd), f"fraud rate {txns_pd.is_fraud.mean():.2%}")

# COMMAND ----------

# MAGIC %md ## 3. Write Delta tables
# MAGIC Change Data Feed (CDF) is enabled on `raw_transactions` because Feature Views with
# MAGIC streaming/incremental computation read it (notebook 03).

# COMMAND ----------

(spark.createDataFrame(customers_pd).write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(RAW_CUSTOMERS))
(spark.createDataFrame(merchants_pd).write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(RAW_MERCHANTS))
(spark.createDataFrame(txns_pd).write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(RAW_TRANSACTIONS))

spark.sql(f"ALTER TABLE {RAW_TRANSACTIONS} SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')")
spark.sql(f"COMMENT ON TABLE {RAW_TRANSACTIONS} IS 'Card transactions (event source). Label is_fraud arrives up to 7 days late.'")
spark.sql(f"COMMENT ON TABLE {RAW_CUSTOMERS} IS 'Card holders (dimension).'")
spark.sql(f"COMMENT ON TABLE {RAW_MERCHANTS} IS 'Merchants (reference).'")

# COMMAND ----------

# MAGIC %md ## 4. Verify

# COMMAND ----------

display(spark.sql(f"""
  SELECT count(*) AS n, round(avg(is_fraud), 4) AS fraud_rate,
         min(event_timestamp) AS first_event, max(event_timestamp) AS last_event
  FROM {RAW_TRANSACTIONS}"""))

# COMMAND ----------

# MAGIC %md
# MAGIC Expected: ~140,000 rows, fraud rate ≈ 0.019, last event within the last hour.
# MAGIC In Catalog Explorer you should now see `raw_transactions`, `raw_customers`, `raw_merchants`.
