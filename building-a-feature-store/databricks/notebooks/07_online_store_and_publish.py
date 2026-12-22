# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 07 · Online store (Lakebase) + publishing feature tables  *(Framework phase 7)*
# MAGIC
# MAGIC Goal: create the Databricks Online Feature Store and publish the feature tables to it,
# MAGIC so Model Serving and Feature Serving can look up the latest values in milliseconds.
# MAGIC
# MAGIC Concepts
# MAGIC - The online store is powered by Lakebase (managed Postgres). `fe.create_online_store`
# MAGIC   creates a Lakebase Autoscaling project with the same name.
# MAGIC - `fe.publish_table` = materialization: it creates the online table, syncs it, and sets up the
# MAGIC   sync pipeline. For time-series feature tables, the online table keeps the latest row per key.
# MAGIC
# MAGIC | `publish_mode` | Behavior | Use for |
# MAGIC |---|---|---|
# MAGIC | `TRIGGERED` (default) | incremental sync when triggered (reads CDF) | daily batch tables |
# MAGIC | `CONTINUOUS` | streaming sync (reads CDF) | `customer_realtime` |
# MAGIC | `SNAPSHOT` | one-time full copy | static tables, repairs |
# MAGIC
# MAGIC Prerequisites (done in notebook 02): primary key constraint, non-null PK columns, CDF enabled.
# MAGIC
# MAGIC Requirements: DBR 16.4 LTS ML+ or serverless, `databricks-feature-engineering>=0.13.0`.
# MAGIC
# MAGIC Cost: an online store bills while it exists (capacity units, no scale-to-zero). Run
# MAGIC `99_cleanup` when you finish.

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.13.0" --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient()

# COMMAND ----------

# MAGIC %md ## 1. Create (or reuse) the online store
# MAGIC Capacity: `CU_1`, `CU_2`, `CU_4`, `CU_8`. Start with `CU_2` for testing. Name ≤ 63 bytes.

# COMMAND ----------

existing = {s.name for s in fe.list_online_stores()}
if ONLINE_STORE not in existing:
    fe.create_online_store(name=ONLINE_STORE, capacity="CU_2")
store = fe.get_online_store(name=ONLINE_STORE)
print(store)

# COMMAND ----------

# MAGIC %md ## 2. Publish the feature tables
# MAGIC Online table names: `<table>_online`. Only one publish at a time per online table.
# MAGIC Re-running this cell triggers a new sync (TRIGGERED mode).
# MAGIC
# MAGIC Note: Docs limitation: the online table's catalog name must match the Lakebase database name or
# MAGIC endpoints fail to deploy. `publish_table` handles this by default, so don't rename things manually.

# COMMAND ----------

PUBLISH = {
    FT_CUSTOMER_PROFILE: "TRIGGERED",
    FT_CUSTOMER_TXN_STATS: "TRIGGERED",
    FT_MERCHANT_RISK: "TRIGGERED",
    FT_CUSTOMER_REALTIME: "CONTINUOUS",
}

for source_table, mode in PUBLISH.items():
    online_name = f"{source_table}_online"
    fe.publish_table(
        online_store=store,
        source_table_name=source_table,
        online_table_name=online_name,
        publish_mode=mode,
    )
    print(f"published {source_table} -> {online_name} ({mode})")

# COMMAND ----------

# MAGIC %md ## 3. Verify
# MAGIC - Catalog Explorer → `<table>_online`: shows sync status and the last synced version.
# MAGIC - Compute → Lakebase → `fraud-online-store`: the Postgres project behind the store.
# MAGIC - Consistency check (framework phase 7 exit gate): the online value for a key equals the
# MAGIC   latest offline value. After notebook 08 you can compare a Feature Serving response with:

# COMMAND ----------

display(spark.sql(f"""
  SELECT * FROM {FT_CUSTOMER_TXN_STATS}
  WHERE customer_id = 42
  ORDER BY event_timestamp DESC LIMIT 1"""))

# COMMAND ----------

# MAGIC %md
# MAGIC Daily refresh: after the daily job merges new rows (notebook 02, `mode=incremental`), re-run
# MAGIC `publish_table` for TRIGGERED tables. The bundle job (`databricks/bundle/databricks.yml`) chains both.
