# Databricks notebook source
# MAGIC %md
# MAGIC # 99 · Cleanup: delete everything the tutorial created
# MAGIC Order matters: endpoints → online tables → online store → monitors → schema.
# MAGIC Set `confirm` to `yes` to run.
# MAGIC
# MAGIC Path B (notebook 03): `materialize_features(trigger=StreamingMode())` started a continuous pipeline
# MAGIC that bills until stopped. Note: the docs we read don't show an API to delete a materialization, so
# MAGIC stop it first in **Jobs & Pipelines** (the pipeline that writes the `fv_online*` tables), then run this notebook.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

dbutils.widgets.dropdown("confirm", "no", ["no", "yes"], "Really delete?")
assert dbutils.widgets.get("confirm") == "yes", "Set the 'confirm' widget to 'yes' to delete resources"

from databricks.feature_engineering import FeatureEngineeringClient
from databricks.sdk import WorkspaceClient

w, fe = WorkspaceClient(), FeatureEngineeringClient()

# COMMAND ----------

for ep in (MODEL_ENDPOINT, FEATURE_ENDPOINT):
    try:
        w.serving_endpoints.delete(name=ep)
        print("deleted endpoint", ep)
    except Exception as e:
        print(ep, e)

# The docs call delete_online_table the only recommended way: DROP TABLE leaves storage behind.
# Path A: <table>_online (publish_table). Path B: fv_online* (materialize_features).
fv_online = [f"{FQ}.{r.table_name}" for r in spark.sql(f"""
    SELECT table_name FROM {CATALOG}.information_schema.tables
    WHERE table_schema = '{SCHEMA}' AND table_name LIKE 'fv_online%'""").collect()]
for online_table in [f"{t}_online" for t in FEATURE_TABLES] + fv_online:
    try:
        w.feature_store.delete_online_table(online_table_name=online_table)
        print("deleted online table", online_table)
    except Exception as e:
        print(online_table, e)

try:
    fe.delete_online_store(name=ONLINE_STORE)
    print("deleted online store", ONLINE_STORE)
except Exception as e:
    print(ONLINE_STORE, e)

try:
    w.quality_monitors.delete(table_name=FT_CUSTOMER_TXN_STATS)
except Exception as e:
    print("monitor", e)

# COMMAND ----------

spark.sql(f"DROP SCHEMA IF EXISTS {FQ} CASCADE")  # tables, functions, models, features, volumes
print("dropped schema", FQ)
# spark.sql(f"DROP CATALOG IF EXISTS {CATALOG} CASCADE")  # only if the catalog was created for this tutorial
