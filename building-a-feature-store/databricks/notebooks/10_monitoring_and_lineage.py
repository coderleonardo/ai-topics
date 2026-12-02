# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Monitoring, lineage and governance  *(Framework phases 9–10)*
# MAGIC
# MAGIC | Concern | Databricks feature |
# MAGIC |---|---|
# MAGIC | Freshness | SQL over feature tables (below), job alerts |
# MAGIC | Quality / drift | Data profiling (Lakehouse Monitoring) on feature and inference tables |
# MAGIC | Lineage | Unity Catalog lineage graph + `system.access.table_lineage` |
# MAGIC | Access control | UC grants (`SELECT`, `EXECUTE`, `CREATE FEATURE`, …) |
# MAGIC | Discovery | Catalog Explorer, Features UI, tags and comments |

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md ## 1. Freshness check (fails the job when a batch table is stale)

# COMMAND ----------

from datetime import datetime, timezone

TTL_HOURS = {FT_CUSTOMER_PROFILE: 24 * 365, FT_CUSTOMER_TXN_STATS: 48, FT_MERCHANT_RISK: 48}
now = datetime.now(timezone.utc)
rows, stale = [], []
for table, ttl in TTL_HOURS.items():
    latest = spark.sql(f"SELECT max(event_timestamp) AS ts FROM {table}").first().ts
    age_h = (now - latest.replace(tzinfo=timezone.utc)).total_seconds() / 3600
    status = "OK" if age_h <= ttl else "STALE"
    rows.append((table, str(latest), round(age_h, 2), ttl, status))
    if status == "STALE":
        stale.append(table)
display(spark.createDataFrame(rows, "table string, latest string, age_hours double, ttl_hours int, status string"))

# COMMAND ----------

# MAGIC %md ## 2. Data profiling (Lakehouse Monitoring) on a feature table
# MAGIC A time-series profile computes per-day statistics and drift for every column and writes
# MAGIC them to `<table>_profile_metrics` / `<table>_drift_metrics`, with an auto-generated dashboard.
# MAGIC
# MAGIC > Verify the SDK class names for your `databricks-sdk` version
# MAGIC > (`w.quality_monitors` / `MonitorTimeSeries`). The product was renamed "data profiling".

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import MonitorTimeSeries

w = WorkspaceClient()
user = w.current_user.me().user_name
try:
    w.quality_monitors.create(
        table_name=FT_CUSTOMER_TXN_STATS,
        assets_dir=f"/Workspace/Users/{user}/fraud_fs_monitoring",
        output_schema_name=FQ,
        time_series=MonitorTimeSeries(timestamp_col="event_timestamp", granularities=["1 day"]),
    )
    print("monitor created")
except Exception as e:
    print(f"monitor exists or failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC Inference monitoring: enable an inference table on `fraud-model-endpoint` (Serving UI →
# MAGIC endpoint → *AI Gateway / inference tables*). It logs every request and response to a UC table,
# MAGIC which you can profile with `MonitorInferenceLog` (prediction drift, and quality once labels arrive).
# MAGIC That logged request table is also the source for training-serving skew analysis (docs/09 §4).

# COMMAND ----------

# MAGIC %md ## 3. Simple drift check without a monitor (PSI on recent vs. reference predictions)

# COMMAND ----------

import numpy as np

if spark.catalog.tableExists(PREDICTIONS_TABLE):
    p = spark.table(PREDICTIONS_TABLE).select("amount", "scored_at").toPandas()
    ref = spark.sql(f"SELECT amount FROM {RAW_TRANSACTIONS} WHERE event_timestamp < (SELECT max(event_timestamp) FROM {RAW_TRANSACTIONS}) - INTERVAL 7 DAYS").toPandas()
    bins = np.quantile(ref.amount, np.linspace(0, 1, 11))
    bins[0], bins[-1] = -np.inf, np.inf
    r = np.histogram(ref.amount, bins)[0] / len(ref) + 1e-6
    c = np.histogram(p.amount, bins)[0] / len(p) + 1e-6
    psi = float(np.sum((c - r) * np.log(c / r)))
    print(f"PSI(amount) = {psi:.3f}  ({'investigate' if psi > 0.2 else 'stable'})")

# COMMAND ----------

# MAGIC %md ## 4. Lineage
# MAGIC UI: Catalog Explorer → `fraud_model` (or any feature table / function) → Lineage →
# MAGIC *See lineage graph*. Lineage is captured automatically by `fe.log_model`.
# MAGIC SQL (system tables, requires access to `system.access`):

# COMMAND ----------

try:
    display(spark.sql(f"""
      SELECT source_table_full_name, target_table_full_name, entity_type, max(event_time) AS last_seen
      FROM system.access.table_lineage
      WHERE source_table_full_name LIKE '{FQ}.%' OR target_table_full_name LIKE '{FQ}.%'
      GROUP BY ALL ORDER BY last_seen DESC"""))
except Exception as e:
    print(f"system tables not available: {e}")

# COMMAND ----------

# MAGIC %md ## 5. Governance: grants and tags
# MAGIC Example grants for a consumer group `fraud-analysts` (read features, run functions) and the
# MAGIC serving identity. Uncomment and adapt.
# MAGIC ```sql
# MAGIC GRANT USE CATALOG ON CATALOG fraud_fs TO `fraud-analysts`;
# MAGIC GRANT USE SCHEMA, SELECT, EXECUTE ON SCHEMA fraud_fs.feature_store TO `fraud-analysts`;
# MAGIC GRANT CREATE FEATURE ON SCHEMA fraud_fs.feature_store TO `fraud-ds`;   -- Feature Views authors
# MAGIC ALTER TABLE fraud_fs.feature_store.customer_txn_stats SET TAGS ('tier' = 'gold', 'pii' = 'false');
# MAGIC ```

# COMMAND ----------

if stale:
    raise RuntimeError(f"Stale feature tables: {stale}")  # makes the job fail → alert
