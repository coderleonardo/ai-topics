# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 09 · Streaming feature job + orchestration  *(Framework phases 5, 7, 11)*
# MAGIC
# MAGIC Goal: keep `customer_realtime` fresh (seconds) with Structured Streaming, and schedule the
# MAGIC daily batch refresh with Lakeflow Jobs.
# MAGIC
# MAGIC Streaming design (same semantics as `local/streaming/push_events.py` and the backfill in notebook 02):
# MAGIC 1. `readStream` new rows of `raw_transactions` (in production: Kafka/Kinesis or a CDC table).
# MAGIC 2. For each micro-batch, recompute `[t − 10 min, t]` counters for the affected customers.
# MAGIC 3. `fe.write_table(..., mode="merge")` into the feature table. The `CONTINUOUS` publish from
# MAGIC    notebook 07 streams the changes to the online store.
# MAGIC 4. Window expiry (the "known gap" from notebook 05) is discussed after the code.
# MAGIC
# MAGIC ```
# MAGIC raw_transactions ──readStream──▶ foreachBatch(update windows) ──merge──▶ customer_realtime ──CONTINUOUS publish──▶ Lakebase
# MAGIC ```

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.13.0" --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient
from pyspark.sql import functions as F

fe = FeatureEngineeringClient()
CHECKPOINT = f"/Volumes/{CATALOG}/{SCHEMA}/checkpoints/customer_realtime"
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.checkpoints")


def update_realtime(batch_df, batch_id: int) -> None:
    """Recompute rolling 10-minute counters for every customer event in the micro-batch."""
    events = batch_df.select("customer_id", "event_timestamp").distinct()
    if events.isEmpty():
        return
    history = spark.table(RAW_TRANSACTIONS).select("customer_id", F.col("event_timestamp").alias("h_ts"), "amount")
    counters = (
        events.join(history, "customer_id")
        .where("h_ts <= event_timestamp AND h_ts >= event_timestamp - INTERVAL 10 MINUTES")
        .groupBy("customer_id", "event_timestamp")
        .agg(F.count("*").cast("bigint").alias("txn_count_10m"), F.sum("amount").alias("amount_sum_10m"))
    )
    fe.write_table(name=FT_CUSTOMER_REALTIME, df=counters, mode="merge")


# COMMAND ----------

# MAGIC %md
# MAGIC ### Window expiry: why the online value can go stale
# MAGIC This job writes a row only when a transaction happens. If customer 42 makes 5 purchases in
# MAGIC a burst and then stops, the online table keeps `txn_count_10m = 5` indefinitely. Offline, the
# MAGIC `lookback_window=10 min` in notebook 05 turns that old row into the default `0`. Online it doesn't.
# MAGIC
# MAGIC Safe options:
# MAGIC 1. Expiry job: a second job, every minute, that writes `txn_count_10m = 0` for customers
# MAGIC    whose last event is older than 10 minutes, stamped with the current time (never a future time,
# MAGIC    or the online store would zero the counter too early).
# MAGIC 2. Check the age at serving time: keep the event timestamp as a feature (`last_event_ts`) and
# MAGIC    let a pyfunc wrapper zero the counter when it is older than 10 minutes. The local template does
# MAGIC    exactly this in `serving/app.py` (`FeatureFetcher`).
# MAGIC 3. Feature Views `StreamingMode` + `RollingWindow` (notebook 03): the platform maintains the
# MAGIC    window, including expiry.

# COMMAND ----------

query = (
    spark.readStream.option("skipChangeCommits", "true").table(RAW_TRANSACTIONS)
    .writeStream.foreachBatch(update_realtime)
    .option("checkpointLocation", CHECKPOINT)
    .trigger(availableNow=True)  # tutorial: process what's new and stop; production: processingTime="10 seconds"
    .start()
)
query.awaitTermination()
print("streaming update done")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Orchestration with Lakeflow Jobs
# MAGIC The bundle in `databricks/bundle/databricks.yml` deploys a job `fraud-feature-pipeline`:
# MAGIC
# MAGIC ```
# MAGIC 02_feature_tables (mode=incremental) ──▶ 07_online_store_and_publish ──▶ 10_monitoring_and_lineage
# MAGIC              daily 00:15 UTC, retries=2, email on failure
# MAGIC ```
# MAGIC and a continuous job running this notebook with `processingTime` trigger.
# MAGIC
# MAGIC ```bash
# MAGIC cd databricks/bundle
# MAGIC databricks bundle validate
# MAGIC databricks bundle deploy -t dev
# MAGIC databricks bundle run fraud_feature_pipeline -t dev
# MAGIC ```
