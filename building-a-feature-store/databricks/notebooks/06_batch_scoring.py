# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06 · Batch scoring with automatic feature lookup  *(Framework phase 8, offline path)*
# MAGIC
# MAGIC Goal: score many transactions at once. You pass only keys + timestamp + request fields,
# MAGIC and `fe.score_batch` looks up the features (point-in-time), runs the on-demand functions and
# MAGIC applies the model, all from the metadata packaged by `fe.log_model`.
# MAGIC
# MAGIC Concept: the batch path uses the *same* feature definitions as training, so there is no
# MAGIC re-implementation and no skew. Columns you *do* pass in `df` override the lookup for that
# MAGIC feature (useful for what-if analysis).
# MAGIC
# MAGIC Which model: the `model_path` widget (notebook 00) picks `SERVING_MODEL@champion`.
# MAGIC
# MAGIC | `model_path` | Model | Where stored features come from | On-demand features |
# MAGIC |---|---|---|---|
# MAGIC | A | `fraud_model` (notebook 05) | as-of join on the Delta feature tables (offline store) | `FeatureFunction`s: ratio, z-score, is_foreign (need `amount`, `txn_country`) |
# MAGIC | B | `fraud_model_fv` (notebook 03) | aggregations computed point-in-time from `raw_transactions` | `CustomUDF`s: ratio, z-score (need `amount`) |
# MAGIC
# MAGIC Batch scoring never reads the online store; that is only for real-time serving (notebook 08).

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

batch_df = spark.sql(f"""
  SELECT transaction_id, customer_id, merchant_id, event_timestamp, amount, txn_country
  FROM {RAW_TRANSACTIONS}
  WHERE event_timestamp >= (SELECT max(event_timestamp) FROM {RAW_TRANSACTIONS}) - INTERVAL 1 DAY
""")

# COMMAND ----------

batch_df.display()

# COMMAND ----------

# batch_df carries the keys + timestamp (for the lookups) and the request fields amount, txn_country
# (inputs of the on-demand functions). Both paths ignore the columns they don't use.
model_uri = f"models:/{SERVING_MODEL}@champion"
print("scoring with", model_uri)
predictions = fe.score_batch(model_uri=model_uri, df=batch_df)

# COMMAND ----------

predictions.display()

# COMMAND ----------

predictions = predictions.withColumn("scored_at", F.current_timestamp()).withColumn("model_uri", F.lit(model_uri))
display(predictions.select("transaction_id", "customer_id", "amount", "txn_country", "prediction").limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC `prediction` holds the model output. With the sklearn flavor that is the class label (0/1).
# MAGIC For probabilities, wrap the model in an `mlflow.pyfunc.PythonModel` that returns
# MAGIC `predict_proba[:, 1]` before calling `fe.log_model`.

# COMMAND ----------

PREDICTIONS_TABLE

# COMMAND ----------

(predictions.write.mode("append").option("mergeSchema", "true").saveAsTable(PREDICTIONS_TABLE))
display(spark.sql(f"SELECT prediction, count(*) n FROM {PREDICTIONS_TABLE} GROUP BY 1"))
