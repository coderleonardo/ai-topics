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

model_uri = f"models:/{FQ}.fraud_model_fv/3"
predictions = fe.score_batch(model_uri=model_uri, df=batch_df)

# COMMAND ----------

predictions.display()

# COMMAND ----------

# predictions = fe.score_batch(model_uri=f"models:/{MODEL_NAME}@champion", df=batch_df)
predictions = predictions.withColumn("scored_at", F.current_timestamp())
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
