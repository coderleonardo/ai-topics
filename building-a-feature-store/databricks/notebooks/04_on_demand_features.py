# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 · On-demand features as Unity Catalog Python functions  *(Framework phase 5)*
# MAGIC
# MAGIC Goal: create the request-time features (`amount_vs_avg_ratio`, `amount_zscore`,
# MAGIC `is_foreign_txn`) as UC Python UDFs.
# MAGIC
# MAGIC Concept: an on-demand feature is computed at request time from request data + stored
# MAGIC features. The *same* UC function runs:
# MAGIC - offline inside `create_training_set` / `score_batch` (via `FeatureFunction`), and
# MAGIC - online inside Model Serving / Feature Serving.
# MAGIC
# MAGIC One function, two execution paths, so there is no training-serving skew. This is the Databricks
# MAGIC equivalent of Feast's `@on_demand_feature_view` (`local/feature_repo/on_demand.py`).
# MAGIC
# MAGIC Missing-value gotcha (from the docs): a missing upstream feature arrives as `None` in
# MAGIC `score_batch` and as `NaN` in online serving, so the UDF must handle both.
# MAGIC Keep UDFs pure, fast and dependency-free.
# MAGIC
# MAGIC Requirements: DBR 13.3 LTS ML+ or serverless. Privileges: `CREATE FUNCTION` on the schema.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

FN_AMOUNT_RATIO

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FN_AMOUNT_RATIO}(amount DOUBLE, amount_avg_30d DOUBLE)
RETURNS DOUBLE
LANGUAGE PYTHON
COMMENT 'amount / customer 30d average; -1.0 when not computable (same sentinel as local template)'
AS $$
import math
if amount is None or amount_avg_30d is None:
    return -1.0
if isinstance(amount_avg_30d, float) and (math.isnan(amount_avg_30d) or amount_avg_30d == 0.0):
    return -1.0
return float(amount) / float(amount_avg_30d)
$$
""")

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FN_AMOUNT_ZSCORE}(amount DOUBLE, amount_avg_30d DOUBLE, amount_std_30d DOUBLE)
RETURNS DOUBLE
LANGUAGE PYTHON
COMMENT '(amount - avg) / std over the customer 30d window; -1.0 when not computable'
AS $$
import math
vals = [amount, amount_avg_30d, amount_std_30d]
if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals) or amount_std_30d == 0.0:
    return -1.0
return (float(amount) - float(amount_avg_30d)) / float(amount_std_30d)
$$
""")

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FN_IS_FOREIGN}(txn_country STRING, home_country STRING)
RETURNS BIGINT
LANGUAGE PYTHON
COMMENT '1 if the transaction country differs from the customer home country, else 0'
AS $$
if txn_country is None or home_country is None:
    return 0
if isinstance(home_country, float):  # NaN online
    return 0
return int(txn_country.upper() != home_country.upper())
$$
""")

# COMMAND ----------

# MAGIC %md ## Unit-test the functions in SQL (same cases as `local/tests/test_feature_definitions.py`)

# COMMAND ----------

result = spark.sql(f"""
SELECT {FN_AMOUNT_RATIO}(100.0, 25.0)        AS ratio,      -- 4.0
       {FN_AMOUNT_RATIO}(50.0, NULL)         AS ratio_null, -- -1.0
       {FN_AMOUNT_ZSCORE}(100.0, 25.0, 10.0) AS z,          -- 7.5
       {FN_AMOUNT_ZSCORE}(10.0, 0.0, 0.0)    AS z_zero,     -- -1.0
       {FN_IS_FOREIGN}('US', 'BR')           AS foreign,    -- 1
       {FN_IS_FOREIGN}('BR', 'br')           AS domestic,   -- 0
       {FN_IS_FOREIGN}('US', NULL)           AS unknown     -- 0
""").first()
assert (result.ratio, result.ratio_null, result.z, result.z_zero) == (4.0, -1.0, 7.5, -1.0)
assert (result.foreign, result.domestic, result.unknown) == (1, 0, 0)
print("on-demand functions OK:", result)

# COMMAND ----------

# MAGIC %md
# MAGIC Versioning rule: never change a function in place while an endpoint uses it. Create
# MAGIC `amount_vs_avg_ratio_v2`, retrain, redeploy, then drop the old one.
