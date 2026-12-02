# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Path A: Feature tables in Unity Catalog  *(Framework phases 5–6)*
# MAGIC
# MAGIC Goal: compute the batch features with Spark and store them as feature tables: Delta
# MAGIC tables with a primary key and a time-series key, governed by Unity Catalog.
# MAGIC
# MAGIC Concepts
# MAGIC - A *feature table* is any UC Delta table with a `PRIMARY KEY` constraint. You own the pipeline
# MAGIC   that fills it (like Feast's "virtual" model).
# MAGIC - Declaring `event_timestamp` as a time-series column (`TIMESERIES` key) enables
# MAGIC   point-in-time lookups: training rows only see values with `event_timestamp ≤` the row's time.
# MAGIC - The same Delta table is the offline store. Publishing it (notebook 07) creates the online copy.
# MAGIC
# MAGIC | Feature table | Primary key | Window rule (same as local) |
# MAGIC |---|---|---|
# MAGIC | `customer_profile` | customer_id, event_timestamp (TS) | attributes as of D |
# MAGIC | `customer_txn_stats` | customer_id, event_timestamp (TS) | `[D − w, D)` |
# MAGIC | `merchant_risk` | merchant_id, event_timestamp (TS) | fraud rate over `[D − 37d, D − 7d)` |
# MAGIC | `customer_realtime` | customer_id, event_timestamp (TS) | `[t − 10 min, t]` per event (backfill of the streaming feature) |
# MAGIC
# MAGIC Widget `mode`: `full` builds everything (first run / backfill). `incremental` recomputes only
# MAGIC the last 2 days and merges them, which is what the daily job runs (bundle).
# MAGIC
# MAGIC Requirements: DBR 13.3 LTS ML+ (16.4 LTS ML+ recommended) or serverless.
# MAGIC `databricks-feature-engineering` is preinstalled on ML runtimes.

# COMMAND ----------

# MAGIC %pip install "databricks-feature-engineering>=0.13.0" --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

dbutils.widgets.dropdown("mode", "full", ["full", "incremental"], "Build mode")
MODE = dbutils.widgets.get("mode")

from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient()
spark.conf.set("spark.sql.session.timeZone", "UTC")

# COMMAND ----------

# MAGIC %md ## 1. Snapshot calendar
# MAGIC One snapshot per complete day boundary. We never emit a snapshot stamped in the future
# MAGIC or computed from a partial day (a bug we caught in the local template).
# MAGIC In `incremental` mode only the last 2 boundaries are recomputed.

# COMMAND ----------

lookback = "2" if MODE == "incremental" else "100000"
spark.sql(f"""
CREATE OR REPLACE TEMP VIEW snapshot_days AS
WITH bounds AS (
  SELECT date_trunc('DAY', min(event_timestamp)) + INTERVAL 1 DAY AS first_d,
         date_trunc('DAY', max(event_timestamp))                 AS last_d
  FROM {RAW_TRANSACTIONS})
SELECT explode(sequence(greatest(first_d, last_d - make_interval(0,0,0,{lookback})), last_d, INTERVAL 1 DAY)) AS snapshot_ts
FROM bounds
""")
display(spark.sql("SELECT min(snapshot_ts), max(snapshot_ts), count(*) FROM snapshot_days"))

# COMMAND ----------

# MAGIC %md ## 2. Feature computations (Spark SQL)
# MAGIC Every window has explicit edges. Strictly-before (`<`) the snapshot means no leakage.

# COMMAND ----------

customer_profile_df = spark.sql(f"""
SELECT c.customer_id,
       s.snapshot_ts                                        AS event_timestamp,
       c.home_country,
       c.credit_limit,
       CAST(datediff(s.snapshot_ts, c.signup_timestamp) AS BIGINT) AS account_age_days
FROM {RAW_CUSTOMERS} c
JOIN snapshot_days s ON s.snapshot_ts >= c.signup_timestamp
""")

customer_txn_stats_df = spark.sql(f"""
WITH grid AS (
  SELECT c.customer_id, s.snapshot_ts
  FROM {RAW_CUSTOMERS} c JOIN snapshot_days s ON s.snapshot_ts >= c.signup_timestamp)
SELECT g.customer_id,
       g.snapshot_ts AS event_timestamp,
       CAST(count(t.transaction_id) FILTER (WHERE t.event_timestamp >= g.snapshot_ts - INTERVAL 1 DAY) AS BIGINT) AS txn_count_24h,
       coalesce(sum(t.amount) FILTER (WHERE t.event_timestamp >= g.snapshot_ts - INTERVAL 1 DAY), 0D)             AS amount_sum_24h,
       CAST(count(t.transaction_id) FILTER (WHERE t.event_timestamp >= g.snapshot_ts - INTERVAL 7 DAYS) AS BIGINT) AS txn_count_7d,
       avg(t.amount)                                                                                              AS amount_avg_30d,
       stddev_samp(t.amount)                                                                                      AS amount_std_30d,
       CAST(count(DISTINCT t.merchant_id) AS BIGINT)                                                              AS distinct_merchants_30d
FROM grid g
LEFT JOIN {RAW_TRANSACTIONS} t
  ON t.customer_id = g.customer_id
 AND t.event_timestamp >= g.snapshot_ts - INTERVAL 30 DAYS
 AND t.event_timestamp <  g.snapshot_ts
GROUP BY g.customer_id, g.snapshot_ts
""")

merchant_risk_df = spark.sql(f"""
SELECT m.merchant_id,
       s.snapshot_ts AS event_timestamp,
       CAST(count(t.transaction_id) FILTER (WHERE t.event_timestamp >= s.snapshot_ts - INTERVAL 7 DAYS) AS BIGINT) AS merchant_txn_count_7d,
       avg(t.is_fraud) FILTER (WHERE t.event_timestamp <  s.snapshot_ts - INTERVAL {LABEL_DELAY_DAYS} DAYS
                                 AND t.event_timestamp >= s.snapshot_ts - INTERVAL {30 + LABEL_DELAY_DAYS} DAYS) AS merchant_fraud_rate_30d
FROM {RAW_MERCHANTS} m
CROSS JOIN snapshot_days s
LEFT JOIN {RAW_TRANSACTIONS} t
  ON t.merchant_id = m.merchant_id
 AND t.event_timestamp >= s.snapshot_ts - INTERVAL {30 + LABEL_DELAY_DAYS} DAYS
 AND t.event_timestamp <  s.snapshot_ts
GROUP BY m.merchant_id, s.snapshot_ts
""")

# Streaming feature backfill: what the stream job (notebook 09) emits after each transaction.
# RANGE over epoch seconds = exact rolling window [t-600s, t], including the current event.
incremental_filter = "WHERE event_timestamp >= (SELECT min(snapshot_ts) FROM snapshot_days)"
customer_realtime_df = spark.sql(f"""
SELECT * FROM (
  SELECT customer_id, event_timestamp,
         CAST(count(*) OVER w AS BIGINT) AS txn_count_10m,
         sum(amount)   OVER w            AS amount_sum_10m
  FROM {RAW_TRANSACTIONS}
  -- in incremental mode read 10 extra minutes so the first windows are complete
  {"WHERE event_timestamp >= (SELECT min(snapshot_ts) FROM snapshot_days) - INTERVAL 10 MINUTES" if MODE == "incremental" else ""}
  WINDOW w AS (PARTITION BY customer_id ORDER BY CAST(event_timestamp AS DOUBLE)
               RANGE BETWEEN 600 PRECEDING AND CURRENT ROW))
{incremental_filter if MODE == "incremental" else ""}
""")

# COMMAND ----------

# MAGIC %md ## 3. Blocking data-quality checks
# MAGIC Bad data must never reach the offline (or online) store.

# COMMAND ----------

from pyspark.sql import functions as F


def validate(name, df, key):
    stats = df.agg(
        F.count("*").alias("rows"),
        F.sum(F.col("event_timestamp").isNull().cast("int")).alias("null_ts"),
        F.max("event_timestamp").alias("max_ts"),
        F.count_distinct(key, "event_timestamp").alias("distinct_keys"),
    ).first()
    assert stats.rows > 0, f"{name}: 0 rows"
    assert stats.null_ts == 0, f"{name}: null event_timestamp"
    assert stats.distinct_keys == stats.rows, f"{name}: duplicate primary keys"
    print(f"{name:<20} rows={stats.rows:>9,} max_ts={stats.max_ts}")


validate("customer_profile", customer_profile_df, "customer_id")
validate("customer_txn_stats", customer_txn_stats_df, "customer_id")
validate("merchant_risk", merchant_risk_df, "merchant_id")
assert merchant_risk_df.filter("merchant_fraud_rate_30d < 0 OR merchant_fraud_rate_30d > 1").count() == 0
# customer_realtime can contain identical (customer, ts) pairs only if two txns share a timestamp
customer_realtime_df = customer_realtime_df.dropDuplicates(["customer_id", "event_timestamp"])
validate("customer_realtime", customer_realtime_df, "customer_id")

# COMMAND ----------

# MAGIC %md ## 4. Create (first run) or merge (incremental) the feature tables
# MAGIC `fe.create_table(...)` creates the Delta table with the PK + TIMESERIES constraint and writes `df`.
# MAGIC `fe.write_table(..., mode="merge")` upserts by primary key, so it is idempotent.
# MAGIC
# MAGIC SQL equivalent of what `create_table` produces:
# MAGIC ```sql
# MAGIC CREATE TABLE fraud_fs.feature_store.customer_txn_stats (
# MAGIC   customer_id BIGINT NOT NULL,
# MAGIC   event_timestamp TIMESTAMP NOT NULL,
# MAGIC   txn_count_24h BIGINT, ...,
# MAGIC   CONSTRAINT customer_txn_stats_pk PRIMARY KEY (customer_id, event_timestamp TIMESERIES)
# MAGIC ) COMMENT 'Customer spending aggregates (daily snapshots)';
# MAGIC ```

# COMMAND ----------

TABLES = {
    FT_CUSTOMER_PROFILE: (customer_profile_df, ["customer_id", "event_timestamp"],
                          "Slowly changing customer attributes, daily snapshots (valid as of event_timestamp).",
                          {"mode": "batch", "freshness": "daily", "ttl": "365d", "pii": "false", "tier": "gold"}),
    FT_CUSTOMER_TXN_STATS: (customer_txn_stats_df, ["customer_id", "event_timestamp"],
                            "Customer spending aggregates, daily snapshots, windows [D-w, D).",
                            {"mode": "batch", "freshness": "daily", "ttl": "2d", "pii": "false", "tier": "gold"}),
    FT_MERCHANT_RISK: (merchant_risk_df, ["merchant_id", "event_timestamp"],
                       "Merchant risk aggregates, daily; fraud rate label-delayed by 7 days.",
                       {"mode": "batch", "freshness": "daily", "ttl": "2d", "pii": "false", "tier": "gold"}),
    FT_CUSTOMER_REALTIME: (customer_realtime_df, ["customer_id", "event_timestamp"],
                           "Rolling 10-minute counters per customer, emitted after each transaction (incl. current).",
                           {"mode": "streaming", "freshness": "seconds", "ttl": "10m", "pii": "false", "tier": "gold"}),
}

for name, (df, pks, desc, tags) in TABLES.items():
    if not spark.catalog.tableExists(name):
        fe.create_table(
            name=name,
            primary_keys=pks,
            timeseries_columns="event_timestamp",
            df=df,
            description=desc,
            tags={**tags, "owner": "fraud-ds", "domain": "payments"},
        )
        print(f"created {name}")
    else:
        fe.write_table(name=name, df=df, mode="merge")
        print(f"merged  {name}")

# COMMAND ----------

# MAGIC %md ## 5. Prepare for online publishing
# MAGIC Publishing in TRIGGERED/CONTINUOUS mode reads the table's Change Data Feed.

# COMMAND ----------

for name in FEATURE_TABLES:
    spark.sql(f"ALTER TABLE {name} SET TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')")

# Column comments document window semantics in Catalog Explorer
comments = {
    FT_CUSTOMER_TXN_STATS: {"txn_count_24h": "# txns in [D-1d, D)", "amount_avg_30d": "Mean amount in [D-30d, D)"},
    FT_MERCHANT_RISK: {"merchant_fraud_rate_30d": "Fraud rate over [D-37d, D-7d) (label-delayed)"},
    FT_CUSTOMER_REALTIME: {"txn_count_10m": "# txns in [t-10m, t], including the current one"},
}
for table, cols in comments.items():
    for col, text in cols.items():
        spark.sql(f"ALTER TABLE {table} ALTER COLUMN {col} COMMENT '{text}'")

# COMMAND ----------

# MAGIC %md ## 6. Verify

# COMMAND ----------

print(fe.get_table(name=FT_CUSTOMER_TXN_STATS).primary_keys, fe.get_table(name=FT_CUSTOMER_TXN_STATS).timeseries_columns)
display(fe.read_table(name=FT_CUSTOMER_TXN_STATS).orderBy(F.desc("event_timestamp")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC Expected: four feature tables visible under Catalog → Features (the Features UI) and
# MAGIC Catalog Explorer, each with a PK + TIMESERIES constraint, tags and comments.
# MAGIC
# MAGIC Next: `03_feature_views_declarative` (Path B, optional) or `04_on_demand_features`.
