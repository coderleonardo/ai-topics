"""Batch + streaming-log feature computation with DuckDB (the Transformation layer).

Feast is a *virtual* feature store: it does not run batch transformations itself.
This script plays the role of your existing pipelines (dbt/Spark/SQL) and writes
timestamped feature tables to the OFFLINE store (Parquet files):

  data/features/customer_profile.parquet    daily snapshot, entity=customer
  data/features/customer_txn_stats.parquet  daily snapshot, entity=customer
  data/features/merchant_risk.parquet       daily snapshot, entity=merchant (label-delayed)
  data/features/customer_realtime.parquet   per-event log of the streaming feature (backfill)

Window semantics (see docs/12-use-case-fraud.md):
  * Snapshot at day D 00:00 UTC ("valid as of D") uses events in [D - window, D)  -> no leakage
  * merchant_fraud_rate_30d uses labels in [D - 37d, D - 7d)  (7-day label latency)
  * customer_realtime at event t uses events in [t - 10 min, t] (includes current txn)

The script is idempotent: running it again overwrites the outputs with identical rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

LOCAL_DIR = Path(__file__).resolve().parents[1]
LABEL_DELAY_DAYS = 7


def build_features(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute(f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{raw_dir / 'transactions.parquet'}')")
    con.execute(f"CREATE VIEW customers AS SELECT * FROM read_parquet('{raw_dir / 'customers.parquet'}')")
    con.execute(f"CREATE VIEW merchants AS SELECT * FROM read_parquet('{raw_dir / 'merchants.parquet'}')")

    # One snapshot per COMPLETE day boundary: D = day after first event .. midnight of the last event's day.
    # Never emit a snapshot stamped in the future or built from a partial day.
    con.execute(
        """
        CREATE TABLE snapshot_days AS
        SELECT CAST(d AS TIMESTAMPTZ) AS snapshot_ts
        FROM generate_series(
            date_trunc('day', (SELECT min(event_timestamp) FROM transactions)) + INTERVAL 1 DAY,
            date_trunc('day', (SELECT max(event_timestamp) FROM transactions)),
            INTERVAL 1 DAY) AS g(d)
        """
    )

    queries = {
        # ---------------- customer_profile (daily) ----------------
        "customer_profile": """
            SELECT c.customer_id,
                   s.snapshot_ts                                         AS event_timestamp,
                   c.home_country,
                   c.credit_limit,
                   CAST(date_diff('day', c.signup_timestamp, s.snapshot_ts) AS BIGINT) AS account_age_days,
                   now()                                                 AS created_timestamp
            FROM customers c
            JOIN snapshot_days s ON s.snapshot_ts >= c.signup_timestamp
        """,
        # ---------------- customer_txn_stats (daily) ----------------
        "customer_txn_stats": """
            WITH grid AS (
                SELECT c.customer_id, s.snapshot_ts
                FROM customers c
                JOIN snapshot_days s ON s.snapshot_ts >= c.signup_timestamp
            )
            SELECT g.customer_id,
                   g.snapshot_ts AS event_timestamp,
                   CAST(count(t.transaction_id) FILTER (WHERE t.event_timestamp >= g.snapshot_ts - INTERVAL 1 DAY) AS BIGINT)
                                                                                    AS txn_count_24h,
                   coalesce(sum(t.amount) FILTER (WHERE t.event_timestamp >= g.snapshot_ts - INTERVAL 1 DAY), 0.0)
                                                                                    AS amount_sum_24h,
                   CAST(count(t.transaction_id) FILTER (WHERE t.event_timestamp >= g.snapshot_ts - INTERVAL 7 DAY) AS BIGINT)
                                                                                    AS txn_count_7d,
                   avg(t.amount)                                                    AS amount_avg_30d,
                   stddev_samp(t.amount)                                            AS amount_std_30d,
                   CAST(count(DISTINCT t.merchant_id) AS BIGINT)                    AS distinct_merchants_30d,
                   now()                                                            AS created_timestamp
            FROM grid g
            LEFT JOIN transactions t
              ON t.customer_id = g.customer_id
             AND t.event_timestamp >= g.snapshot_ts - INTERVAL 30 DAY
             AND t.event_timestamp <  g.snapshot_ts            -- strictly before the snapshot
            GROUP BY g.customer_id, g.snapshot_ts
        """,
        # ---------------- merchant_risk (daily, label-delayed) ----------------
        "merchant_risk": f"""
            SELECT m.merchant_id,
                   s.snapshot_ts AS event_timestamp,
                   CAST(count(t.transaction_id) FILTER (WHERE t.event_timestamp >= s.snapshot_ts - INTERVAL 7 DAY) AS BIGINT)
                                                                                    AS merchant_txn_count_7d,
                   avg(t.is_fraud) FILTER (
                       WHERE t.event_timestamp <  s.snapshot_ts - INTERVAL {LABEL_DELAY_DAYS} DAY
                         AND t.event_timestamp >= s.snapshot_ts - INTERVAL {30 + LABEL_DELAY_DAYS} DAY)
                                                                                    AS merchant_fraud_rate_30d,
                   now()                                                            AS created_timestamp
            FROM merchants m
            CROSS JOIN snapshot_days s
            LEFT JOIN transactions t
              ON t.merchant_id = m.merchant_id
             AND t.event_timestamp >= s.snapshot_ts - INTERVAL {30 + LABEL_DELAY_DAYS} DAY
             AND t.event_timestamp <  s.snapshot_ts
            GROUP BY m.merchant_id, s.snapshot_ts
        """,
        # ---------------- customer_realtime (per event, streaming backfill) ----------------
        # What the stream processor would have emitted after each transaction.
        "customer_realtime": """
            SELECT customer_id,
                   CAST(event_timestamp AS TIMESTAMPTZ) AS event_timestamp,
                   CAST(count(*) OVER w AS BIGINT) AS txn_count_10m,
                   sum(amount)   OVER w            AS amount_sum_10m,
                   now()                           AS created_timestamp
            FROM transactions
            WINDOW w AS (PARTITION BY customer_id ORDER BY event_timestamp
                         RANGE BETWEEN INTERVAL 10 MINUTE PRECEDING AND CURRENT ROW)
        """,
    }

    counts: dict[str, int] = {}
    for name, sql in queries.items():
        rel = con.sql(sql)
        df = rel.df()
        _validate(name, df)
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        counts[name] = len(df)
    return counts


def _validate(name: str, df) -> None:
    """Blocking data-quality checks: bad data never reaches the offline store."""
    if df.empty:
        raise ValueError(f"{name}: produced 0 rows")
    if df["event_timestamp"].isna().any():
        raise ValueError(f"{name}: null event_timestamp")
    for col in df.columns:
        if col.startswith(("txn_count", "merchant_txn_count")) and (df[col] < 0).any():
            raise ValueError(f"{name}.{col}: negative counts")
    if "merchant_fraud_rate_30d" in df and not df["merchant_fraud_rate_30d"].dropna().between(0, 1).all():
        raise ValueError(f"{name}.merchant_fraud_rate_30d outside [0, 1]")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=LOCAL_DIR / "data" / "raw")
    p.add_argument("--out", type=Path, default=LOCAL_DIR / "data" / "features")
    args = p.parse_args()
    for name, n in build_features(args.raw, args.out).items():
        print(f"{name:<20} {n:>9,} rows -> {args.out / (name + '.parquet')}")


if __name__ == "__main__":
    main()
