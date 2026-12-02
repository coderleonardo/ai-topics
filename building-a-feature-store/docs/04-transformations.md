# 04. The Transformation Layer

Operational ML needs new data turned into feature values regularly, so models predict with an up-to-date view of the world. A feature store either orchestrates these transformations or ingests values produced by pipelines you already run. Most teams start with existing pipelines, so the feature store must be gradually adoptable.

## 1. Three transformation modes

```mermaid
flowchart TB
    subgraph B["Batch: data at rest"]
        B1[(Lake / warehouse)] --> B2["Scheduled job<br/>(SQL, Spark, DuckDB)<br/>hourly / daily"] --> B3[(Offline store)]
        B3 -->|materialize| B4[(Online store)]
    end
    subgraph S["Streaming: data in motion"]
        S1[[Event stream]] --> S2["Stream processor<br/>(Flink, Spark SS)<br/>windowed state"] --> S3[(Online store)]
        S2 --> S4[(Offline store<br/>log for training)]
    end
    subgraph O["On-demand: data at request time"]
        O1[/Request payload/] --> O3["UDF executed by the<br/>feature server / model"]
        O2[(Stored features)] --> O3
        O3 --> O4[Feature value<br/>never stored]
    end
```

| | Batch | Streaming | On-demand |
|---|---|---|---|
| Freshness | hours–days | seconds–minutes | instant |
| Cost/complexity | low | high | low–medium |
| Compute location | warehouse/Spark | stream engine | serving path (latency budget!) |
| Typical features | 30-day averages, profiles, label-based rates | short-window counts, last event | ratios vs. request, distances, string matches |
| Fraud example | `amount_avg_30d` | `txn_count_10m` | `amount_vs_avg_30d_ratio` |
| Training data | Offline history | Logged stream output / backfill from batch | Same UDF re-run offline on historical inputs |

Rule: use the cheapest mode that meets the freshness requirement. Ask "how much model lift does fresher data buy?" before going streaming.

## 2. Aggregations and time windows

Most valuable operational features are time-windowed aggregations (count, sum, avg, std, distinct count, min/max, last-N).

```mermaid
gantt
    title Window types over the same event stream (one bar = one window)
    dateFormat  HH:mm
    axisFormat  %H:%M
    section Tumbling 1h
    w1 :t1, 00:00, 60m
    w2 :t2, 01:00, 60m
    w3 :t3, 02:00, 60m
    section Sliding 2h, slide 1h
    s1 :s1, 00:00, 120m
    s2 :s2, 01:00, 120m
    s3 :s3, 02:00, 120m
    section Rolling 1h (ends "now")
    as of 02:30 :r1, 01:30, 60m
```

| Window | Definition | Fresh? | Cost |
|---|---|---|---|
| Tumbling | fixed, non-overlapping buckets (each hour) | stale until the bucket closes | cheapest |
| Sliding / hopping | fixed length, moves by a step (2h every 1h) | stale up to one step | medium |
| Rolling / continuous | exactly the last N units before each request | exact | most expensive (needs event-level state or tiling) |
| Lifetime | from the beginning | n/a | cheap with incremental state |

Framework recommendation: align the window type with how the model scores. For batch scoring, snapshots on the scoring schedule are enough. For real-time scoring, use daily sliding snapshots for long windows (7d, 30d), where a few hours of staleness barely changes the value, and streaming rolling windows only for short windows (10m, 1h), where it does.

## 3. Writing transformations that are leak-free

Every aggregation must answer *"as of time T, using only data with event_time ≤ T (or < T)"*.

Example (fraud use case):

```sql
-- DuckDB / Spark SQL: daily snapshot of 30-day customer stats
-- Snapshot at day D 00:00 uses transactions in [D-30d, D)
SELECT s.customer_id,
       s.snapshot_ts                                  AS event_timestamp,
       COUNT(t.transaction_id)                        AS txn_count_30d,
       AVG(t.amount)                                  AS amount_avg_30d
FROM snapshots s
LEFT JOIN transactions t
  ON t.customer_id = s.customer_id
 AND t.event_timestamp >= s.snapshot_ts - INTERVAL 30 DAY
 AND t.event_timestamp <  s.snapshot_ts            -- strictly before the snapshot
GROUP BY 1, 2;
```

### Label-derived features need a delay
A feature computed from labels (a fraud rate, a conversion rate, a default rate, a return rate) can only use labels that were already known at time T. Labels usually arrive late, so shift the window back by the label latency. In the fraud example, `merchant_fraud_rate_30d` uses `is_fraud`, and chargebacks confirm fraud up to 7 days later:

```sql
-- Only use labels at least 7 days old (assumed label latency)
AND t.event_timestamp <  s.snapshot_ts - INTERVAL 7 DAY
AND t.event_timestamp >= s.snapshot_ts - INTERVAL 37 DAY
```

## 4. On-demand transformations

Executed at request time with request data + stored features, and re-executed identically offline on historical inputs when building training data. That shared code path is what eliminates skew. Example (fraud use case):

```python
def txn_request_features(inputs: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    avg = inputs["amount_avg_30d"].replace(0, np.nan)
    out["amount_vs_avg_30d_ratio"] = (inputs["amount"] / avg).fillna(-1.0)
    out["is_foreign_txn"] = (inputs["txn_country"] != inputs["home_country"]).astype("int64")
    return out
```

Keep on-demand UDFs pure, fast (<1 ms), deterministic, dependency-light.

## 5. Orchestration and backfills

```mermaid
flowchart LR
    CRON((Schedule)) --> EXT[Extract new raw data]
    EXT --> COMP[Compute feature snapshots]
    COMP --> VAL{Validate<br/>schema · nulls · ranges}
    VAL -->|fail| ALERT[Alert + stop<br/>keep last good values]
    VAL -->|pass| WRITE[Write offline<br/>idempotent upsert by key+ts]
    WRITE --> MAT[Materialize to online]
    MAT --> MON[Update freshness metrics]
```

- Idempotency: re-running a day must produce the same rows (upsert/merge on `key + event_timestamp`).
- Backfill: when adding or fixing a feature, recompute history for the full training horizon with the same code, then re-materialize.
- Gradual adoption: existing pipelines can just write tables. The feature store registers them as sources (virtual feature store).

## Checklist

- [ ] Each feature has a mode (batch / streaming / on-demand) justified by freshness need.
- [ ] Window semantics documented (type, length, inclusive/exclusive edges).
- [ ] Label-derived features have an explicit label delay.
- [ ] Pipelines are idempotent and backfillable.
- [ ] On-demand UDFs are shared between training and serving.

Next: [05. Point-in-time correctness](05-point-in-time-correctness.md)
