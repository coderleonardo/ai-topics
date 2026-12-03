# 04. The Transformation Layer

Operational ML needs new data turned into feature values regularly, so models predict with an up-to-date view of the world. A feature store either orchestrates these transformations or ingests values produced by pipelines you already run. Most teams start with existing pipelines, so the feature store must be gradually adoptable.

## 1. Three transformation modes

A feature is computed in one of three modes, depending on when its inputs are available and how fresh it must be. The diagram shows where each mode reads from and where it writes.

```mermaid
flowchart TB
    subgraph B["Batch: data at rest"]
        direction LR
        B1[(Lake / warehouse)] --> B2["Scheduled job<br/>(SQL, Spark, DuckDB)<br/>hourly / daily"] -->|append| B3[(Offline store)]
        B3 -->|"materialize<br/>(copy the latest value)"| B4[(Online store)]
    end
    subgraph S["Streaming: data in motion"]
        direction LR
        S1[[Event stream]] --> S2["Stream processor<br/>(Flink, Spark Structured Streaming)<br/>windowed state"] -->|overwrite the latest value| S3[(Online store)]
        S2 -->|append| S4[(Offline store)]
    end
    subgraph O["On-demand: data at request time"]
        direction LR
        O1[/Request payload/] --> O3["Function run by the feature server<br/>at request time (and again at training)"]
        O2[(Stored features<br/>read from the online store)] --> O3
        O3 --> O4[Feature value<br/>never stored]
    end
    B ~~~ S ~~~ O
```

| | Batch | Streaming | On-demand |
|---|---|---|---|
| Freshness | hours–days | seconds–minutes | instant |
| Cost/complexity | low | high | low–medium |
| Compute location | warehouse/Spark | stream engine | serving path (latency budget!) |
| Typical features | 30-day averages, profiles, label-based rates | short-window counts, last event | ratios vs. request, distances, string matches |
| Fraud example | `amount_avg_30d` | `txn_count_10m` | `amount_vs_avg_30d_ratio` |
| Training data | rows the job appended to the offline store | rows the stream appended to the offline store (or a batch backfill of the same logic) | the same function re-run on offline values and stored request data |

Rule: use the cheapest mode that meets the freshness requirement. Ask "how much model lift does fresher data buy?" before going streaming.

### Where each mode writes

A streaming feature is not only appended. Each time an event arrives, the stream processor updates the feature and writes it to both stores:

| Where | How | Why |
|---|---|---|
| Offline store | appends a new row with its timestamp | history, for training |
| Online store | overwrites the latest value for that key | the current value, for real-time inference |

Example (fraud use case), `txn_count_10m` for card `c1`:

| Event | Offline store after the event | Online store after the event |
|---|---|---|
| 09:00 | 1 row: (09:00, 1) | 1 |
| 09:04 | 2 rows: (09:00, 1), (09:04, 3) | 3 |

The online write is the reason to stream at all. If the stream only appended to the offline store, the new value would wait for the next materialization run, hours later; writing straight to the online store makes it fresh within seconds. A batch feature takes the other route: the job appends to the offline store, and materialization copies the latest value to the online store ([06 §3](06-storage-offline-online.md#3-materialization)).

The stream does not feed on-demand functions directly. An on-demand function takes the request payload plus stored features read from the online store, and a stored feature may have been written there by the stream or by materialization; the function cannot tell the difference ([§4](#4-on-demand-transformations)).

In the fraud example one transaction plays two roles. As a request, it is scored right away, and its amount feeds the on-demand ratio. As an event, it is also published to the stream, which updates `txn_count_10m` for the next requests. Whether the current transaction counts in its own `txn_count_10m` must be the same in training and serving ([07 §3](07-serving.md#3-rules-that-prevent-skew), rule 4).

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

An on-demand feature is computed at the moment of the prediction because one of its inputs exists only in the request. It is never precomputed and never stored, in either store. Instead, a small function registered in the feature store combines the request value with stored features, and the same function runs again when training data is built.

Example (fraud use case): `amount_vs_avg_30d_ratio` is the amount of the transaction being scored divided by the customer's 30-day average amount.

- `amount_avg_30d` is known in advance: a batch job computes it, and materialization puts it in the online store.
- `amount` is not: it exists only when the payment arrives, inside the request.

So the ratio cannot be computed ahead of time. It is computed when the request arrives, by `amount / amount_avg_30d`.

At real-time inference, customer 42 pays 900.00 on Nov 10 at 09:30:

| Step | What happens | Value |
|---|---|---|
| 1 | The request arrives with the amount | `amount = 900.00` |
| 2 | Online lookup for customer 42 | `amount_avg_30d = 40.00` |
| 3 | The on-demand function runs | `900.00 / 40.00 = 22.50` |
| 4 | The model receives the vector, ratio included | `22.50` |

At training, months later, the same transaction is one row of the entity dataframe. The transactions table stored the amount, so the row already carries it:

| Step | What happens | Value |
|---|---|---|
| 1 | The training row has the key, the timestamp and the amount | customer 42, Nov 10 09:30, `amount = 900.00` |
| 2 | The point-in-time join fetches the average as of 09:30 | `amount_avg_30d = 40.00` |
| 3 | The same on-demand function runs | `900.00 / 40.00 = 22.50` |

Both paths give 22.50 because the same function ran on the same inputs (this is transaction t2 of the [TTL walkthrough](03-data-model.md#5-ttl-time-to-live)). That is why the function lives in the feature store and not in the model service. If the API computed the ratio its own way, rounded or with a different rule for a missing average, while training computed it another way, the model would see different numbers in production than in training: training-serving skew. `is_foreign_txn` follows the same pattern, comparing `txn_country` from the request with `home_country` from the stored customer profile.

Rules for on-demand features:

1. The request fields must be kept in history. If the transactions table did not store `amount`, the ratio could not be computed for training rows, and the feature could not be used.
2. Keep the function cheap and pure. It runs inside the latency budget of every request, so it should be simple arithmetic or a comparison (under about 1 ms), deterministic, and without calls to other systems. Anything heavy belongs in batch or streaming.
3. Decide the missing-value result inside the function. Here the ratio is -1 when the average is missing, so both paths return the same value.

Example code (fraud use case, `local/feature_repo/on_demand.py`):

```python
def txn_request_features(inputs: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    avg = inputs["amount_avg_30d"].replace(0, np.nan)
    out["amount_vs_avg_30d_ratio"] = (inputs["amount"] / avg).fillna(-1.0)
    out["is_foreign_txn"] = (inputs["txn_country"] != inputs["home_country"]).astype("int64")
    return out
```

## 5. Orchestration and backfills

The scheduled flow for a batch feature:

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
- [ ] Streaming features write to both stores.
- [ ] On-demand functions are shared between training and serving.

Next: [05. Point-in-time correctness](05-point-in-time-correctness.md)
