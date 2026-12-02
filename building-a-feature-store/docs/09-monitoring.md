# 09. Monitoring

When a model misbehaves in production, the cause is usually data, not code. A feature store sits on the path of all feature data, so it is the natural place to watch data quality and the health of the system around it.

## 1. What to monitor

```mermaid
flowchart TB
    subgraph DATA["Data health"]
        F[Freshness<br/>age of latest value per view]
        Q[Quality<br/>nulls, ranges, types, cardinality]
        D[Drift<br/>distribution vs. training reference]
        SK[Skew<br/>online served vs. offline recomputed]
    end
    subgraph OPS["Operational health"]
        J[Pipeline runs<br/>success, duration, rows written]
        L[Serving latency<br/>p50/p99, error rate, QPS]
        C[Capacity & cost<br/>online memory, storage]
    end
    subgraph MODEL["Model health (downstream)"]
        P[Prediction distribution]
        PERF[Performance once labels arrive<br/>precision/recall, AUC]
    end
    DATA --> ALERT{{Alerts / dashboards}}
    OPS --> ALERT
    MODEL --> ALERT
```

| Signal | Metric | Example threshold (fraud) |
|---|---|---|
| Freshness | `now − max(event_ts)` per feature view | daily view > 26 h → page |
| Completeness | % null per feature | `amount_avg_30d` null rate > 5 % |
| Validity | range/type checks | `txn_count_24h < 0` → fail pipeline |
| Volume | rows written vs. 7-day average | −50 % → warn |
| Drift | PSI / Wasserstein / K-S vs. training data | PSI > 0.2 → investigate |
| Skew | mismatch rate online vs. offline for the same (key, ts) | > 1 % → investigate |
| Latency | online lookup p99 | > 10 ms |

## 2. The monitoring loop

```mermaid
flowchart LR
    REF[(Reference:<br/>training set snapshot)] --> CMP
    CUR[(Current:<br/>last day served features)] --> CMP[Compare distributions<br/>per feature]
    CMP --> REP[Drift report<br/>HTML / table]
    REP --> DEC{Drift?}
    DEC -->|no| OK[Store metrics]
    DEC -->|yes| INV[Investigate:<br/>upstream change? real-world shift?]
    INV -->|bug| FIX[Fix pipeline → backfill]
    INV -->|real shift| RETRAIN[Retrain model<br/>with recent data]
```

## 3. Where checks run

1. In the pipeline (blocking): schema, nulls, ranges *before* writing. Bad data is never materialized.
2. Scheduled (non-blocking): freshness, drift, volume, compared against references.
3. In serving (continuous): latency, error rates, missing-key rates, logged vectors.

## 4. Training-serving skew detection

Log the online feature vectors you serve (with key + timestamp). Later, recompute the same rows through the offline PIT path and compare:

```
skew_rate(feature) = mean( |online_value − offline_value| > tolerance )
```

Common causes: different window edges, time zones, null handling, a stale online store, code drift between UDF versions.

## Checklist

- [ ] Blocking validation in every pipeline.
- [ ] Freshness alert per feature view (based on TTL/schedule).
- [ ] Drift report against the training reference on a schedule.
- [ ] Serving latency and missing-key metrics.
- [ ] Served vectors logged for skew analysis and retraining.

Next: [10. The framework: step by step](10-framework-step-by-step.md)
