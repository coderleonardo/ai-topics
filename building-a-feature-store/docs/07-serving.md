# 07. The Serving Layer

Feature stores serve feature data to models. A model needs a consistent view of features across training and serving: the definitions used in training must match exactly what online serving delivers. When they don't, you get training-serving skew, which causes serious and hard-to-debug performance problems.

The serving layer hides the logic and processing behind a feature and gives every environment one canonical way to access it.

## 1. Four serving paths

There are three ways to read features, and a fourth step that adds computed features on top of them. Two read the offline store and serve training and batch scoring. One reads the online store and serves real-time inference. On-demand features are computed by the same functions in all three.

```mermaid
flowchart LR
    OFF[("Offline store<br/>all values, with timestamps")]
    ON[("Online store<br/>latest value per entity")]
    REQ[/"Request data<br/>online: the live request<br/>offline: request data stored<br/>with each historical row"/]

    subgraph OFFLINE["Offline paths: SDK, minutes"]
        H["① Historical retrieval<br/>keys + one timestamp per row<br/>→ point-in-time join"]
        BS["② Batch retrieval<br/>many keys, as of the scoring time"]
    end

    subgraph ONLINE["Online path: API, milliseconds"]
        OL["③ Online lookup<br/>keys → latest values"]
    end

    ODF{{"④ On-demand functions<br/>same code in every path"}}

    OFF --> H --> TRAIN[Training set]
    OFF --> BS --> PRED[(Predictions table)]
    ON --> OL --> MODEL[Real-time model service]
    REQ --> ODF
    ODF -. adds computed features .-> H
    ODF -.-> BS
    ODF -.-> OL
```

How to read it: solid arrows are reads, from a store through a path to a consumer. The dotted arrows show the on-demand functions plugging into each path, so a feature like `amount_vs_avg_30d_ratio` is computed the same way in training, batch scoring and real-time inference. Its request input is the live request online, and the request data stored with each historical row offline.

| Path | Reads | Input | Output | Latency | Used for |
|---|---|---|---|---|---|
| ① Historical retrieval | offline store | one row per prediction to rebuild: keys, prediction timestamp, label | the same rows with each feature as it was at that timestamp ([05 §3](05-point-in-time-correctness.md#3-the-as-of-join-training)) | minutes | training, backtests |
| ② Batch retrieval | offline store | a list of keys and one scoring time | one feature row per key, as of the scoring time | minutes | scheduled scoring (e.g. a daily churn list) |
| ③ Online lookup | online store | the keys of one request | one feature vector with the latest values | under 10 ms | real-time inference |
| ④ On-demand compute | no store: the request plus the values from ①, ② or ③ | request payload (online) or historical request data (offline) | the computed features, added to the row or vector | under 1 ms extra online | all three paths |

### Where each feature comes from, in training and in real-time inference

Real-time inference never reads the offline store. Training reads everything from the offline store, and real-time inference reads everything from the online store. Every stored feature reaches both stores, in one of two ways, and on-demand features are not stored at all:

| Feature type | How it reaches training (offline store) | How it reaches real-time inference (online store) |
|---|---|---|
| Batch (e.g. `amount_avg_30d`) | the batch job appends it | materialization copies the latest value from offline ([06 §3](06-storage-offline-online.md#3-materialization)) |
| Streaming (e.g. `txn_count_10m`) | the stream processor appends it | the stream processor overwrites the latest value directly |
| On-demand (e.g. `amount_vs_avg_30d_ratio`) | not stored: recomputed at training time by the same function, from the offline values and the historical request data | not stored: computed at request time from the online values and the request payload |

Both stores hold the same values for the same key and time, so the model sees at inference what it saw in training. For on-demand features the guarantee comes from running the same function in both paths. Batch scoring is the exception that reads the offline store at prediction time: it runs a point-in-time read as of the scoring time, with no online store involved ([05 §1](05-point-in-time-correctness.md#1-two-moments-inference-and-training)).

## 2. Real-time inference flow

The steps are the same for any real-time model: receive the request, look up stored features by key, compute on-demand features, apply the training null policy, predict, log. The diagram shows them for the fraud example.

```mermaid
sequenceDiagram
    autonumber
    participant APP as Payment app
    participant API as Fraud model service
    participant FS as Feature server / SDK
    participant ON as Online store
    participant M as Model
    APP->>API: POST /predict {customer_id, merchant_id, amount, txn_country}
    API->>FS: get_online_features(feature_service=fraud_model_v1,<br/>entity_rows=[{customer_id, merchant_id, amount, txn_country}])
    FS->>ON: multi-GET customer_txn_stats:42, customer_profile:42,<br/>merchant_risk:M7, customer_realtime:42
    ON-->>FS: latest values (+ event timestamps)
    FS->>FS: run on-demand UDFs (ratio, is_foreign)
    FS-->>API: feature vector (ordered as in training)
    API->>API: apply the SAME missing-value policy as training
    API->>M: predict_proba(vector)
    M-->>API: 0.93
    API-->>APP: {fraud_probability: 0.93, decision: "review"}
    API--)API: log features + prediction (for monitoring and future training)
```

Latency budget example (p99 50 ms total): network 10 ms · feature lookup 5 ms · on-demand 1 ms · model 10 ms · margin 24 ms.

## 3. Rules that prevent skew

1. Same feature list and order: always retrieve through a feature service tied to the model version.
2. Same transformations: on-demand UDFs run from the same code in both paths.
3. Same missing-value policy: if training filled nulls with 0, serving must too. Package the policy with the model.
4. Same window semantics: whether the current event is included must match.
5. Log what you served: store the served feature vectors. They are the best source for skew detection and for future training sets.

## 4. Model-embedded vs. service-side lookup

| Approach | How | Pros | Cons |
|---|---|---|---|
| Service-side (Feast local example) | Your API calls the feature store, then the model | Full control, any framework | You must keep lookup and model in sync |
| Model-embedded (Databricks `fe.log_model`) | Model artifact packages its feature lookups; the serving platform does the lookup automatically | Caller sends only keys, lineage guaranteed | Platform lock-in |
| Feature serving endpoint | Standalone REST endpoint that returns features for keys | Non-ML consumers, rules engines | Extra hop |

## 5. Fallbacks

What happens when the online store is down or a key is new (cold start)?
- Return defaults (population means) and flag the prediction as degraded.
- Never silently send zeros if the model wasn't trained that way.
- Set timeouts. In real-time decisions a late prediction is often worse than a slightly less accurate one (in fraud, the payment cannot wait).

## Checklist

- [ ] Every model reads features via a versioned feature service/spec.
- [ ] Missing-value policy shared between training and serving.
- [ ] Latency budget defined and measured.
- [ ] Served features + predictions are logged.
- [ ] Fallback behavior defined for missing keys and store outages.

Next: [08. Registry, governance and lineage](08-registry-governance-lineage.md)
