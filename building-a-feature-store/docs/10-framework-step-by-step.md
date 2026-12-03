# 10. The Framework: Building a Feature Store Step by Step

This is the core of the template: a phase-by-phase method that works with any tool. Each phase has a goal, activities, deliverables, and an exit gate (don't move on until it passes). The [local](../local/README.md) and [Databricks](../databricks/README.md) implementations follow the same phases.

## Overview

```mermaid
flowchart TD
    P0["Phase 0<br/>Assess the need"] --> P1["Phase 1<br/>Use case, prediction moment & entities"]
    P1 --> P2["Phase 2<br/>Inventory data sources"]
    P2 --> P3["Phase 3<br/>Design the feature catalog"]
    P3 --> P4["Phase 4<br/>Choose architecture & tools"]
    P4 --> P5["Phase 5<br/>Build transformations"]
    P5 --> P6["Phase 6<br/>Offline store & PIT training sets"]
    P6 --> P7["Phase 7<br/>Online store & materialization"]
    P7 --> P8["Phase 8<br/>Serving"]
    P8 --> P9["Phase 9<br/>Registry, governance & lineage"]
    P9 --> P10["Phase 10<br/>Monitoring"]
    P10 --> P11["Phase 11<br/>CI/CD & operations"]
    P11 -.new features / models.-> P3
    P10 -.drift / bugs.-> P5

    classDef design fill:#e8f0fe,stroke:#4a6fd0
    classDef build fill:#e6f4ea,stroke:#3a8f50
    classDef run fill:#fef3e0,stroke:#c98a1a
    class P0,P1,P2,P3,P4 design
    class P5,P6,P7,P8 build
    class P9,P10,P11 run
```

Design (0–4) → Build (5–8) → Run (9–11). Iterate: each new model goes back to Phase 3.

---

## Phase 0: Assess the need
Goal: confirm a feature store is worth it and set the scope.

Activities
- Apply the decision tree in [01 §6](01-what-is-a-feature-store.md#6-when-do-you-need-one).
- List current pain: skew incidents, duplicated pipelines, time-to-production.
- Define success metrics (e.g. "new feature to production in < 1 week", "zero skew incidents").

Deliverable: one-page scope note.
Exit gate: sponsor agrees; first use case chosen.

## Phase 1: Use case, prediction moment and entities
Goal: describe *exactly* when and how predictions are made.

Activities
- Define the prediction moment and the latency budget. It is either an event (real-time: "when a card transaction is authorized", p99 < 50 ms) or a schedule (batch: "every Monday for every customer", results by 06:00). This choice decides the timestamp key of the training rows and whether you need an online store.
- Define the label and its latency (in fraud, `is_fraud` is confirmed by chargeback up to ~7 days later).
- Identify the entities and the join keys available at prediction time (in fraud: `customer_id`, `merchant_id`).
- Define request data, if any: values that only exist at prediction time (in fraud: `amount`, `txn_country`, `channel`).

Deliverable: use-case card ([12](12-use-case-fraud.md) is the filled-in example).
Exit gate: every join key exists in the request; label timing is known.

## Phase 2: Inventory data sources
Goal: know where every input comes from and how fresh it is. Example rows from the fraud use case:

| Source | Type | Owner | Freshness | Event-time column | Access |
|---|---|---|---|---|---|
| `transactions` | event log / table | payments | real-time stream + hourly lake dump | `event_timestamp` | Kafka / S3 |
| `customers` | OLTP via CDC | CRM | daily | `updated_at` | lake |
| `merchants` | reference table | risk | weekly | `updated_at` | lake |

Exit gate: each source has an event-time column and a known retention ≥ training horizon.

## Phase 3: Design the feature catalog
Goal: a reviewed list of features with exact semantics.

Feature catalog template (one row per feature; the example row is from the fraud use case):

| Feature | Entity | Source | Mode | Window / edge | Freshness | TTL | Null policy | Owner | PII |
|---|---|---|---|---|---|---|---|---|---|
| `amount_avg_30d` | customer | transactions | batch daily | `[D-30d, D)` | ≤ 24 h | 2 d | NaN → model handles | fraud-ds | no |

Activities
- Search the registry first: reuse existing features for the same entities before designing new ones ([08 §7](08-registry-governance-lineage.md#7-how-to-access-the-registry)).
- Brainstorm from domain hypotheses. Each feature should come with a *reason* it might predict the label.
- Choose the cheapest mode that meets freshness ([04](04-transformations.md)).
- Group features into feature views (same entity + source + schedule).
- Apply naming conventions ([03 §7](03-data-model.md#7-naming-conventions-adopt-them-as-part-of-the-framework)).

Exit gate: peer review approved; every feature has window edges and null policy.

## Phase 4: Choose architecture and tools
Goal: map each component to a technology.

| Component | Question | Local template | Databricks template |
|---|---|---|---|
| Transformation | Where do batch/stream/on-demand run? | DuckDB SQL · push simulator · Feast ODFV | Spark/Feature Views · StreamSource · UC Python UDF |
| Offline store | Where is history? | Parquet files | Delta tables in Unity Catalog |
| Online store | Latency/QPS? | Redis | Lakebase online store |
| Serving | Who calls? | FastAPI + Feast SDK | Model Serving / Feature Serving endpoint |
| Registry | Catalog? | Feast file registry + UI | Unity Catalog |
| Orchestration | Scheduler? | Prefect | Lakeflow Jobs / Feature View triggers |
| Monitoring | Drift/quality? | Evidently | Lakehouse Monitoring / data profiling |
| Model registry | Lineage? | MLflow | MLflow in UC |

See [11. Tool landscape](11-tool-landscape.md). Exit gate: architecture diagram approved, with cost estimate.

## Phase 5: Build transformations
Goal: leak-free, idempotent, tested pipelines.

1. Implement batch SQL/Spark with explicit window edges.
2. Implement streaming (or simulate it) for short windows.
3. Implement on-demand UDFs as pure functions with unit tests.
4. Add blocking validation (schema, nulls, ranges).
5. Backfill the full training horizon.

Exit gate: unit tests pass; backfill complete; row counts reconcile with sources.

## Phase 6: Offline store and point-in-time training sets
Goal: reproducible, leak-free training data.

1. Register sources, entities, feature views (with TTL) in the registry.
2. Build the entity spine: keys + prediction timestamps + labels ([05 §3](05-point-in-time-correctness.md#3-the-as-of-join-training)).
3. Retrieve features with a PIT join ([05](05-point-in-time-correctness.md)).
4. Split by time, train, and evaluate against a baseline without the new features.
5. Log the model with its feature list (feature service) to the model registry.

Exit gate: PIT unit test passes; model beats baseline on the time-split validation set.

## Phase 7: Online store and materialization
Goal: the latest values available within the latency budget. Skip this phase for a batch-only use case: batch scoring reads the offline store ([02 §5](02-architecture-and-layers.md#5-architecture-patterns)).

1. Provision the online store and size it (entities × features × bytes × replication).
2. Run the first full materialization, then schedule incremental runs aligned with feature freshness.
3. Connect streaming writes for streaming features.
4. Verify that online values = latest offline values for a sample of keys.

Exit gate: consistency check passes; lookup p99 within budget.

## Phase 8: Serving
Goal: the model in production with the same features as in training.

1. Build the inference path: for real-time, service-side or model-embedded lookup; for batch, a scoring job that retrieves features as of the scoring time and writes a predictions table.
2. Retrieve through the feature service (same list, same order).
3. Apply the same null policy packaged with the model.
4. Define fallbacks (missing keys, store down, timeouts).
5. Log served vectors + predictions.
6. Load-test.

Exit gate: end-to-end test returns predictions within the latency budget; shadow-mode results match offline expectations.

## Phase 9: Registry, governance and lineage
Goal: features are discoverable, owned and safe to change.

- Owners, descriptions, tags (domain, PII, tier) on every object.
- Access control per domain.
- Lineage visible from source to endpoint.
- Versioning and deprecation policy published.

Exit gate: a new team member can find, understand and reuse a feature without asking.

## Phase 10: Monitoring
Goal: detect data problems before the model owners do.

- Freshness alerts per feature view.
- Drift reports against the training reference.
- Skew checks on logged vectors.
- Serving latency/error dashboards.

Exit gate: alerts tested by deliberately breaking a pipeline in staging.

## Phase 11: CI/CD and operations
Goal: safe, repeatable change.

```mermaid
flowchart LR
    A[Commit] --> B[Lint + unit tests<br/>+ PIT test]
    B --> C[Plan diff<br/>feast plan / bundle validate]
    C --> D[Deploy to staging<br/>apply + backfill sample]
    D --> E[Integration test<br/>train + serve smoke]
    E --> F[Manual approval]
    F --> G[Deploy to prod<br/>apply + backfill + materialize]
```

- Separate environments (dev / staging / prod): different registries, catalogs or schemas.
- Runbooks: backfill, re-materialize, rollback a feature service, rotate credentials.
- Cost reviews: online store size, streaming jobs, unused features.

Exit gate: a feature change goes from PR to production without manual steps except approval.

---

## Maturity model

| Level | Name | Characteristics |
|---|---|---|
| 0 | Ad hoc | Features in notebooks; re-implemented for production |
| 1 | Shared tables | Feature tables in the warehouse, no PIT, no online |
| 2 | Offline feature store | Registry + PIT training sets + batch scoring |
| 3 | Online feature store | Online store + materialization + real-time serving |
| 4 | Real-time feature platform | Streaming + on-demand features, monitoring, CI/CD, self-service |

The local template takes you to level 4 (simulated). The Databricks template targets level 4 (production-grade).

## Master checklist

- [ ] P0 scope note · [ ] P1 use-case card · [ ] P2 source inventory · [ ] P3 feature catalog reviewed
- [ ] P4 architecture approved · [ ] P5 pipelines + backfill · [ ] P6 PIT training + model logged
- [ ] P7 online consistent · [ ] P8 serving within budget · [ ] P9 governance
- [ ] P10 alerts tested · [ ] P11 CI/CD
