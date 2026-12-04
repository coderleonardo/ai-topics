# Docs: table of contents

Theory (00–09), framework (10), tools (11) and the running example (12). The theory is general; the fraud use case appears as the example. For the reading path and the implementations, see the [main README](../README.md).

## Documents

| Doc | Topic | Sections |
|---|---|---|
| [00](00-glossary.md) | Glossary | Terms with their Feast and Databricks names |
| [01](01-what-is-a-feature-store.md) | What is a feature store? | [Feature](01-what-is-a-feature-store.md#1-what-is-a-feature) · [Problem without one](01-what-is-a-feature-store.md#2-the-problem-without-a-feature-store) · [Solution](01-what-is-a-feature-store.md#3-the-solution-define-once-use-everywhere) · [Benefits](01-what-is-a-feature-store.md#4-benefits) · [What it is not](01-what-is-a-feature-store.md#5-what-a-feature-store-is-not) · [When you need one](01-what-is-a-feature-store.md#6-when-do-you-need-one) · [Pitfalls](01-what-is-a-feature-store.md#8-pitfalls) |
| [02](02-architecture-and-layers.md) | Architecture and layers | [Reference architecture](02-architecture-and-layers.md#1-reference-architecture) · [Layers](02-architecture-and-layers.md#2-the-layers-in-detail) · [System context](02-architecture-and-layers.md#3-system-context-c4-style) · [Feature lifecycle](02-architecture-and-layers.md#4-lifecycle-of-a-single-feature) · [Patterns](02-architecture-and-layers.md#5-architecture-patterns) |
| [03](03-data-model.md) | Data model | [Core objects](03-data-model.md#1-core-objects) · [Entity](03-data-model.md#2-entity) · [Feature view](03-data-model.md#3-feature-view--feature-table) · [Timestamps](03-data-model.md#4-timestamps-the-most-important-columns) · [TTL](03-data-model.md#5-ttl-time-to-live) · [Feature service](03-data-model.md#6-feature-service--feature-spec) · [Naming](03-data-model.md#7-naming-conventions-adopt-them-as-part-of-the-framework) |
| [04](04-transformations.md) | Transformations | [Batch, streaming, on-demand](04-transformations.md#1-three-transformation-modes) · [Time windows](04-transformations.md#2-aggregations-and-time-windows) · [Leak-free transformations](04-transformations.md#3-writing-transformations-that-are-leak-free) · [On-demand](04-transformations.md#4-on-demand-transformations) · [Orchestration and backfills](04-transformations.md#5-orchestration-and-backfills) |
| [05](05-point-in-time-correctness.md) | Point-in-time correctness | [Inference vs training](05-point-in-time-correctness.md#1-two-moments-inference-and-training) · [Leakage trap](05-point-in-time-correctness.md#2-the-leakage-trap) · [As-of join](05-point-in-time-correctness.md#3-the-as-of-join-training) · [Other leakage sources](05-point-in-time-correctness.md#4-sources-of-leakage-beyond-the-join) · [Freshness simulation](05-point-in-time-correctness.md#5-freshness-simulation-advanced) · [Testing](05-point-in-time-correctness.md#6-testing-pit-correctness) |
| [06](06-storage-offline-online.md) | Storage: offline and online | [Offline store](06-storage-offline-online.md#1-offline-store) · [Online store](06-storage-offline-online.md#2-online-store) · [Materialization](06-storage-offline-online.md#3-materialization) · [Consistency](06-storage-offline-online.md#4-consistency-between-the-stores) · [Choosing technologies](06-storage-offline-online.md#5-choosing-storage-technologies) |
| [07](07-serving.md) | Serving | [Four serving paths](07-serving.md#1-four-serving-paths) · [Real-time flow](07-serving.md#2-real-time-inference-flow) · [Rules against skew](07-serving.md#3-rules-that-prevent-skew) · [Embedded vs service-side lookup](07-serving.md#4-model-embedded-vs-service-side-lookup) · [Fallbacks](07-serving.md#5-fallbacks) |
| [08](08-registry-governance-lineage.md) | Registry, governance, lineage | [What the registry stores](08-registry-governance-lineage.md#1-what-the-registry-stores) · [Definitions as code](08-registry-governance-lineage.md#2-definitions-as-code) · [Versioning](08-registry-governance-lineage.md#3-versioning-strategy) · [Lineage](08-registry-governance-lineage.md#4-lineage) · [Governance](08-registry-governance-lineage.md#5-governance) · [Where to store features](08-registry-governance-lineage.md#6-where-to-store-features-domain-not-model) · [Accessing the registry](08-registry-governance-lineage.md#7-how-to-access-the-registry) |
| [09](09-monitoring.md) | Monitoring | [What to monitor](09-monitoring.md#1-what-to-monitor) · [Monitoring loop](09-monitoring.md#2-the-monitoring-loop) · [Where checks run](09-monitoring.md#3-where-checks-run) · [Skew detection](09-monitoring.md#4-training-serving-skew-detection) |
| [10](10-framework-step-by-step.md) | Framework, step by step | [Overview](10-framework-step-by-step.md#overview) · Phases [0](10-framework-step-by-step.md#phase-0-assess-the-need) [1](10-framework-step-by-step.md#phase-1-use-case-prediction-moment-and-entities) [2](10-framework-step-by-step.md#phase-2-inventory-data-sources) [3](10-framework-step-by-step.md#phase-3-design-the-feature-catalog) [4](10-framework-step-by-step.md#phase-4-choose-architecture-and-tools) [5](10-framework-step-by-step.md#phase-5-build-transformations) [6](10-framework-step-by-step.md#phase-6-offline-store-and-point-in-time-training-sets) [7](10-framework-step-by-step.md#phase-7-online-store-and-materialization) [8](10-framework-step-by-step.md#phase-8-serving) [9](10-framework-step-by-step.md#phase-9-registry-governance-and-lineage) [10](10-framework-step-by-step.md#phase-10-monitoring) [11](10-framework-step-by-step.md#phase-11-cicd-and-operations) · [Maturity model](10-framework-step-by-step.md#maturity-model) · [Master checklist](10-framework-step-by-step.md#master-checklist) |
| [11](11-tool-landscape.md) | Tool landscape | [Comparison matrix](11-tool-landscape.md#1-comparison-matrix) · [Supporting tools](11-tool-landscape.md#2-supporting-tools-used-by-the-market) · [How to choose](11-tool-landscape.md#3-how-to-choose) · [Why Feast and Databricks](11-tool-landscape.md#4-why-this-template-uses-feast-locally-and-databricks-in-the-cloud) |
| [12](12-use-case-fraud.md) | Running example: fraud detection | [Use-case card](12-use-case-fraud.md#1-use-case-card-phase-1) · [Process overview](12-use-case-fraud.md#2-how-the-use-case-runs-process-overview) · [Data sources](12-use-case-fraud.md#3-data-sources-phase-2) · [Feature catalog](12-use-case-fraud.md#4-feature-catalog-phase-3) · [Feature service](12-use-case-fraud.md#5-feature-service) |

## Find a concept fast

| Question | Where |
|---|---|
| What does a term mean, and what is it called in Feast or Databricks? | [00](00-glossary.md) |
| Do I need a feature store? | [01 §6](01-what-is-a-feature-store.md#6-when-do-you-need-one) |
| Event time vs snapshot time, and the created timestamp | [03 §4](03-data-model.md#4-timestamps-the-most-important-columns) |
| How does TTL work, step by step, with a final training set? | [03 §5](03-data-model.md#5-ttl-time-to-live) |
| Which timestamp is the timestamp key of the training rows? | [05 §3](05-point-in-time-correctness.md#3-the-as-of-join-training) |
| How does the point-in-time join pick a value? Two worked examples | [05 §3](05-point-in-time-correctness.md#3-the-as-of-join-training) |
| How does inference differ from training data? | [05 §1](05-point-in-time-correctness.md#1-two-moments-inference-and-training) |
| Batch, streaming or on-demand: which mode for a feature? | [04 §1](04-transformations.md#1-three-transformation-modes) |
| Where does a streaming feature write: offline, online, or both? | [04 §1](04-transformations.md#where-each-mode-writes) |
| What is an on-demand feature, and why is it never stored? | [04 §4](04-transformations.md#4-on-demand-transformations) |
| Which window type (tumbling, sliding, rolling)? | [04 §2](04-transformations.md#2-aggregations-and-time-windows) |
| How do label-derived features avoid leakage? | [04 §3](04-transformations.md#3-writing-transformations-that-are-leak-free) |
| Does the online store keep data, and for how long? | [06 §2](06-storage-offline-online.md#what-it-stores-and-for-how-long) |
| What is materialization, and is it only for batch? | [06 §3](06-storage-offline-online.md#3-materialization) |
| Feature view vs feature service (Databricks: Feature View vs FeatureSpec)? | [03 §6](03-data-model.md#feature-view-vs-feature-service) |
| What is a feature service, and how is it versioned? | [03 §6](03-data-model.md#6-feature-service--feature-spec) |
| At real-time inference, where does each feature come from? | [07 §1](07-serving.md#where-each-feature-comes-from-in-training-and-in-real-time-inference) |
| How do I avoid training-serving skew? | [07 §3](07-serving.md#3-rules-that-prevent-skew) |
| Where do I store features: by domain or by model? | [08 §6](08-registry-governance-lineage.md#6-where-to-store-features-domain-not-model) |
| How do I open the registry, locally and on Databricks? | [08 §7](08-registry-governance-lineage.md#7-how-to-access-the-registry) |
| What should I monitor and alert on? | [09 §1](09-monitoring.md#1-what-to-monitor) |
| What is the order of work to build one? | [10](10-framework-step-by-step.md#overview) |
| Which tool should I pick? | [11 §3](11-tool-landscape.md#3-how-to-choose) |
| What runs per request, per event and per day in the example? | [12 §2](12-use-case-fraud.md#2-how-the-use-case-runs-process-overview) |
