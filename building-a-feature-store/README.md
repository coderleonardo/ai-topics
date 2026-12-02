# Building a Feature Store: Framework, Local Template and Databricks Guide

A step-by-step template for designing and building a feature store, organized in three parts that share one use case (credit-card fraud detection), so every concept can be followed from theory to code:

| Part | What it is | Start here |
|---|---|---|
| 1. Theory and framework | What a feature store is, its five components, the data model, point-in-time correctness, and a phase-by-phase build method with checklists | [`docs/`](docs/) |
| 2. Local implementation | Runnable stack: Feast + DuckDB + Redis + FastAPI + MLflow + Prefect + Evidently, with Docker and tests | [`local/README.md`](local/README.md) |
| 3. Databricks implementation | Unity Catalog feature tables, Feature Views, Lakebase online store, Model/Feature Serving, jobs and monitoring | [`databricks/README.md`](databricks/README.md) |

```mermaid
flowchart LR
    T["Theory<br/>docs/01–09"] --> F["Framework<br/>docs/10 (phases 0–11)"]
    F --> U["Use case<br/>docs/12 (fraud)"]
    U --> L["Local<br/>Feast + Docker"]
    U --> D["Databricks<br/>Unity Catalog + Lakebase"]
    L <-. "concept mapping".-> D
```

## Reading path

1. [00 Glossary](docs/00-glossary.md)
2. [01 What is a feature store?](docs/01-what-is-a-feature-store.md)
3. [02 Architecture and layers](docs/02-architecture-and-layers.md)
4. [03 Data model](docs/03-data-model.md)
5. [04 Transformations](docs/04-transformations.md)
6. [05 Point-in-time correctness](docs/05-point-in-time-correctness.md)
7. [06 Storage: offline and online](docs/06-storage-offline-online.md)
8. [07 Serving](docs/07-serving.md)
9. [08 Registry, governance and lineage](docs/08-registry-governance-lineage.md)
10. [09 Monitoring](docs/09-monitoring.md)
11. [10 The framework, step by step](docs/10-framework-step-by-step.md)
12. [11 Tool landscape](docs/11-tool-landscape.md)
13. [12 Running example: fraud detection](docs/12-use-case-fraud.md) (its [process overview](docs/12-use-case-fraud.md#2-how-the-use-case-runs-process-overview) shows what runs per request, per event and per day)

## The framework in one picture

```mermaid
flowchart LR
    subgraph DESIGN[Design]
        P0[0 Assess need] --> P1[1 Use case & entities] --> P2[2 Sources] --> P3[3 Feature catalog] --> P4[4 Architecture]
    end
    subgraph BUILD[Build]
        P5[5 Transformations] --> P6[6 Offline + PIT training] --> P7[7 Online + materialization] --> P8[8 Serving]
    end
    subgraph RUN[Run]
        P9[9 Governance] --> P10[10 Monitoring] --> P11[11 CI/CD]
    end
    P4 --> P5
    P8 --> P9
```

## Quick start (local)

```bash
cd local
make venv up all serve-docker attack monitor test
```

## Repository layout

```
docs/          theory + framework (Markdown + Mermaid)
local/         Feast implementation (code, Docker, tests)
databricks/    Databricks guide, notebooks (source format), asset bundle
references.md  sources
```

## Using this as a template for your own use case

1. Copy [docs/12](docs/12-use-case-fraud.md) and fill in the use-case card, source inventory and feature catalog for your problem (framework phases 1–3).
2. Replace `local/scripts/generate_data.py` with your sources, and rewrite `pipelines/build_features.py` and `feature_repo/*.py` from your catalog.
3. Keep the tests: the point-in-time test and the window-edge tests carry over to any use case.
4. Port to Databricks with the [concept mapping table](databricks/README.md#concept-mapping).

## Acknowledgments

This template stands on two main sources:

- [*What is a Feature Store?*](https://www.databricks.com/blog/what-is-a-feature-store), by Mike Del Balso and Willem Pienaar (originally published by Tecton, now on the Databricks blog). It is the source of the definition and of the five-component model (Transformation, Storage, Serving, Registry, Monitoring) used throughout [`docs/`](docs/).
- [Databricks Feature Store documentation](https://docs.databricks.com/aws/en/machine-learning/feature-store/). The [Databricks guide](databricks/README.md) and notebooks follow its APIs, terminology and recommended workflows.

The fraud use case, the framework phases, the local implementation and the diagrams are our own work built on these sources. Every other source is listed in [references.md](references.md).
