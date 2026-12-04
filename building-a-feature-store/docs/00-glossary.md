# 00. Glossary

Terms used across the framework. They come from Feast, Tecton and Databricks, and the column on the right maps each one to the name each tool uses.

| Term | Definition | Feast | Databricks |
|---|---|---|---|
| Feature | A measurable signal used as model input, as a *concept* (e.g. "number of transactions in the last 24h"), not a single value. | `Field` in a `FeatureView` | Column of a feature table / a `Feature` (Feature Views) |
| Feature value | A concrete value of a feature for an entity at a point in time (`customer 42 had 7 txns in the 24h before 2026-11-30 10:00`). | Row in offline/online store | Row in Delta / Lakebase table |
| Entity | The business object a feature describes; identified by a join key (`customer_id`, `merchant_id`). | `Entity` | Primary key / `entity=[...]` |
| Join key / primary key | Column(s) used to look up features for an entity. | `join_keys` | `primary_keys` / `PRIMARY KEY` constraint |
| Event timestamp | The time a row is valid from. For a raw event it is when the event happened; for a feature row computed as a snapshot it is the snapshot time, not the time of any event inside it. Drives point-in-time joins. | `timestamp_field` | `timeseries_columns` / `TIMESERIES` key / `timeseries_column` |
| Snapshot | A feature row computed on a schedule that summarizes the data before its snapshot time (e.g. the daily value at 00:00 for the window `[D-30d, D)`). | Row in a batch `FeatureView` source | Row in a feature table with a timeseries column |
| Prediction time (timestamp key) | The moment a prediction is made: when an event arrives (real-time) or the scoring date (batch). Training rows are keyed on it. | `event_timestamp` column of the entity dataframe | `timestamp_lookup_key` |
| Entity dataframe (spine) | The training rows before features are added: entity keys, prediction time and label. | `entity_df` | `df` passed to `create_training_set` |
| Created timestamp | When the row was written to storage. Used to deduplicate late or corrected rows. | `created_timestamp_column` | Delta commit version |
| Feature view / feature table | A group of features that share entity, source and computation schedule. The unit of definition, materialization and reuse. The name depends on the tool; what matters is who computes the values ([03 §3](03-data-model.md#3-feature-view--feature-table)). | `FeatureView`: points to a table your pipeline computed | Feature table: a Delta table with PK that your job fills. Feature View: a declared aggregation that Databricks computes. Feast's `FeatureView` matches the feature table, not the Feature View |
| Feature service / feature spec | A named, versioned set of features consumed by one model. It selects features from feature views; it does not compute or store them ([03 §6](03-data-model.md#feature-view-vs-feature-service)). | `FeatureService` | `FeatureSpec` / training set lineage |
| Data source | Where raw or pre-computed data comes from (file, warehouse table, stream). | `FileSource`, `PushSource`, … | `DeltaTableSource`, `StreamSource`, … |
| Transformation | Logic that turns raw data into feature values: batch, streaming or on-demand. | Upstream pipeline / `OnDemandFeatureView` | `AggregationFunction`, `CustomUDF`, UC Python UDF |
| Batch feature | Computed on a schedule from data at rest (hourly, daily). | `FeatureView` over a `FileSource` | Feature table refreshed by a job / `CronSchedule` |
| Streaming feature | Computed continuously from events (seconds to minutes fresh). | `PushSource` + `FeatureView` | `StreamSource` + `StreamingMode` |
| On-demand (real-time) feature | Computed at request time because an input exists only in the request, usually combined with stored features. Never stored; the same function recomputes it for training. | `@on_demand_feature_view` | `FeatureFunction` / `CustomUDF` + `RequestSource` |
| Offline store | Historical, append-mostly store of all feature values, used for training and batch scoring. | `offline_store` (file, BigQuery, Snowflake…) | Delta tables in Unity Catalog |
| Online store | Low-latency key-value store holding the latest value per entity, used for real-time inference. | `online_store` (Redis, SQLite, DynamoDB…) | Databricks Online Feature Store (Lakebase) |
| Materialization | Copying the latest feature values from offline to online store. | `feast materialize(-incremental)` | `publish_table` / `materialize_features` |
| Point-in-time (PIT) join / as-of join | Joining each training example to the feature values that were known at or before its timestamp. Prevents leakage. | `get_historical_features` | `create_training_set` with `timestamp_lookup_key` / `timeseries_column` |
| Data leakage | Using information during training that would not have been available at prediction time. | n/a | n/a |
| Training-serving skew | Difference between the feature values a model saw in training and those it receives in production. | n/a | n/a |
| TTL (time-to-live) | Maximum age of a feature value before it is treated as missing. Set per feature view, not per feature. In Feast a TTL of 0 means no expiry. | `ttl` on `FeatureView` | `lookback_window` (offline) |
| Backfill | Computing feature values for historical periods (new feature, bug fix). | Re-run pipeline + re-materialize | Re-run job / `backfill` APIs |
| Registry | Catalog of feature definitions and metadata (owners, tags, lineage). | `registry.db` / SQL registry | Unity Catalog |
| Lineage | Graph of how sources → features → models → endpoints relate. | Feast UI | UC lineage graph |
| PII (personally identifiable information) | Data that identifies a person, directly (name, email, document number, card number) or when combined with other data (birth date plus postal code, precise location). Features built from it need a tag, restricted access, and usually a hashed or bucketed version instead of the raw value (e.g. age band instead of birth date). | `tags` on entities and feature views (e.g. `pii: "true"`) | Unity Catalog tags, column masks and row filters |
| Freshness | Time between a real-world event and its availability as a feature. | n/a | n/a |
| Drift | Change in the statistical distribution of features or predictions over time. | Evidently (external) | Lakehouse Monitoring / data profiling |
