"""Phase 6: build a point-in-time-correct training set with Feast, train, log to MLflow.

Steps
  1. Build the entity spine from labeled transactions (keys + event_timestamp + request data + label)
  2. store.get_historical_features(entity_df, features=fraud_model_v1)  -> PIT join + on-demand UDF
  3. Time-based split (train on earlier, validate on later)
  4. Train HistGradientBoostingClassifier; compare with a baseline using request data only
  5. Log params/metrics/model to MLflow, register `fraud_model`, set alias `champion`
  6. Save the training set as the drift reference (monitoring/drift_report.py)

Usage:
  MLFLOW_TRACKING_URI=http://localhost:5000 python training/train.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
from feast import FeatureStore
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

LOCAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOCAL_DIR))
from common.model_features import FEATURE_SERVICE, LABEL, MODEL_FEATURES, prepare_features  # noqa: E402

MODEL_NAME = "fraud_model"
TRUSTED_TYPE = "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
WARMUP_DAYS = 37  # longest window (30d) + label delay (7d): earlier rows have incomplete features


def build_entity_df(raw_dir: Path, sample: int | None, seed: int = 7) -> pd.DataFrame:
    txns = pd.read_parquet(raw_dir / "transactions.parquet")
    start = txns.event_timestamp.min() + pd.Timedelta(days=WARMUP_DAYS)
    spine = txns[txns.event_timestamp >= start][
        ["transaction_id", "customer_id", "merchant_id", "event_timestamp", "amount", "txn_country", LABEL]
    ]
    if sample and len(spine) > sample:
        # keep every fraud, sample legit rows: rare-class friendly and faster
        fraud = spine[spine[LABEL] == 1]
        legit = spine[spine[LABEL] == 0].sample(sample - len(fraud), random_state=seed)
        spine = pd.concat([fraud, legit])
    return spine.sort_values("event_timestamp").reset_index(drop=True)


def get_training_set(store: FeatureStore, entity_df: pd.DataFrame) -> pd.DataFrame:
    feature_service = store.get_feature_service(FEATURE_SERVICE)
    job = store.get_historical_features(entity_df=entity_df, features=feature_service)
    return job.to_df().sort_values("event_timestamp").reset_index(drop=True)


def time_split(df: pd.DataFrame, valid_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df.event_timestamp.quantile(1 - valid_frac)
    return df[df.event_timestamp < cutoff], df[df.event_timestamp >= cutoff]


def fit_eval(train: pd.DataFrame, valid: pd.DataFrame, cols: list[str]):
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    model.fit(prepare_features(train)[cols], train[LABEL])
    p = model.predict_proba(prepare_features(valid)[cols])[:, 1]
    return model, {"roc_auc": roc_auc_score(valid[LABEL], p), "pr_auc": average_precision_score(valid[LABEL], p)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=LOCAL_DIR / "feature_repo")
    ap.add_argument("--raw", type=Path, default=LOCAL_DIR / "data" / "raw")
    ap.add_argument("--sample", type=int, default=40_000, help="max spine rows (all frauds kept)")
    ap.add_argument("--experiment", default="fraud-detection")
    args = ap.parse_args()

    store = FeatureStore(repo_path=str(args.repo))
    entity_df = build_entity_df(args.raw, args.sample)
    print(f"entity_df: {len(entity_df):,} rows, fraud rate {entity_df[LABEL].mean():.2%}")

    training_df = get_training_set(store, entity_df)
    train, valid = time_split(training_df)
    print(f"train={len(train):,} valid={len(valid):,} (time split at {valid.event_timestamp.min()})")

    _, base = fit_eval(train, valid, ["amount"])  # baseline: request data only
    model, metrics = fit_eval(train, valid, MODEL_FEATURES)
    print(f"baseline (amount only): {base}\nfeature store model:    {metrics}")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{LOCAL_DIR / 'mlflow.db'}"))
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="hgb-fraud_model_v1") as run:
        mlflow.log_params(
            {
                "feature_service": FEATURE_SERVICE,
                "n_features": len(MODEL_FEATURES),
                "train_rows": len(train),
                "valid_rows": len(valid),
                "valid_start": str(valid.event_timestamp.min()),
            }
        )
        mlflow.log_metrics({**metrics, **{f"baseline_{k}": v for k, v in base.items()}})
        mlflow.set_tags({"feature_service": FEATURE_SERVICE, "features": ",".join(MODEL_FEATURES)})
        X_valid = prepare_features(valid)
        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(X_valid, model.predict_proba(X_valid)[:, 1]),
            input_example=X_valid.head(3),
            # MLflow 3 serializes sklearn with skops; we trust the type because we trained this model
            skops_trusted_types=[TRUSTED_TYPE],
        )
        print(f"MLflow run {run.info.run_id}")

    client = mlflow.MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'"))
    client.set_registered_model_alias(MODEL_NAME, "champion", str(version))
    print(f"registered {MODEL_NAME} v{version} as @champion")

    ref_dir = LOCAL_DIR / "data" / "training"
    ref_dir.mkdir(parents=True, exist_ok=True)
    training_df.to_parquet(ref_dir / "training_set.parquet", index=False)
    print(f"training set saved -> {ref_dir / 'training_set.parquet'}")


if __name__ == "__main__":
    main()
