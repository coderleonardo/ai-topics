"""Phase 10: monitoring: freshness checks + feature drift report (Evidently).

  * Freshness: age of the newest row per feature view vs. its TTL (docs/09 §1)
  * Drift:     reference = training set (data/training/training_set.parquet)
               current   = served vectors logged by the API (data/logs/served_features.jsonl)
                           or, if fewer than --min-served rows, the most recent days of the training set

Outputs: reports/drift_report.html and a non-zero exit code when a feature view is stale
(so an orchestrator can alert).

Usage:
  python monitoring/drift_report.py
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LOCAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOCAL_DIR))
from common.model_features import MODEL_FEATURES, prepare_features  # noqa: E402


def freshness(repo: Path) -> pd.DataFrame:
    from feast import FeatureStore

    store = FeatureStore(repo_path=str(repo))
    now = datetime.now(timezone.utc)
    rows = []
    for fv in store.list_feature_views():
        path = fv.batch_source.path if hasattr(fv.batch_source, "path") else None
        if not path or not Path(path).exists():
            continue
        latest = pd.read_parquet(path, columns=["event_timestamp"])["event_timestamp"].max()
        age = (now - latest.to_pydatetime()).total_seconds()
        ttl = fv.ttl.total_seconds() if fv.ttl else float("inf")
        # streaming views are kept fresh by pushes, so judge only batch views against TTL
        is_stream = fv.tags.get("mode") == "streaming"
        rows.append(
            {
                "feature_view": fv.name,
                "latest_event_ts": latest,
                "age_hours": round(age / 3600, 2),
                "ttl_hours": round(ttl / 3600, 2),
                "status": "n/a (streaming)" if is_stream else ("OK" if age <= ttl else "STALE"),
            }
        )
    return pd.DataFrame(rows)


def load_current(training: pd.DataFrame, served_log: Path, min_served: int, recent_days: int) -> tuple[pd.DataFrame, str]:
    if served_log.exists():
        served = pd.read_json(served_log, lines=True)
        if len(served) >= min_served:
            return served, f"served log ({len(served)} rows)"
    cutoff = training.event_timestamp.max() - pd.Timedelta(days=recent_days)
    recent = training[training.event_timestamp >= cutoff]
    return recent, f"last {recent_days} days of training set ({len(recent)} rows)"


def drift(reference: pd.DataFrame, current: pd.DataFrame, out_html: Path) -> pd.DataFrame:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    ref, cur = prepare_features(reference), prepare_features(current)
    snapshot = Report([DataDriftPreset()]).run(reference_data=ref, current_data=cur)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_html))

    results = []
    for m in snapshot.dict()["metrics"]:
        name = m["metric_name"]
        if name.startswith("ValueDrift(column="):
            col = name.split("column=")[1].split(",")[0].rstrip(")")
            results.append({"feature": col, "drift_score": m["value"]})
    return pd.DataFrame(results)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=LOCAL_DIR / "feature_repo")
    ap.add_argument("--training", type=Path, default=LOCAL_DIR / "data" / "training" / "training_set.parquet")
    ap.add_argument("--served-log", type=Path, default=LOCAL_DIR / "data" / "logs" / "served_features.jsonl")
    ap.add_argument("--min-served", type=int, default=200)
    ap.add_argument("--recent-days", type=int, default=7)
    ap.add_argument("--out", type=Path, default=LOCAL_DIR / "reports" / "drift_report.html")
    args = ap.parse_args()

    fresh = freshness(args.repo)
    print("== Freshness ==\n" + fresh.to_string(index=False))

    training = pd.read_parquet(args.training)
    current, label = load_current(training, args.served_log, args.min_served, args.recent_days)
    # when "current" is a slice of the training set, the reference is everything before it
    reference = training
    if "event_timestamp" in current:
        reference = training[training.event_timestamp < current.event_timestamp.min()]
    print(f"\n== Drift == reference: training set ({len(reference)} rows) | current: {label}")
    scores = drift(reference, current, args.out)
    if not scores.empty:
        print(scores.sort_values("drift_score").to_string(index=False))
    print(f"\nHTML report -> {args.out}")

    if (fresh["status"] == "STALE").any():
        print("ALERT: stale feature views detected", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
