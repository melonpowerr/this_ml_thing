"""Fix/evaluate final metrics of the saved model from hw1 on the held-out test split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import joblib
import pandas as pd

from mi_mortality.config import DECISION_THRESHOLD
from mi_mortality.data import load_clean, split_data
from mi_mortality.metrics import calc_metrics, predict_with_threshold


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/mi/MI.data"))
    parser.add_argument("--model", default=str(ROOT / "models/mi_mortality_model.joblib"))
    parser.add_argument("--meta", default=str(ROOT / "models/mi_mortality_metadata.json"))
    parser.add_argument("--out", default=str(ROOT / "reports/final_metrics.json"))
    parser.add_argument("--csv-out", default=str(ROOT / "reports/final_metrics.csv"))
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    threshold = args.threshold if args.threshold is not None else float(meta.get("decision_threshold_default", DECISION_THRESHOLD))

    model = joblib.load(args.model)
    X, y = load_clean(args.data)
    X_train, X_test, y_train, y_test = split_data(X, y)
    pred, proba = predict_with_threshold(model, X_test, threshold)
    metrics = calc_metrics(y_test, pred, proba)

    baseline = meta.get("metrics_test_threshold_0.5", {})
    matches = None
    if baseline:
        matches = all(abs(metrics[k] - float(baseline[k])) <= 1e-9 for k in metrics if k in baseline)

    result = {
        "model": meta.get("final_model", "Voting (soft)"),
        "model_path": str(Path(args.model).relative_to(ROOT)) if Path(args.model).is_relative_to(ROOT) else args.model,
        "decision_threshold": threshold,
        "test_rows": int(len(y_test)),
        "test_positive": int(y_test.sum()),
        "metrics": metrics,
        **metrics,
        "metadata_metrics_threshold_0.5": baseline,
        "matches_metadata_threshold_0.5": matches,
        "metadata_metrics_threshold_oof": meta.get("metrics_test_threshold_oof"),
        "metadata_decision_threshold_oof": meta.get("decision_threshold_oof"),
    }
    out = Path(args.out)
    csv_out = Path(args.csv_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    row = {"model": result["model"], "threshold": threshold, **metrics}
    pd.DataFrame([row]).to_csv(csv_out, index=False)

    print(f"Evaluated {args.model} on held-out test ({len(y_test)} rows, {int(y_test.sum())} positive)")
    print(f"Threshold: {threshold}")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    if matches is not None:
        print(f"Matches hw1 metadata at threshold 0.5: {matches}")
    print(f"Saved: {out}, {csv_out}")


if __name__ == "__main__":
    main()
