"""Retraining script with quality gate, optional feedback data and MLflow logging."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import joblib
import pandas as pd

from mi_mortality.config import DECISION_THRESHOLD, FINAL_MODEL_NAME
from mi_mortality.data import clean_data, load_raw, split_data
from mi_mortality.metrics import calc_metrics, predict_with_threshold
from mi_mortality.model import build_final_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/mi/MI.data"))
    parser.add_argument("--feedback-csv", default=None, help="Optional labeled prepared CSV with feature columns + 'death'")
    parser.add_argument("--baseline-metrics", default=str(ROOT / "reports/final_metrics.json"))
    parser.add_argument("--baseline-model", default=str(ROOT / "models/mi_mortality_model.joblib"))
    parser.add_argument("--model-out", default=str(ROOT / "models/mi_mortality_candidate.joblib"))
    parser.add_argument("--meta-path", default=str(ROOT / "models/mi_mortality_metadata.json"))
    parser.add_argument("--metrics-out", default=str(ROOT / "reports/retrain_metrics.json"))
    parser.add_argument("--reason", default="manual retraining run")
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD)
    parser.add_argument("--max-f1-drop", type=float, default=0.02)
    parser.add_argument("--max-roc-auc-drop", type=float, default=0.01)
    parser.add_argument("--promote", action="store_true", help="Copy accepted model over production model path")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--experiment", default="mi_mortality_retraining")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data)
    X, y = clean_data(load_raw(data_path))
    X_train, X_test, y_train, y_test = split_data(X, y)

    extra_rows = 0
    if args.feedback_csv and Path(args.feedback_csv).exists():
        fb = pd.read_csv(args.feedback_csv)
        if len(fb) > 0:
            if "death" not in fb.columns:
                raise ValueError("feedback CSV must contain 'death' column")
            missing = [c for c in X.columns if c not in fb.columns]
            if missing:
                raise ValueError(f"feedback CSV is missing feature columns: {missing[:5]}...")
            fb_X = fb[X.columns].copy()
            for col in X.columns:
                fb_X[col] = pd.to_numeric(fb_X[col], errors="coerce").astype(X[col].dtype)
            fb_y = fb["death"].astype(int)
            X_train = pd.concat([X_train, fb_X], ignore_index=True)
            y_train = pd.concat([y_train, fb_y], ignore_index=True)
            extra_rows = len(fb_X)
    print(f"Retrain reason: {args.reason}")
    print(f"Train rows: {len(X_train)} (extra feedback rows: {extra_rows}); test rows: {len(X_test)}")

    model = build_final_model(X.columns)
    model.fit(X_train, y_train)
    pred, proba = predict_with_threshold(model, X_test, args.threshold)
    metrics = calc_metrics(y_test, pred, proba)

    baseline = {}
    baseline_path = Path(args.baseline_metrics)
    if baseline_path.exists():
        payload = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline = payload.get("metrics", payload)
    if not baseline:
        baseline_model = joblib.load(args.baseline_model)
        b_pred, b_proba = predict_with_threshold(baseline_model, X_test, args.threshold)
        baseline = calc_metrics(y_test, b_pred, b_proba)

    f1_ok = metrics["F1"] >= float(baseline["F1"]) - args.max_f1_drop
    roc_ok = metrics["ROC-AUC"] >= float(baseline["ROC-AUC"]) - args.max_roc_auc_drop
    accepted = bool(f1_ok and roc_ok)

    candidate_path = Path(args.model_out)
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, candidate_path, compress=3)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reason": args.reason,
        "data": str(data_path),
        "feedback_csv": args.feedback_csv,
        "extra_feedback_rows": extra_rows,
        "model": FINAL_MODEL_NAME,
        "decision_threshold": args.threshold,
        "new_metrics": metrics,
        "baseline_metrics": {k: float(baseline[k]) for k in ("F1", "ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall") if k in baseline},
        "gate": {
            "max_f1_drop": args.max_f1_drop,
            "max_roc_auc_drop": args.max_roc_auc_drop,
            "f1_ok": bool(f1_ok),
            "roc_auc_ok": bool(roc_ok),
            "accepted": accepted,
        },
        "accepted": accepted,
        "promoted": False,
        "candidate_model": str(candidate_path),
    }

    tracking_uri = None if args.no_mlflow else (args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI"))
    if tracking_uri:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name=f"retrain_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"):
            mlflow.set_tags({"reason": args.reason, "accepted": str(accepted), "source": "retrain.py"})
            mlflow.log_params({
                "decision_threshold": args.threshold,
                "train_rows": len(X_train),
                "extra_feedback_rows": extra_rows,
                "max_f1_drop": args.max_f1_drop,
                "max_roc_auc_drop": args.max_roc_auc_drop,
            })
            mlflow.log_metrics({f"new_{k.lower().replace('-', '_')}": v for k, v in metrics.items()})
            mlflow.log_metrics({f"baseline_{k.lower().replace('-', '_')}": float(v) for k, v in baseline.items() if k in ("F1", "ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall")})
            mlflow.log_artifact(str(candidate_path), artifact_path="candidate_model")
            report["mlflow_run_id"] = mlflow.active_run().info.run_id
            print(f"MLflow retrain run logged: {report['mlflow_run_id']}")

    if accepted and args.promote:
        prod_model = ROOT / "models/mi_mortality_model.joblib"
        shutil.copy2(candidate_path, prod_model)
        report["promoted"] = True
        report["production_model_path"] = str(prod_model)
        meta_path = Path(args.meta_path)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["decision_threshold_default"] = float(args.threshold)
            if args.threshold == 0.5:
                meta["metrics_test_threshold_0.5"] = metrics
            meta["production_model_sha256"] = hashlib.sha256(prod_model.read_bytes()).hexdigest()
            meta["retrained"] = {
                "timestamp_utc": report["timestamp_utc"],
                "reason": args.reason,
                "extra_feedback_rows": int(extra_rows),
                "gate": report["gate"],
                "metrics_test_threshold_0.5": metrics,
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            report["production_metadata_path"] = str(meta_path)
        print(f"Promoted candidate to {prod_model}. Rebuild API image and run kubectl rollout restart deployment/mi-mortality-api.")
    elif accepted:
        print("Candidate ACCEPTED by quality gate (not promoted; pass --promote to promote).")
    else:
        print("Candidate REJECTED by quality gate; production model left unchanged.")

    out = Path(args.metrics_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"New metrics: {', '.join(f'{k}={v:.4f}' for k, v in metrics.items())}")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
