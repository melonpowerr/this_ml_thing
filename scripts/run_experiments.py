"""Run candidate-model experiments from hw1 with fixed best params and log them to MLflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import mlflow
import mlflow.pyfunc

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mi_mortality.mlflow_wrapper import JoblibVotingModel

from mi_mortality.config import BEST_PARAMS, DECISION_THRESHOLD, ENSEMBLE_COMPONENTS, FINAL_MODEL_NAME
from mi_mortality.data import clean_data, load_raw, split_data
from mi_mortality.metrics import calc_metrics, predict_with_threshold
from mi_mortality.model import build_candidate_models, make_model_pipeline
from sklearn.ensemble import VotingClassifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/mi/MI.data"))
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    parser.add_argument("--experiment", default="mi_mortality_experiments")
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD)
    args = parser.parse_args()

    data_path = Path(args.data)
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    X, y = clean_data(load_raw(data_path))
    X_train, X_test, y_train, y_test = split_data(X, y)
    meta_path = ROOT / "models/mi_mortality_metadata.json"
    saved_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)
    print(f"MLflow tracking URI: {args.tracking_uri}; experiment: {args.experiment}")

    candidates = build_candidate_models(X.columns)
    rows = []
    for name, model in candidates.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        pred, proba = predict_with_threshold(model, X_test, args.threshold)
        metrics = calc_metrics(y_test, pred, proba)
        duration = time.time() - t0
        rows.append({"model": name, **metrics})
        with mlflow.start_run(run_name=f"{name}_hw1_best_params"):
            params = {
                "model": name,
                "decision_threshold": args.threshold,
                "data_sha256": data_sha,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }
            for key, value in BEST_PARAMS[name].items():
                if value is not None:
                    params[f"param_{key}"] = value
            mlflow.log_params(params)
            mlflow.log_metrics({k.lower().replace("-", "_"): v for k, v in metrics.items()})
            mlflow.log_metric("fit_seconds", duration)
            cv = saved_meta.get("candidate_models", {}).get(name, {}).get("cv_metrics", {})
            if cv:
                mlflow.log_metrics({
                    "cv_f1": float(cv["CV F1"]),
                    "cv_f1_std": float(cv["CV F1 std"]),
                    "cv_roc_auc": float(cv["CV ROC-AUC"]),
                    "cv_pr_auc": float(cv["CV PR-AUC"]),
                })
            try:
                mlflow.log_artifact(str(meta_path), artifact_path="metadata")
            except Exception:
                pass
            try:
                import joblib, tempfile
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / f"{name}.joblib"
                    joblib.dump(model, p, compress=3)
                    mlflow.pyfunc.log_model(
                        python_model=JoblibVotingModel(threshold=args.threshold),
                        name="model",
                        artifacts={"model": str(p)},
                        input_example=X_test.head(2),
                        code_paths=[str(ROOT / "src/mi_mortality")],
                    )
            except Exception as exc:
                mlflow.set_tag("pyfunc_log_model_error", str(exc)[:500])
                print(f"  {name}: pyfunc.log_model skipped: {exc}")
            print(f"{name}: {', '.join(f'{k}={v:.4f}' for k, v in metrics.items())} ({duration:.1f}s)")

    # Final soft-voting ensemble as one more experiment run
    final_model = VotingClassifier(
        estimators=[(n.lower(), make_model_pipeline(n, X.columns)) for n in ENSEMBLE_COMPONENTS],
        voting="soft",
    )
    t0 = time.time()
    final_model.fit(X_train, y_train)
    pred, proba = predict_with_threshold(final_model, X_test, args.threshold)
    metrics = calc_metrics(y_test, pred, proba)
    duration = time.time() - t0
    rows.append({"model": FINAL_MODEL_NAME, **metrics})
    with mlflow.start_run(run_name="Voting_soft_hw1_best_params"):
        mlflow.set_tags({"model_type": "soft_voting_ensemble", "source": "hw1.ipynb"})
        params = {
            "model": FINAL_MODEL_NAME,
            "components": ",".join(ENSEMBLE_COMPONENTS),
            "decision_threshold": args.threshold,
            "data_sha256": data_sha,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }
        for name in ENSEMBLE_COMPONENTS:
            for key, value in BEST_PARAMS[name].items():
                if value is not None:
                    params[f"{name.lower()}_{key}"] = value
        mlflow.log_params(params)
        mlflow.log_metrics({k.lower().replace("-", "_"): v for k, v in metrics.items()})
        mlflow.log_metric("fit_seconds", duration)
        cv = saved_meta.get("ensemble", {}).get("cv_metrics", {})
        if cv:
            mlflow.log_metrics({
                "cv_f1": float(cv["CV F1"]),
                "cv_f1_std": float(cv["CV F1 std"]),
                "cv_roc_auc": float(cv["CV ROC-AUC"]),
                "cv_pr_auc": float(cv["CV PR-AUC"]),
            })
        try:
            import joblib, tempfile
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "voting.joblib"
                joblib.dump(final_model, p, compress=3)
                mlflow.pyfunc.log_model(
                    python_model=JoblibVotingModel(threshold=args.threshold),
                    name="model",
                    artifacts={"model": str(p)},
                    input_example=X_test.head(2),
                    code_paths=[str(ROOT / "src/mi_mortality")],
                )
        except Exception as exc:
            mlflow.set_tag("pyfunc_log_model_error", str(exc)[:500])
            print(f"  Voting: pyfunc.log_model skipped: {exc}")
        print(f"{FINAL_MODEL_NAME}: {', '.join(f'{k}={v:.4f}' for k, v in metrics.items())} ({duration:.1f}s)")

    out = ROOT / "reports/experiments_mlflow_runs.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved comparison: {out}")


if __name__ == "__main__":
    main()
