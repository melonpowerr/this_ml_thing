"""Train the final soft-voting ensemble from hw1 and log the run to MLflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import joblib
import imblearn
import numpy as np
import pandas as pd
import sklearn

from mi_mortality.config import (
    BEST_PARAMS,
    DECISION_THRESHOLD,
    ENSEMBLE_COMPONENTS,
    FINAL_MODEL_NAME,
    RANDOM_STATE,
    TEST_SIZE,
)
from mi_mortality.data import load_raw, clean_data, split_data
from mi_mortality.metrics import calc_metrics, predict_with_threshold
from mi_mortality.model import build_final_model


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_default(obj):
    if isinstance(obj, dict):
        return {str(k): _json_default(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_default(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _base_metadata(data_path: Path, X: pd.DataFrame, stats: dict, metrics: dict, threshold: float) -> dict:
    base_meta_path = ROOT / "artifacts/hw1_metadata.json"
    meta_path = ROOT / "models/mi_mortality_metadata.json"
    if base_meta_path.exists():
        meta = json.loads(base_meta_path.read_text(encoding="utf-8"))
    elif meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {}
    meta.update({
        "project": "Myocardial infarction lethal outcome prediction",
        "task": "binary classification",
        "target": "death = (LET_IS > 0), 1 = lethal outcome",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "final_model": FINAL_MODEL_NAME,
        "decision_threshold_default": threshold,
        "metrics_test_threshold_0.5": metrics if threshold == 0.5 else meta.get("metrics_test_threshold_0.5", {}),
        "dataset": {
            **meta.get("dataset", {}),
            "local_file": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
            "sha256": _sha256(data_path),
            "raw_shape": list(stats["raw_shape"]),
            "rows_after_cleaning": int(stats["rows_after_cleaning"]),
            "columns_after_cleaning": int(stats["columns_after_cleaning"]),
            "positive_rate": float(stats["positive_rate"]),
        },
        "preprocessing": {
            **meta.get("preprocessing", {}),
            "dropped_columns": stats["dropped_columns"],
            "leakage_columns": stats["leakage_columns"],
            "feature_engineering": {
                "pulse_pressure": "S_AD_ORIT - D_AD_ORIT",
                "ast_alt_ratio": "AST_BLOOD / ALT_BLOOD",
            },
            "log1p_features": stats["log_features"],
            "numeric_features": stats["numeric_features"],
            "categorical_features": stats["categorical_features"],
        },
        "ensemble": {
            "type": "VotingClassifier(voting='soft')",
            "components": ENSEMBLE_COMPONENTS,
            **meta.get("ensemble", {}),
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imblearn.__version__,
            **meta.get("versions", {}),
        },
    })
    return _json_default(meta)


def _log_to_mlflow(args, model_path: Path, meta_path: Path, metrics_path: Path, meta: dict, metrics: dict, X_test, y_test, y_proba, train_rows: int) -> str | None:
    tracking_uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        print("MLFLOW_TRACKING_URI is not set; skipping MLflow logging.")
        return None
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    import mlflow.pyfunc
    from mi_mortality.mlflow_wrapper import JoblibVotingModel

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.set_tags({
            "model_type": "soft_voting_ensemble",
            "source": "hw1.ipynb",
            "dataset_sha256": meta["dataset"]["sha256"],
        })
        params = {
            "model_name": FINAL_MODEL_NAME,
            "decision_threshold": args.threshold,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "components": ",".join(ENSEMBLE_COMPONENTS),
            "train_rows": int(train_rows),
            "test_rows": len(X_test),
            "positive_rate_test": float(y_test.mean()),
            "sklearn_version": sklearn.__version__,
            "data_sha256": meta["dataset"]["sha256"],
        }
        for name in ENSEMBLE_COMPONENTS:
            for key, value in BEST_PARAMS[name].items():
                if value is not None:
                    params[f"{name.lower()}_{key}"] = value
        params = {k: v for k, v in params.items() if v is not None}
        mlflow.log_params(params)
        mlflow.log_metrics({f"test_{k.lower().replace('-', '_')}": v for k, v in metrics.items()})
        cv = meta.get("ensemble", {}).get("cv_metrics", {})
        cv_map = {
            "cv_f1": cv.get("CV F1"),
            "cv_f1_std": cv.get("CV F1 std"),
            "cv_roc_auc": cv.get("CV ROC-AUC"),
            "cv_pr_auc": cv.get("CV PR-AUC"),
            "cv_accuracy": cv.get("CV accuracy"),
            "cv_precision": cv.get("CV precision"),
            "cv_recall": cv.get("CV recall"),
        }
        cv_map = {k: float(v) for k, v in cv_map.items() if v is not None}
        if cv_map:
            mlflow.log_metrics(cv_map)
        mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
        mlflow.log_artifact(str(model_path), artifact_path="joblib_model")
        mlflow.log_artifact(str(meta_path), artifact_path="metadata")
        try:
            mlflow.pyfunc.log_model(
                python_model=JoblibVotingModel(threshold=args.threshold),
                name="model",
                artifacts={"model": str(model_path)},
                input_example=X_test.head(2),
                code_paths=[str(ROOT / "src/mi_mortality")],
                registered_model_name=args.registered_model_name or None,
            )
        except Exception as exc:
            mlflow.set_tag("pyfunc_log_model_error", str(exc)[:500])
            print(f"mlflow.pyfunc.log_model skipped: {exc}")
        print(f"MLflow run logged: {run.info.run_id} -> {tracking_uri}")
        return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/mi/MI.data"))
    parser.add_argument("--model-out", default=str(ROOT / "models/mi_mortality_model.joblib"))
    parser.add_argument("--meta-out", default=str(ROOT / "models/mi_mortality_metadata.json"))
    parser.add_argument("--metrics-out", default=str(ROOT / "reports/final_metrics.json"))
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--experiment", default="mi_mortality")
    parser.add_argument("--run-name", default="voting_soft_hw1_params")
    parser.add_argument("--registered-model-name", default="mi_mortality_voting")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    if args.no_mlflow:
        args.tracking_uri = None

    data_path = Path(args.data)
    df_raw = load_raw(data_path)
    X, y = clean_data(df_raw)
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_final_model(X.columns)
    model.fit(X_train, y_train)
    pred, proba = predict_with_threshold(model, X_test, args.threshold)
    metrics = calc_metrics(y_test, pred, proba)
    print(f"Model: {FINAL_MODEL_NAME}; threshold={args.threshold}")
    print("Test metrics:", {k: round(v, 4) for k, v in metrics.items()})

    model_path = Path(args.model_out)
    meta_path = Path(args.meta_out)
    metrics_path = Path(args.metrics_out)
    for p in (model_path.parent, meta_path.parent, metrics_path.parent):
        p.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)

    stats = {
        "raw_shape": df_raw.shape,
        "rows_after_cleaning": len(X),
        "columns_after_cleaning": X.shape[1],
        "positive_rate": float(y.mean()),
        "dropped_columns": [c for c in ["ID", "KFK_BLOOD", "IBS_NASL", "S_AD_KBRIG", "D_AD_KBRIG"]],
        "leakage_columns": [c for c in X.columns if False],
        "log_features": ["ALT_BLOOD", "AST_BLOOD", "L_BLOOD", "ROE", "ast_alt_ratio"],
        "numeric_features": [
            "AGE", "S_AD_ORIT", "D_AD_ORIT", "K_BLOOD", "Na_BLOOD",
            "pulse_pressure", "ALT_BLOOD", "AST_BLOOD", "L_BLOOD", "ROE", "ast_alt_ratio",
        ],
        "categorical_features": [
            c for c in X.columns if c not in [
                "AGE", "S_AD_ORIT", "D_AD_ORIT", "K_BLOOD", "Na_BLOOD",
                "pulse_pressure", "ALT_BLOOD", "AST_BLOOD", "L_BLOOD", "ROE", "ast_alt_ratio",
            ]
        ],
    }
    # Fill exact dropped/leakage columns from config
    from mi_mortality.config import DROP_COLS, LEAKAGE_COLS
    stats["dropped_columns"] = list(DROP_COLS)
    stats["leakage_columns"] = list(LEAKAGE_COLS)

    meta = _base_metadata(data_path, X, stats, metrics, args.threshold)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_payload = {
        "model": FINAL_MODEL_NAME,
        "decision_threshold": args.threshold,
        "test_rows": int(len(y_test)),
        "test_positive": int(y_test.sum()),
        "metrics": metrics,
        **metrics,
    }
    metrics_path.write_text(json.dumps(_json_default(metrics_payload), ensure_ascii=False, indent=2), encoding="utf-8")

    run_id = None
    if not args.no_mlflow:
        run_id = _log_to_mlflow(args, model_path, meta_path, metrics_path, meta, metrics, X_test, y_test, proba, len(X_train))
    if run_id:
        metrics_payload["mlflow_run_id"] = run_id
        metrics_payload["mlflow_experiment"] = args.experiment
        metrics_path.write_text(json.dumps(_json_default(metrics_payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {meta_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
