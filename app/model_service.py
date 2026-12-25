"""Model loading, feature preparation and online drift tracking for the API."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mi_mortality.config import BP_COLS, DECISION_THRESHOLD
from mi_mortality.drift import compute_drift


def _sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in row.items():
        if v is None:
            out[k] = None
        elif isinstance(v, (float, np.floating)):
            out[k] = None if np.isnan(float(v)) else float(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        else:
            try:
                fv = float(v)
                out[k] = None if np.isnan(fv) else fv
            except Exception:
                out[k] = v
    return out


class ModelService:
    def __init__(
        self,
        model_path: str | Path | None = None,
        meta_path: str | Path | None = None,
        reference_stats_path: str | Path | None = None,
        reference_train_path: str | Path | None = None,
        threshold: float | None = None,
        drift_window_size: int | None = None,
        drift_min_window: int | None = None,
    ):
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", str(ROOT / "models/mi_mortality_model.joblib")))
        self.meta_path = Path(meta_path or os.getenv("MODEL_META_PATH", str(ROOT / "models/mi_mortality_metadata.json")))
        self.reference_stats_path = Path(
            reference_stats_path or os.getenv("REFERENCE_STATS_PATH", str(ROOT / "artifacts/reference_stats.json"))
        )
        self.reference_train_path = Path(
            reference_train_path or os.getenv("REFERENCE_TRAIN_PATH", str(ROOT / "artifacts/reference_train.csv"))
        )

        self.model = joblib.load(self.model_path)
        self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else {}
        self.reference_stats = json.loads(self.reference_stats_path.read_text(encoding="utf-8"))
        self.reference_frame = (
            pd.read_csv(self.reference_train_path) if self.reference_train_path.exists() else None
        )

        env_threshold = os.getenv("DECISION_THRESHOLD")
        if threshold is not None:
            self.threshold = float(threshold)
        elif env_threshold is not None:
            self.threshold = float(env_threshold)
        else:
            self.threshold = float(self.metadata.get("decision_threshold_default", DECISION_THRESHOLD))

        self.features: list[str] = list(self.reference_stats["features"])
        self.raw_input_features: list[str] = list(self.reference_stats["raw_input_features"])
        self.allowed_features = set(self.raw_input_features)
        self.fill_values: dict[str, float] = {
            k: float(v) for k, v in self.reference_stats["fill_values"].items()
        }
        self.dtypes: dict[str, str] = self.reference_stats.get("dtypes", {})
        self.model_name: str = self.metadata.get("final_model", "Voting (soft)")
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()[:12]
        self.model_version: str = os.getenv("MODEL_VERSION", f"hw1-voting-soft-{digest}")
        self.model_sha256 = hashlib.sha256(self.model_path.read_bytes()).hexdigest()

        drift_window_size = int(drift_window_size if drift_window_size is not None else os.getenv("DRIFT_WINDOW_SIZE", "200"))
        drift_min_window = int(drift_min_window if drift_min_window is not None else os.getenv("DRIFT_MIN_WINDOW", "100"))
        self.drift_window: deque[dict[str, Any]] = deque(maxlen=drift_window_size)
        self.drift_min_window = drift_min_window
        self.max_tracked_predictions = int(os.getenv("MAX_TRACKED_PREDICTIONS", "5000"))
        self.recent_predictions: OrderedDict[str, int] = OrderedDict()
        self.last_drift: dict[str, Any] = {
            "n_rows": 0,
            "features_checked": 0,
            "drifted_features_count": 0,
            "moderate_features_count": 0,
            "drifted_features_share": 0.0,
            "max_psi": 0.0,
            "max_psi_feature": None,
            "drift_detected": False,
            "insufficient_data": True,
            "features": {},
        }

    def validate_features(self, raw_features: dict[str, Any]) -> dict[str, float]:
        if not isinstance(raw_features, dict):
            raise ValueError("features must be a JSON object")
        unknown = sorted(set(raw_features) - self.allowed_features)
        if unknown:
            raise ValueError(f"Unknown feature(s): {unknown[:10]}. Allowed raw features: {len(self.allowed_features)}")
        cleaned: dict[str, float] = {}
        for key, value in raw_features.items():
            if value is None:
                continue
            if isinstance(value, bool):
                cleaned[key] = float(int(value))
                continue
            try:
                cleaned[key] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{key}' must be numeric, got {value!r}") from exc
        return cleaned

    def prepare_features(self, raw_features: dict[str, Any]) -> pd.DataFrame:
        provided = self.validate_features(raw_features)
        row: dict[str, Any] = dict(self.fill_values)
        row.update(provided)
        for col in BP_COLS:
            if col in row and pd.notna(row[col]) and float(row[col]) <= 0:
                row[col] = np.nan
        sp = row.get("S_AD_ORIT", np.nan)
        dp = row.get("D_AD_ORIT", np.nan)
        row["pulse_pressure"] = (float(sp) - float(dp)) if pd.notna(sp) and pd.notna(dp) else np.nan
        ast = row.get("AST_BLOOD", np.nan)
        alt = row.get("ALT_BLOOD", np.nan)
        row["ast_alt_ratio"] = (float(ast) / float(alt)) if pd.notna(ast) and pd.notna(alt) and float(alt) != 0 else np.nan

        frame = pd.DataFrame([[row.get(col) for col in self.features]], columns=self.features)
        for col in self.features:
            dtype = self.dtypes.get(col, "float64")
            try:
                if dtype == "int64" and frame[col].notna().all():
                    frame[col] = frame[col].astype("int64")
                else:
                    frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
            except Exception:
                frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
        return frame

    def record_prediction(self, request_id: str, prediction: int) -> None:
        key = str(request_id)
        self.recent_predictions[key] = int(prediction)
        self.recent_predictions.move_to_end(key)
        while len(self.recent_predictions) > self.max_tracked_predictions:
            self.recent_predictions.popitem(last=False)

    def get_prediction(self, request_id: str) -> int | None:
        return self.recent_predictions.get(str(request_id))

    def predict(self, raw_features: dict[str, Any]) -> dict[str, Any]:
        frame = self.prepare_features(raw_features)
        proba = float(self.model.predict_proba(frame)[0, 1])
        prediction = int(proba >= self.threshold)
        clean_row = _sanitize_row(frame.iloc[0].to_dict())
        return {
            "prediction": prediction,
            "probability": proba,
            "threshold": self.threshold,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "prepared_features": clean_row,
        }

    def update_drift(self, clean_row: dict[str, Any]) -> dict[str, Any]:
        self.drift_window.append(clean_row)
        if len(self.drift_window) < self.drift_min_window:
            summary = {
                "n_rows": len(self.drift_window),
                "features_checked": 0,
                "drifted_features_count": 0,
                "moderate_features_count": 0,
                "drifted_features_share": 0.0,
                "max_psi": 0.0,
                "max_psi_feature": None,
                "drift_detected": False,
                "insufficient_data": True,
                "min_window": self.drift_min_window,
                "features": {},
            }
            self.last_drift = summary
            return summary
        summary = compute_drift(list(self.drift_window), self.reference_stats, self.reference_frame)
        summary["insufficient_data"] = False
        summary["window_size"] = len(self.drift_window)
        summary["window_max_size"] = self.drift_window.maxlen
        self.last_drift = summary
        return summary
