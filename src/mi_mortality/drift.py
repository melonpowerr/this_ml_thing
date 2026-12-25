"""PSI + KS based online data drift detection (no optional heavy dependencies)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.stats import ks_2samp
except Exception:  # pragma: no cover
    ks_2samp = None

PSI_MAJOR_THRESHOLD = 0.25
PSI_MODERATE_THRESHOLD = 0.10
DRIFT_SHARE_THRESHOLD = 0.20
RARE_CATEGORY = "__other__"


def _smoothed_proportions(counts: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    arr = np.asarray(counts, dtype=float)
    arr = np.clip(arr, 0.0, None)
    if arr.size == 0:
        return arr
    return (arr + alpha) / (arr.sum() + alpha * arr.size)


def population_stability_index(ref_counts, cur_counts, alpha: float = 0.5) -> float:
    """PSI on bin counts with additive (Jeffreys) smoothing to avoid small-sample spikes."""
    ref = _smoothed_proportions(ref_counts, alpha)
    cur = _smoothed_proportions(cur_counts, alpha)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _numeric_psi(values: np.ndarray, ref_stats: dict) -> float:
    edges = np.asarray(ref_stats.get("edges", []), dtype=float)
    ref_counts = np.asarray(ref_stats.get("ref_counts", []), dtype=float)
    if len(ref_counts) == 0 and ref_stats.get("ref_props"):
        ref_counts = np.asarray(ref_stats["ref_props"], dtype=float) * 10000.0
    if len(edges) < 2 or len(ref_counts) == 0 or len(values) == 0:
        return 0.0
    vals = np.clip(values, edges[0], edges[-1])
    counts, _ = np.histogram(vals, bins=edges)
    if counts.sum() == 0:
        return 0.0
    return population_stability_index(ref_counts, counts)


def canonical_category(value: Any) -> str:
    """Normalize category values so int 1, float 1.0 and string \"1.0\" share one key."""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if math.isnan(fv):
            return "nan"
        return str(int(fv)) if fv.is_integer() else str(fv)
    text = str(value).strip()
    try:
        fv = float(text)
    except (TypeError, ValueError):
        return text
    if math.isnan(fv):
        return "nan"
    return str(int(fv)) if fv.is_integer() else str(fv)


def _categorical_psi(values: list[Any], ref_stats: dict) -> float:
    ref_props_map = ref_stats.get("ref_props", {})
    if not ref_props_map or not values:
        return 0.0
    normalized_ref: dict[str, float] = {}
    normalized_ref_counts: dict[str, float] = {}
    raw_counts = ref_stats.get("ref_counts", {}) or {}
    for key, prop in ref_props_map.items():
        norm_key = canonical_category(key)
        normalized_ref[norm_key] = normalized_ref.get(norm_key, 0.0) + float(prop)
        if key in raw_counts:
            normalized_ref_counts[norm_key] = normalized_ref_counts.get(norm_key, 0.0) + float(raw_counts[key])
    categories = list(normalized_ref.keys())
    current_counts: dict[str, int] = {}
    unseen = 0
    for value in values:
        key = canonical_category(value)
        if key in normalized_ref:
            current_counts[key] = current_counts.get(key, 0) + 1
        elif RARE_CATEGORY in normalized_ref:
            current_counts[RARE_CATEGORY] = current_counts.get(RARE_CATEGORY, 0) + 1
        else:
            unseen += 1
    total = len(values)
    if total == 0:
        return 0.0
    ref_counts = [normalized_ref_counts.get(k, normalized_ref[k] * 10000.0) for k in categories]
    cur_counts = [current_counts.get(k, 0) for k in categories]
    if unseen:
        ref_counts.append(0.0)
        cur_counts.append(unseen)
    return population_stability_index(ref_counts, cur_counts)


def compute_drift(
    rows: list[dict[str, Any]],
    reference_stats: dict,
    reference_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute per-feature PSI/KS drift for a batch of already prepared feature rows."""
    n_rows = len(rows)
    if n_rows == 0:
        return {
            "n_rows": 0,
            "features_checked": 0,
            "drifted_features_count": 0,
            "moderate_features_count": 0,
            "drifted_features_share": 0.0,
            "max_psi": 0.0,
            "max_psi_feature": None,
            "drift_detected": False,
            "thresholds": {
                "psi_major": PSI_MAJOR_THRESHOLD,
                "psi_moderate": PSI_MODERATE_THRESHOLD,
                "drifted_share": DRIFT_SHARE_THRESHOLD,
            },
            "features": {},
        }

    frame = pd.DataFrame(rows)
    feature_results: dict[str, dict[str, Any]] = {}
    drifted_count = 0
    moderate_count = 0
    max_psi = -1.0
    max_feature = None

    for feature, ref in reference_stats.get("drift", {}).items():
        if feature not in frame.columns:
            continue
        ftype = ref.get("type")
        if ftype == "numeric":
            vals = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                continue
            psi = _numeric_psi(vals, ref)
            ks_stat = ks_pvalue = None
            if ks_2samp is not None and reference_frame is not None and feature in reference_frame.columns:
                ref_vals = pd.to_numeric(reference_frame[feature], errors="coerce").dropna().to_numpy(dtype=float)
                if len(ref_vals) > 0:
                    res = ks_2samp(ref_vals, vals)
                    ks_stat = float(res.statistic)
                    ks_pvalue = float(res.pvalue)
            result = {"type": "numeric", "psi": psi, "ks_stat": ks_stat, "ks_pvalue": ks_pvalue}
        else:
            vals = [v for v in frame[feature].tolist() if not (isinstance(v, float) and math.isnan(v))]
            psi = _categorical_psi(vals, ref)
            result = {"type": "categorical", "psi": psi}

        if psi >= PSI_MAJOR_THRESHOLD:
            drift_flag = "major"
            drifted_count += 1
        elif psi >= PSI_MODERATE_THRESHOLD:
            drift_flag = "moderate"
            moderate_count += 1
        else:
            drift_flag = "none"
        result["status"] = drift_flag
        result["drifted"] = drift_flag == "major"
        feature_results[feature] = result

        if psi > max_psi:
            max_psi = psi
            max_feature = feature

    features_checked = len(feature_results)
    share = drifted_count / features_checked if features_checked else 0.0
    drift_detected = bool(
        drifted_count > 0
        or (features_checked > 0 and (moderate_count / features_checked) >= DRIFT_SHARE_THRESHOLD)
    )
    return {
        "n_rows": n_rows,
        "features_checked": features_checked,
        "drifted_features_count": drifted_count,
        "moderate_features_count": moderate_count,
        "drifted_features_share": float(share),
        "max_psi": float(max_psi if max_psi >= 0 else 0.0),
        "max_psi_feature": max_feature,
        "drift_detected": drift_detected,
        "thresholds": {
            "psi_major": PSI_MAJOR_THRESHOLD,
            "psi_moderate": PSI_MODERATE_THRESHOLD,
            "drifted_share": DRIFT_SHARE_THRESHOLD,
        },
        "features": feature_results,
    }
