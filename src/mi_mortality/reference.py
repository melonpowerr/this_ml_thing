"""Build reference statistics for serving defaults and online drift detection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DERIVED_FEATURES, REAL_FEATURES
from .data import load_clean, split_data
from .drift import RARE_CATEGORY, canonical_category


def _numeric_summary(values: np.ndarray) -> dict:
    vals = values[~np.isnan(values)]
    if len(vals) == 0:
        return {"edges": [], "ref_counts": [], "ref_props": [], "mean": None, "std": None}
    edges = np.quantile(vals, np.linspace(0.0, 1.0, 6))
    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    counts, _ = np.histogram(np.clip(vals, edges[0], edges[-1]), bins=edges)
    total = int(counts.sum())
    props = (counts / total).tolist() if total else []
    return {
        "edges": [float(x) for x in edges],
        "ref_counts": [int(x) for x in counts],
        "ref_props": [float(x) for x in props],
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def build_reference_stats(data_path: str | Path, reference_train_out: str | Path | None = None) -> dict:
    X, y = load_clean(data_path)
    X_train, X_test, y_train, y_test = split_data(X, y)

    fill_values: dict[str, float] = {}
    for col in X.columns:
        if col in DERIVED_FEATURES:
            continue
        if col in REAL_FEATURES:
            value = X_train[col].median()
        else:
            modes = X_train[col].mode(dropna=True)
            value = modes.iloc[0] if len(modes) else np.nan
        fill_values[col] = float(value) if pd.notna(value) else 0.0

    # Build the same prepared feature view that the API produces at inference time:
    # missing raw inputs are imputed with training medians/modes, then derived features are computed.
    X_reference = X_train.copy()
    for col in X_reference.columns:
        if col in DERIVED_FEATURES:
            continue
        X_reference[col] = X_reference[col].fillna(fill_values[col])
    if {"S_AD_ORIT", "D_AD_ORIT"}.issubset(X_reference.columns):
        X_reference["pulse_pressure"] = (
            pd.to_numeric(X_reference["S_AD_ORIT"], errors="coerce")
            - pd.to_numeric(X_reference["D_AD_ORIT"], errors="coerce")
        )
    if {"AST_BLOOD", "ALT_BLOOD"}.issubset(X_reference.columns):
        alt = pd.to_numeric(X_reference["ALT_BLOOD"], errors="coerce").replace(0, np.nan)
        X_reference["ast_alt_ratio"] = pd.to_numeric(X_reference["AST_BLOOD"], errors="coerce") / alt

    drift: dict[str, dict] = {}
    for col in X_reference.columns:
        if col in REAL_FEATURES:
            drift[col] = {
                "type": "numeric",
                **_numeric_summary(X_reference[col].to_numpy(dtype=float)),
            }
        else:
            vc = X_reference[col].dropna().map(canonical_category).value_counts(dropna=True)
            total = int(vc.sum())
            ref_counts: dict[str, int] = {}
            if total:
                major = {str(k): int(v) for k, v in vc.items() if v / total >= 0.02}
                other = total - sum(major.values())
                if other > 0:
                    major[RARE_CATEGORY] = major.get(RARE_CATEGORY, 0) + other
                ref_counts = major
            drift[col] = {
                "type": "categorical",
                "ref_counts": ref_counts,
                "ref_props": {k: float(v / total) for k, v in ref_counts.items()} if total else {},
            }

    stats = {
        "random_state": 42,
        "test_size": 0.2,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_test": float(y_test.mean()),
        "features": list(X.columns),
        "dtypes": {c: str(X[c].dtype) for c in X.columns},
        "numeric_features": list(REAL_FEATURES),
        "categorical_features": [c for c in X.columns if c not in REAL_FEATURES],
        "derived_features": list(DERIVED_FEATURES),
        "raw_input_features": [c for c in X.columns if c not in DERIVED_FEATURES],
        "fill_values": fill_values,
        "drift": drift,
    }
    if reference_train_out is not None:
        Path(reference_train_out).parent.mkdir(parents=True, exist_ok=True)
        X_reference.to_csv(reference_train_out, index=False)
    return stats


def write_reference_stats(data_path: str | Path, stats_out: str | Path, reference_train_out: str | Path | None = None) -> dict:
    stats = build_reference_stats(data_path, reference_train_out)
    out = Path(stats_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats
