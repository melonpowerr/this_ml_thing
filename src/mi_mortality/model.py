"""Preprocessing, component models and final soft-voting ensemble from hw1."""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import (
    BEST_PARAMS,
    ENSEMBLE_COMPONENTS,
    LOG_FEATURES,
    RANDOM_STATE,
    REAL_FEATURES,
)


def build_preprocessor_for_columns(columns) -> ColumnTransformer:
    log_pipeline = SkPipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    num_pipeline = SkPipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    cat_pipeline = SkPipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_features = [col for col in REAL_FEATURES if col not in LOG_FEATURES]
    cat_features = [col for col in columns if col not in REAL_FEATURES]
    return ColumnTransformer([
        ("num_log", log_pipeline, LOG_FEATURES),
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features),
    ])


def base_model(name: str):
    params = BEST_PARAMS[name]
    if name == "LogReg":
        return LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if name == "HistGB":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    if name == "XGBoost":
        return XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist",
            **params,
        )
    if name == "LightGBM":
        return LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params)
    raise KeyError(name)


def make_model_pipeline(name: str, columns, use_smote: bool = True) -> ImbPipeline:
    steps = [("preprocess", build_preprocessor_for_columns(columns))]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)))
    steps.append(("model", base_model(name)))
    return ImbPipeline(steps)


def build_candidate_models(columns) -> dict[str, ImbPipeline]:
    names = ["LogReg", "RandomForest", "HistGB", "XGBoost", "LightGBM"]
    return {name: make_model_pipeline(name, columns) for name in names}


def build_final_model(columns) -> VotingClassifier:
    estimators = [
        (name.lower(), make_model_pipeline(name, columns))
        for name in ENSEMBLE_COMPONENTS
    ]
    return VotingClassifier(estimators=estimators, voting="soft")
