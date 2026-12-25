"""Data loading/cleaning/splitting exactly as in hw1.ipynb."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import BP_COLS, COLUMNS, DROP_COLS, RANDOM_STATE, TEST_SIZE


def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, header=None, names=COLUMNS, na_values="?")


def clean_data(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df_raw.copy()
    for col in BP_COLS:
        df.loc[df[col] <= 0, col] = np.nan

    df = df.drop(columns=DROP_COLS).copy()
    df["pulse_pressure"] = df["S_AD_ORIT"] - df["D_AD_ORIT"]
    df["ast_alt_ratio"] = df["AST_BLOOD"] / df["ALT_BLOOD"]

    y = (df["LET_IS"] > 0).astype(int).rename("death")
    X = df.drop(columns=["LET_IS"])
    return X, y


def load_clean(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    return clean_data(load_raw(path))


def split_data(X: pd.DataFrame, y: pd.Series):
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
