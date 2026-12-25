from __future__ import annotations

import numpy as np
import pandas as pd

SENSOR_COLS = ["sensor_1", "sensor_2", "sensor_3"]
REQUIRED_COLS = {"entity_id", "cycle_or_step", *SENSOR_COLS}


def feature_columns(window: int = 5) -> list[str]:
    cols: list[str] = [*SENSOR_COLS]
    for col in SENSOR_COLS:
        cols.extend([
            f"{col}_mean_{window}",
            f"{col}_std_{window}",
            f"{col}_diff_1",
        ])
    return cols


def build_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Compute leak-free per-entity rolling and delta features."""
    work = df.copy()
    if "cycle_or_step" not in work.columns and "cycle" in work.columns:
        work = work.rename(columns={"cycle": "cycle_or_step"})

    missing = REQUIRED_COLS - set(work.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = work.sort_values(["entity_id", "cycle_or_step"]).copy()

    work["cycle_or_step"] = pd.to_numeric(work["cycle_or_step"], errors="raise")
    for col in SENSOR_COLS:
        work[col] = pd.to_numeric(work[col], errors="raise")

    grouped = work.groupby("entity_id", group_keys=False)
    for col in SENSOR_COLS:
        series = grouped[col]
        work[f"{col}_mean_{window}"] = series.transform(
            lambda s: s.rolling(window=window, min_periods=1).mean()
        )
        work[f"{col}_std_{window}"] = series.transform(
            lambda s: s.rolling(window=window, min_periods=1).std().fillna(0.0)
        )
        work[f"{col}_diff_1"] = series.transform(lambda s: s.diff().fillna(0.0))

    feat_cols = feature_columns(window=window)
    work[feat_cols] = work[feat_cols].replace([np.inf, -np.inf], np.nan)
    return work
