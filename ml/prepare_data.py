from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

CMAPSS_COLUMNS = [
    "unit_id",
    "cycle",
    "op_1",
    "op_2",
    "op_3",
    *(f"sensor_{i}" for i in range(1, 22)),
]

DEFAULT_REQUIRED_SENSORS = ("sensor_1", "sensor_2", "sensor_3")


def load_cmapss_raw(path: Path) -> pd.DataFrame:
    """Load whitespace-delimited C-MAPSS raw data (with or without headers)."""
    first_line = path.read_text(encoding="utf-8").splitlines()
    has_header = bool(first_line) and first_line[0].lstrip().startswith(("unit_id", "entity_id"))

    if has_header:
        df = pd.read_csv(path, sep=r"\s+|,", engine="python")
    else:
        df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
        df = df.dropna(axis=1, how="all")
        if df.shape[1] != len(CMAPSS_COLUMNS):
            raise ValueError(
                f"Expected {len(CMAPSS_COLUMNS)} C-MAPSS columns in {path}, got {df.shape[1]}"
            )
        df.columns = CMAPSS_COLUMNS

    if "unit_id" not in df.columns and "entity_id" in df.columns:
        df = df.rename(columns={"entity_id": "unit_id"})

    return df


def validate_sensor_columns(
    df: pd.DataFrame,
    required_sensors: tuple[str, ...] = DEFAULT_REQUIRED_SENSORS,
) -> None:
    """Verify key metadata and sensor columns exist, are numeric, and contain finite values."""
    required_meta = {"unit_id", "cycle"}
    missing_meta = sorted(required_meta - set(df.columns))
    if missing_meta:
        raise ValueError(f"Missing required metadata columns: {missing_meta}")

    missing_sensors = [col for col in required_sensors if col not in df.columns]
    if missing_sensors:
        raise ValueError(f"Missing required sensor columns: {missing_sensors}")

    for col in required_sensors:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.isna().any():
            bad_rows = int(numeric.isna().sum())
            raise ValueError(f"Sensor column {col} has {bad_rows} non-numeric or NaN values")
        if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Sensor column {col} contains non-finite values")


def load_rul_ground_truth(rul_path: Path, unit_ids: list[int]) -> dict[int, float]:
    """Load C-MAPSS RUL_*.txt ground truth aligned to sorted unit IDs."""
    raw = pd.read_csv(rul_path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all")
    if raw.shape[1] < 1:
        raise ValueError(f"RUL file {rul_path} has no values")

    values = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"RUL file {rul_path} contains invalid or non-finite values")

    rul_list = values.to_numpy(dtype=np.float64)
    if len(rul_list) != len(unit_ids):
        raise ValueError(
            f"RUL row count ({len(rul_list)}) does not match unit count ({len(unit_ids)})"
        )

    return {int(uid): float(rul_val) for uid, rul_val in zip(sorted(unit_ids), rul_list)}


def compute_rul(df: pd.DataFrame, rul_file: Path | None = None) -> pd.Series:
    """Compute per-cycle RUL for training runs or test runs with RUL ground truth."""
    unit_ids = sorted(int(u) for u in df["unit_id"].unique())
    max_cycles = df.groupby("unit_id")["cycle"].transform("max")

    if rul_file is None:
        return (max_cycles - df["cycle"]).astype(np.float64)

    terminal_rul = load_rul_ground_truth(rul_file, unit_ids)
    mapped_terminal = df["unit_id"].map(terminal_rul)
    if mapped_terminal.isna().any():
        missing_units = sorted(df.loc[mapped_terminal.isna(), "unit_id"].unique().tolist())
        raise ValueError(f"Missing RUL ground truth for units: {missing_units}")

    return (mapped_terminal + (max_cycles - df["cycle"])).astype(np.float64)


def prepare_dataset(
    input_path: Path,
    output_path: Path,
    fault_horizon: int = 20,
    rul_file: Path | None = None,
    required_sensors: tuple[str, ...] = DEFAULT_REQUIRED_SENSORS,
) -> pd.DataFrame:
    df = load_cmapss_raw(input_path)
    validate_sensor_columns(df, required_sensors=required_sensors)

    df = df.copy()
    df["unit_id"] = pd.to_numeric(df["unit_id"], errors="raise").astype(int)
    df["cycle"] = pd.to_numeric(df["cycle"], errors="raise").astype(int)
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    df["rul"] = compute_rul(df, rul_file=rul_file)
    df["target_fault"] = (df["rul"] <= fault_horizon).astype(int)
    df["entity_id"] = df["unit_id"].map(lambda u: f"ENG-{u:03d}")

    keep_cols = ["entity_id", "unit_id", "cycle", *required_sensors, "rul", "target_fault"]
    out_df = df[keep_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare C-MAPSS features with RUL labels.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/train_FD001.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--rul-file", type=Path, default=None, help="Optional RUL_*.txt for test sets")
    parser.add_argument("--fault-horizon", type=int, default=20)
    parser.add_argument(
        "--required-sensors",
        nargs="+",
        default=list(DEFAULT_REQUIRED_SENSORS),
        help="Sensor columns that must exist and stay finite",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_df = prepare_dataset(
        input_path=args.input,
        output_path=args.output,
        fault_horizon=args.fault_horizon,
        rul_file=args.rul_file,
        required_sensors=tuple(args.required_sensors),
    )
    print(f"Wrote {len(out_df)} rows to {args.output}")


if __name__ == "__main__":
    main()
