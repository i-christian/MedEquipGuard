from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from ml.prepare_data import (
    CMAPSS_COLUMNS,
    compute_rul,
    load_rul_ground_truth,
    prepare_dataset,
    validate_sensor_columns,
)


def _write_cmapss_raw(path: Path, rows: list[list[float]]) -> None:
    lines = [" ".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_row(unit_id: int, cycle: int, s1: float = 642.5, s2: float = 1590.0, s3: float = 1408.0) -> list[float]:
    row = [float(unit_id), float(cycle), 0.0, 0.0, 100.0]
    sensors = [s1, s2, s3] + [500.0 + i for i in range(4, 22)]
    return row + sensors


def test_prepare_dataset_test_file_rul_alignment(tmp_path: Path) -> None:
    raw_test = tmp_path / "test_FD001.txt"
    rul_file = tmp_path / "RUL_FD001.txt"
    out_csv = tmp_path / "test_features.csv"

    rows = [
        _make_row(1, 1, s1=642.0),
        _make_row(1, 2, s1=642.2),
        _make_row(1, 3, s1=642.4),
        _make_row(2, 1, s1=642.1),
        _make_row(2, 2, s1=642.3),
    ]
    _write_cmapss_raw(raw_test, rows)
    rul_file.write_text("18\n40\n", encoding="utf-8")

    df = prepare_dataset(
        input_path=raw_test,
        output_path=out_csv,
        fault_horizon=20,
        rul_file=rul_file,
    )

    assert out_csv.exists()
    assert list(df["entity_id"]) == ["ENG-001", "ENG-001", "ENG-001", "ENG-002", "ENG-002"]

    assert list(df["rul"]) == [20.0, 19.0, 18.0, 41.0, 40.0]
    assert list(df["target_fault"]) == [1, 1, 1, 0, 0]


def test_load_rul_ground_truth_count_mismatch(tmp_path: Path) -> None:
    rul_file = tmp_path / "RUL_FD001.txt"
    rul_file.write_text("12\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not match unit count"):
        load_rul_ground_truth(rul_file, unit_ids=[1, 2])


def test_compute_rul_count_mismatch_for_non_contiguous_units(tmp_path: Path) -> None:
    rul_file = tmp_path / "RUL_FD001.txt"
    rul_file.write_text("12\n", encoding="utf-8")

    df = pd.DataFrame({"unit_id": [1, 3], "cycle": [1, 1]})
    with pytest.raises(ValueError, match="does not match unit count"):
        compute_rul(df, rul_file=rul_file)

@pytest.mark.parametrize(
    ("drop_col", "match"),
    [
        ("sensor_2", "Missing required sensor columns"),
    ],
)
def test_validate_sensor_columns_missing_sensor(drop_col: str, match: str) -> None:
    cols = [c for c in CMAPSS_COLUMNS if c != drop_col]
    df = pd.DataFrame([[1, 1] + [0.0] * (len(cols) - 2)], columns=cols)

    with pytest.raises(ValueError, match=match):
        validate_sensor_columns(df)


def test_validate_sensor_columns_non_finite_values() -> None:
    df = pd.DataFrame({
        "unit_id": [1, 1],
        "cycle": [1, 2],
        "sensor_1": [642.0, float("inf")],
        "sensor_2": [1590.0, 1591.0],
        "sensor_3": [1408.0, 1409.0],
    })

    with pytest.raises(ValueError, match="non-finite values"):
        validate_sensor_columns(df)
