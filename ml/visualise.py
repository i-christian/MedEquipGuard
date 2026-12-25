
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.features import SENSOR_COLS, build_features, feature_columns


def _normalize_cycle(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "cycle_or_step" not in out.columns and "cycle" in out.columns:
        out = out.rename(columns={"cycle": "cycle_or_step"})
    return out


def plot_entity_trajectories(feat: pd.DataFrame, entity_id: str, out_dir: Path) -> None:
    sub = feat[feat["entity_id"] == entity_id].sort_values("cycle_or_step")
    if sub.empty:
        return

    fig, axes = plt.subplots(len(SENSOR_COLS), 1, figsize=(9, 7), sharex=True)
    for ax, col in zip(axes, SENSOR_COLS):
        ax.plot(sub["cycle_or_step"], sub[col], label=col, linewidth=1.8)
        fault_rows = sub[sub.get("target_fault", 0) == 1]
        if not fault_rows.empty:
            ax.axvspan(
                fault_rows["cycle_or_step"].min(),
                fault_rows["cycle_or_step"].max(),
                color="crimson",
                alpha=0.12,
                label="fault horizon" if col == SENSOR_COLS[0] else None,
            )
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)

    axes[0].set_title(f"Sensor Trajectories — {entity_id}")
    axes[-1].set_xlabel("cycle_or_step")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / f"trajectory_{entity_id}.png", dpi=150)
    plt.close(fig)


def plot_feature_diagnostics(feat: pd.DataFrame, window: int, out_dir: Path) -> None:
    cols = feature_columns(window)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(10, 8))
    corr = feat[cols].corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Engineered Feature Correlation")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_correlation.png", dpi=150)
    plt.close(fig)

    if "target_fault" in feat.columns:
        melted = feat.melt(
            id_vars=["target_fault"],
            value_vars=SENSOR_COLS,
            var_name="sensor",
            value_name="value",
        )
        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.boxplot(data=melted, x="sensor", y="value", hue="target_fault", ax=ax)
        ax.set_title("Raw Sensor Distribution by Fault Label")
        fig.tight_layout()
        fig.savefig(out_dir / "sensor_by_fault.png", dpi=150)
        plt.close(fig)


def plot_model_diagnostics(feat: pd.DataFrame, window: int, model_json: Path, out_dir: Path) -> None:
    if "target_fault" not in feat.columns:
        return

    cols = feature_columns(window)
    frame = feat.dropna(subset=[*cols, "target_fault"])
    X = frame[cols].to_numpy(dtype=np.float64)
    y = frame["target_fault"].to_numpy(dtype=np.int64)
    groups = frame["entity_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]).fit(X[train_idx], y[train_idx])

    hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=5, random_state=42
    ).fit(X[train_idx], y[train_idx])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    PrecisionRecallDisplay.from_estimator(logreg, X[test_idx], y[test_idx], name="LogReg", ax=ax)
    PrecisionRecallDisplay.from_estimator(hgb, X[test_idx], y[test_idx], name="HistGB", ax=ax)
    ax.set_title("Test Set Precision-Recall Curves (Group Split)")
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    CalibrationDisplay.from_estimator(logreg, X[test_idx], y[test_idx], n_bins=10, name="LogReg", ax=ax)
    CalibrationDisplay.from_estimator(hgb, X[test_idx], y[test_idx], n_bins=10, name="HistGB", ax=ax)
    ax.set_title("Probability Calibration")
    fig.tight_layout()
    fig.savefig(out_dir / "calibration.png", dpi=150)
    plt.close(fig)

    threshold = 0.5
    if model_json.is_file():
        artifact = json.loads(model_json.read_text(encoding="utf-8"))
        threshold = float(artifact.get("threshold", threshold))

    probs = logreg.predict_proba(X[test_idx])[:, 1]
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y[test_idx], preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["healthy", "fault"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"LogReg Confusion Matrix (threshold={threshold})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

def _score_artifact_case(artifact: dict, features: dict) -> float:
    order = artifact["feature_order"]
    means = artifact["scaler_mean"]
    scales = artifact["scaler_scale"]
    weights = artifact["weights"]
    intercept = float(artifact["intercept"])

    z = intercept
    for col, mean, scale, weight in zip(order, means, scales, weights):
        x = float(features[col])
        safe_scale = float(scale) if float(scale) != 0.0 else 1.0
        z += float(weight) * ((x - float(mean)) / safe_scale)

    if z >= 0:
        return 1.0 / (1.0 + np.exp(-z))
    ez = np.exp(z)
    return float(ez / (1.0 + ez))

def _extract_parity_points(fixture: object) -> tuple[list[str], np.ndarray, np.ndarray, str, str]:
    records: list[dict]
    if isinstance(fixture, list):
        records = [r for r in fixture if isinstance(r, dict)]
    elif isinstance(fixture, dict):
        for key in ("cases", "fixtures", "samples", "rows", "items"):
            val = fixture.get(key)
            if isinstance(val, list):
                records = [r for r in val if isinstance(r, dict)]
                break
        else:
            records = []
    else:
        records = []

    labels: list[str] = []
    ref_vals: list[float] = []
    go_vals: list[float] = []
    ref_name = "sklearn"
    go_name = "go"

    artifact = fixture.get("artifact") if isinstance(fixture, dict) else None
    for i, rec in enumerate(records):
        ref_key = next(
            (k for k in ("expected_prob", "sklearn_probability", "sklearn_prob", "expected_probability") if k in rec),
            None,
        )
        if ref_key is None:
            continue

        go_key = next(
            (k for k in ("go_probability", "go_prob", "actual_probability", "go") if k in rec),
            None,
        )
        if go_key is not None:
            go_val = float(rec[go_key])
            go_name = go_key
        elif isinstance(artifact, dict) and isinstance(rec.get("features"), dict):
            go_val = _score_artifact_case(artifact, rec["features"])
            go_name = "artifact_scorer"
        else:
            continue

        labels.append(str(rec.get("name") or rec.get("entity_id") or f"case_{i}"))
        ref_vals.append(float(rec[ref_key]))
        go_vals.append(go_val)
        ref_name = ref_key

    return labels, np.asarray(ref_vals, dtype=np.float64), np.asarray(go_vals, dtype=np.float64), ref_name, go_name


def plot_parity_residuals(fixture_json: Path, out_dir: Path) -> None:
    if not fixture_json.is_file():
        return

    fixture = json.loads(fixture_json.read_text(encoding="utf-8"))
    labels, ref_probs, go_probs, ref_name, go_name = _extract_parity_points(fixture)
    if ref_probs.size == 0:
        print(f"Skipped parity_residuals.png: no scorable parity cases in {fixture_json}")
        return

    residuals = go_probs - ref_probs
    abs_err = np.abs(residuals)
    max_abs = float(abs_err.max())
    mae = float(abs_err.mean())

    fig, (ax_scatter, ax_hist) = plt.subplots(1, 2, figsize=(11, 4.5))

    x = np.arange(len(residuals))
    ax_scatter.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax_scatter.scatter(x, residuals, s=36, color="#1f77b4", alpha=0.85)
    ax_scatter.set_title(f"Parity Residuals ({go_name} - {ref_name})")
    ax_scatter.set_xlabel("Fixture case index")
    ax_scatter.set_ylabel("Probability residual")
    ax_scatter.grid(True, alpha=0.3)

    if len(labels) <= 12:
        ax_scatter.set_xticks(x)
        ax_scatter.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)

    ax_hist.hist(residuals, bins=min(20, max(5, len(residuals) // 2)), color="#2a9d8f", alpha=0.85, edgecolor="white")
    ax_hist.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax_hist.set_title(f"Residual Distribution (MAE={mae:.2e}, Max|e|={max_abs:.2e})")
    ax_hist.set_xlabel("Residual")
    ax_hist.set_ylabel("Count")
    ax_hist.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "parity_residuals.png", dpi=150)
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MedEquipGuard diagnostic plots.")
    parser.add_argument("--features-csv", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--model-json", type=Path, default=Path("artifacts/model.json"))
    parser.add_argument("--entity-id", default="ENG-042")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/plots"))
    parser.add_argument(
        "--fixture-json",
        type=Path,
        default=Path("cmd/server/testdata/parity_fixture.json"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = _normalize_cycle(pd.read_csv(args.features_csv))
    feat = build_features(raw, window=args.window)

    plot_entity_trajectories(feat, args.entity_id, args.out_dir)
    plot_feature_diagnostics(feat, args.window, args.out_dir)
    plot_model_diagnostics(feat, args.window, args.model_json, args.out_dir)
    plot_parity_residuals(args.fixture_json, args.out_dir)
    print(f"Saved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
