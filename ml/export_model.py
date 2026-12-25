from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from ml.features import build_features, feature_columns
from ml.train import evaluate_probs


def select_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    min_precision: float = 0.70,
    min_recall: float = 0.85,
    fallback: float = 0.5,
) -> tuple[float, dict[str, float | None]]:
    """Pick a decision threshold on validation probabilities to lift precision."""
    if len(np.unique(y_true)) < 2:
        return fallback, evaluate_probs(y_true, probs, threshold=fallback)

    thresholds = np.linspace(0.50, 0.95, 46)
    candidates: list[tuple[float, float, float, float]] = []

    for thr in thresholds:
        preds = (probs >= thr).astype(int)
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        candidates.append((float(thr), prec, rec, f1))

    qualified = [c for c in candidates if c[1] >= min_precision and c[2] >= min_recall]
    if qualified:
        best_thr, _, _, _ = max(qualified, key=lambda c: (c[3], c[1]))
    else:
        base_prec = candidates[0][1]
        improved = [c for c in candidates if c[1] > base_prec and c[2] > 0]
        pool = improved if improved else candidates
        best_thr, _, _, _ = max(pool, key=lambda c: (c[3], c[1]))

    return round(best_thr, 4), evaluate_probs(y_true, probs, threshold=best_thr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LogisticRegression artifact for Go.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.json"))
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--min-precision", type=float, default=0.70)
    parser.add_argument("--min-recall", type=float, default=0.85)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    feat_cols = feature_columns(args.window)
    frame = build_features(df, window=args.window).dropna(subset=[*feat_cols, "target_fault"])

    X = frame[feat_cols].to_numpy(dtype=np.float64)
    y = frame["target_fault"].to_numpy(dtype=np.int64)
    groups = frame["entity_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    if args.threshold is None:
        val_splitter = GroupShuffleSplit(n_splits=1, test_size=args.val_size, random_state=42)
        fit_rel, val_rel = next(
            val_splitter.split(X[train_idx], y[train_idx], groups=groups[train_idx])
        )
        fit_idx = train_idx[fit_rel]
        val_idx = train_idx[val_rel]

        val_scaler = StandardScaler()
        X_fit = val_scaler.fit_transform(X[fit_idx])
        X_val = val_scaler.transform(X[val_idx])

        val_clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        val_clf.fit(X_fit, y[fit_idx])
        val_probs = val_clf.predict_proba(X_val)[:, 1]

        threshold, val_metrics = select_threshold(
            y[val_idx],
            val_probs,
            min_precision=args.min_precision,
            min_recall=args.min_recall,
        )
    else:
        threshold = float(args.threshold)
        val_metrics = None

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_train, y[train_idx])

    test_probs = clf.predict_proba(X_test)[:, 1]
    safe_scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)

    artifact = {
        "model_version": "logreg-v0.3.0",
        "feature_order": feat_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": safe_scale.tolist(),
        "weights": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": threshold,
        "validation_metrics": val_metrics,
        "test_metrics": evaluate_probs(y[test_idx], test_probs, threshold=threshold),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"Exported {args.output} | threshold={threshold} | test_metrics={artifact['test_metrics']}")


if __name__ == "__main__":
    main()
