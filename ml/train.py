from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.features import build_features, feature_columns


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float | None]:
    preds = (probs >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate MedEquipGuard models.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/features.csv"))
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--metrics-out", type=Path, default=Path("artifacts/metrics.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    featured = build_features(df, window=args.window).dropna(subset=[*feature_columns(args.window), "target_fault"])

    feat_cols = feature_columns(args.window)
    X = featured[feat_cols].to_numpy(dtype=np.float64)
    y = featured["target_fault"].to_numpy(dtype=np.int64)
    groups = featured["entity_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    logreg.fit(X[train_idx], y[train_idx])
    logreg_metrics = evaluate_probs(y[test_idx], logreg.predict_proba(X[test_idx])[:, 1])

    hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=5, random_state=42)
    hgb.fit(X[train_idx], y[train_idx])
    hgb_metrics = evaluate_probs(y[test_idx], hgb.predict_proba(X[test_idx])[:, 1])

    report = {
        "rows": int(len(featured)),
        "train_entities": int(pd.Series(groups[train_idx]).nunique()),
        "test_entities": int(pd.Series(groups[test_idx]).nunique()),
        "logreg_baseline": logreg_metrics,
        "hist_gradient_boosting": hgb_metrics,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
