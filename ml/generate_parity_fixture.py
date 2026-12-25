from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURE_ORDER = [
    "sensor_1", "sensor_2", "sensor_3",
    "sensor_1_mean_5", "sensor_1_std_5", "sensor_1_diff_1",
    "sensor_2_mean_5", "sensor_2_std_5", "sensor_2_diff_1",
    "sensor_3_mean_5", "sensor_3_std_5", "sensor_3_diff_1",
]


def build_fixture(seed: int = 42, threshold: float = 0.75) -> dict:
    rng = np.random.default_rng(seed)
    X_train = rng.normal(
        loc=[642.7, 1590.5, 1408.9] + [0.0] * 9,
        scale=1.5,
        size=(200, 12),
    )
    score_proxy = X_train[:, 0] + 0.5 * X_train[:, 2]
    y_train = (score_proxy > np.median(score_proxy)).astype(int)

    scaler = StandardScaler().fit(X_train)
    X_scaled = scaler.transform(X_train)

    clf = LogisticRegression(max_iter=1000, random_state=seed).fit(X_scaled, y_train)
    safe_scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)

    samples = [
        ("low_risk", rng.normal(loc=640.0, scale=0.5, size=12)),
        ("mid_risk", rng.normal(loc=642.7, scale=1.0, size=12)),
        ("high_risk", rng.normal(loc=646.0, scale=1.2, size=12)),
    ]

    cases = []
    for name, sample in samples:
        scaled = scaler.transform(sample.reshape(1, -1))
        prob = float(clf.predict_proba(scaled)[0, 1])
        cases.append({
            "name": name,
            "features": {k: float(v) for k, v in zip(FEATURE_ORDER, sample)},
            "expected_prob": prob,
        })

    return {
        "artifact": {
            "model_version": "logreg-parity-fixture",
            "feature_order": FEATURE_ORDER,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": safe_scale.tolist(),
            "weights": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            "threshold": threshold,
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic parity fixture.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cmd/server/testdata/parity_fixture.json"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()

    fixture = build_fixture(seed=args.seed, threshold=args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
