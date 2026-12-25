from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
import pandas as pd

from ml.features import build_features, feature_columns


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an entity cycle against /predict.")
    parser.add_argument("--entity-id", default=os.environ.get("ENTITY_ID", "ENG-042"))
    parser.add_argument("--row-idx", type=int, default=int(os.environ.get("ROW_IDX", "-1")))
    parser.add_argument("--window", type=int, default=int(os.environ.get("WINDOW", "5")))
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=Path(os.environ.get("FEATURES_CSV", "data/processed/features.csv")),
    )
    parser.add_argument(
        "--server-url",
        default=os.environ.get("SERVER_URL", "http://localhost:8080"),
    )
    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)
    feat = build_features(df, window=args.window)
    row = feat[feat["entity_id"] == args.entity_id].iloc[args.row_idx]
    cols = feature_columns(args.window)

    payload = json.dumps({
        "entity_id": f"{args.entity_id}[{args.row_idx}]",
        "features": {col: float(row[col]) for col in cols},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{args.server_url.rstrip('/')}/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        print(json.dumps(json.loads(resp.read().decode("utf-8")), indent=2))


if __name__ == "__main__":
    main()
