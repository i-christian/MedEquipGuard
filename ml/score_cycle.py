from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
import pandas as pd

from ml.features import build_features, feature_columns


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an entity cycle against /predict.")
    parser.add_argument("--entity-id", default=os.environ.get("ENTITY_ID", "ENG-042"))
    parser.add_argument("--row-idx", type=int, default=_env_int("ROW_IDX", -1))
    parser.add_argument("--window", type=int, default=_env_int("WINDOW", 5))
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

    if not args.features_csv.is_file():
        sys.exit(f"Features CSV not found: {args.features_csv}")

    try:
        df = pd.read_csv(args.features_csv)
    except pd.errors.EmptyDataError as exc:
        sys.exit(f"Features CSV is empty: {args.features_csv} ({exc})")

    if df.empty:
        sys.exit(f"Features CSV contains 0 rows: {args.features_csv}")

    feat = build_features(df, window=args.window)
    entity_rows = feat[feat["entity_id"] == args.entity_id]
    if entity_rows.empty:
        available = sorted(feat["entity_id"].dropna().unique().tolist())[:5]
        sys.exit(f"No rows found for entity_id={args.entity_id!r}. Sample IDs: {available}")

    n = len(entity_rows)
    if args.row_idx < -n or args.row_idx >= n:
        sys.exit(f"row-idx {args.row_idx} out of range for {args.entity_id} (valid: [{-n}, {n - 1}])")

    row = entity_rows.iloc[args.row_idx]
    cols = feature_columns(args.window)

    features: dict[str, float] = {}
    bad_cols: list[str] = []
    for col in cols:
        val = float(row[col])
        if not math.isfinite(val):
            bad_cols.append(col)
        else:
            features[col] = val
    if bad_cols:
        sys.exit(f"Non-finite feature values for {args.entity_id}[{args.row_idx}]: {bad_cols}")

    payload = json.dumps({
        "entity_id": f"{args.entity_id}[{args.row_idx}]",
        "features": features,
    }).encode("utf-8")

    url = f"{args.server_url.rstrip('/')}/predict"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        sys.exit(f"POST {url} failed with HTTP {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        sys.exit(f"POST {url} failed: {exc.reason}")

    print(json.dumps(json.loads(body), indent=2))


if __name__ == "__main__":
    main()
