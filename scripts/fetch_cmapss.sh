#!/usr/bin/env bash
set -euo pipefail

PRIMARY_URL="${CMAPSS_URL:-https://data.nasa.gov/docs/legacy/CMAPSSData.zip}"
FALLBACK_URL="${CMAPSS_FALLBACK_URL:-}"
WORK_DIR="${WORK_DIR:-/tmp/cmapss}"
RAW_DIR="${RAW_DIR:-data/raw}"
ZIP_PATH="${WORK_DIR}/CMAPSSData.zip"

mkdir -p "$WORK_DIR" "$RAW_DIR"

for cmd in unzip; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: $cmd is required." >&2
    exit 1
  fi
done

download_zip() {
  local url="$1"
  echo "Downloading C-MAPSS archive from: $url"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --connect-timeout 15 --max-time 180 --retry 3 --retry-delay 2 -o "$ZIP_PATH" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -T 15 -O "$ZIP_PATH" "$url"
  else
    echo "Error: neither curl nor wget is installed." >&2
    exit 1
  fi
  unzip -tq "$ZIP_PATH" >/dev/null 2>&1
}

if ! download_zip "$PRIMARY_URL"; then
  echo "Primary download was not a valid zip archive; trying fallback..." >&2
  if [ -n "$FALLBACK_URL" ] && [ "$FALLBACK_URL" != "$PRIMARY_URL" ]; then
    download_zip "$FALLBACK_URL" || {
      echo "Error: both primary and fallback downloads failed validation. Save CMAPSSData.zip to $ZIP_PATH and re-run with CMAPSS_URL=file://$ZIP_PATH." >&2
      exit 1
    }
  else
    echo "Error: downloaded file at $ZIP_PATH is not a valid zip archive." >&2
    exit 1
  fi
fi

unzip -qo "$ZIP_PATH" -d "$WORK_DIR"

for f in train_FD001.txt test_FD001.txt RUL_FD001.txt; do
  src="$(find "$WORK_DIR" -name "$f" -print -quit)"
  if [ -z "$src" ]; then
    echo "Error: expected $f inside $WORK_DIR after extraction." >&2
    exit 1
  fi
  cp "$src" "$RAW_DIR/$f"
done

echo "Extracted FD001 files to $RAW_DIR:"
ls -lh "$RAW_DIR"/train_FD001.txt "$RAW_DIR"/test_FD001.txt "$RAW_DIR"/RUL_FD001.txt
