#!/usr/bin/env bash
set -euo pipefail

PRIMARY_URL="${CMAPSS_URL:-https://data.nasa.gov/docs/legacy/CMAPSSData.zip}"
FALLBACK_URL="${CMAPSS_FALLBACK_URL:-}"
WORK_DIR="${WORK_DIR:-/tmp/cmapss}"
RAW_DIR="${RAW_DIR:-data/raw}"
ZIP_PATH="${WORK_DIR}/CMAPSSData.zip"
VERIFY_ONLY="${VERIFY_ONLY:-0}"
STRICT_SHA256="${STRICT_SHA256:-0}"
SHA256SUMS_FILE="${SHA256SUMS_FILE:-}"

FD001_TRAIN_SHA256="${FD001_TRAIN_SHA256:-}"
FD001_TEST_SHA256="${FD001_TEST_SHA256:-}"
FD001_RUL_SHA256="${FD001_RUL_SHA256:-}"

REQUIRED_FILES=(
  "train_FD001.txt"
  "test_FD001.txt"
  "RUL_FD001.txt"
)

sha256_file() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print tolower($1)}'
  else
    echo "Error: neither sha256sum nor shasum is installed." >&2
    exit 1
  fi
}

lookup_expected_sha256() {
  local filename="$1"
  case "$filename" in
    train_FD001.txt)
      if [ -n "$FD001_TRAIN_SHA256" ]; then
        printf '%s' "$FD001_TRAIN_SHA256" | tr '[:upper:]' '[:lower:]'
        return 0
      fi
      ;;
    test_FD001.txt)
      if [ -n "$FD001_TEST_SHA256" ]; then
        printf '%s' "$FD001_TEST_SHA256" | tr '[:upper:]' '[:lower:]'
        return 0
      fi
      ;;
    RUL_FD001.txt)
      if [ -n "$FD001_RUL_SHA256" ]; then
        printf '%s' "$FD001_RUL_SHA256" | tr '[:upper:]' '[:lower:]'
        return 0
      fi
      ;;
  esac

  if [ -n "$SHA256SUMS_FILE" ] && [ -f "$SHA256SUMS_FILE" ]; then
    awk -v target="$filename" '
      $2 == target || $2 == ("./" target) || $2 == ("data/raw/" target) {
        print tolower($1)
        exit
      }
    ' "$SHA256SUMS_FILE"
  fi
}

verify_fd001() {
  local status=0
  local missing=0

  mkdir -p "$RAW_DIR"

  for f in "${REQUIRED_FILES[@]}"; do
    local path="${RAW_DIR}/${f}"
    if [ ! -s "$path" ]; then
      echo "Missing or empty required file: $path" >&2
      missing=1
      status=1
      continue
    fi

    local actual expected
    actual="$(sha256_file "$path")"
    expected="$(lookup_expected_sha256 "$f")"

    if [ -n "$expected" ]; then
      if [ "$actual" != "$expected" ]; then
        echo "SHA-256 mismatch for $f:" >&2
        echo "  expected: $expected" >&2
        echo "  actual:   $actual" >&2
        status=1
      else
        echo "OK  $f (sha256: $actual)"
      fi
    else
      echo "OK  $f (present; sha256: $actual)"
      if [ "$STRICT_SHA256" = "1" ]; then
        echo "Error: STRICT_SHA256=1 and no expected SHA-256 configured for $f." >&2
        status=1
      fi
    fi
  done

  if [ "$missing" -eq 1 ]; then
    return 1
  fi
  return "$status"
}

if [ "$VERIFY_ONLY" = "1" ]; then
  verify_fd001
  exit $?
fi

if ! command -v unzip >/dev/null 2>&1; then
  echo "Error: unzip is required." >&2
  exit 1
fi

mkdir -p "$WORK_DIR" "$RAW_DIR"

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
  if [ -n "$FALLBACK_URL" ] && [ "$FALLBACK_URL" != "$PRIMARY_URL" ]; then
    echo "Primary download was not a valid zip archive; trying fallback..." >&2
    download_zip "$FALLBACK_URL"
  else
    echo "Error: downloaded file at $ZIP_PATH is not a valid zip archive." >&2
    exit 1
  fi
fi

unzip -qo "$ZIP_PATH" -d "$WORK_DIR"

for f in "${REQUIRED_FILES[@]}"; do
  src="$(find "$WORK_DIR" -name "$f" -print -quit)"
  if [ -z "$src" ]; then
    echo "Error: expected $f inside $WORK_DIR after extraction." >&2
    exit 1
  fi
  cp "$src" "$RAW_DIR/$f"
done

verify_fd001
