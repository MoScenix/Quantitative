#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
PACKAGE_ROOT="$DIST_DIR/kaggle_package"
PROJECT_DIR="$PACKAGE_ROOT/Quantitative"
ZIP_PATH="$DIST_DIR/Quantitative-kaggle.zip"

rm -rf "$PACKAGE_ROOT" "$ZIP_PATH"
mkdir -p "$PROJECT_DIR"

copy_path() {
  local source="$1"
  local target="$PROJECT_DIR/$source"
  mkdir -p "$(dirname "$target")"
  cp -R "$ROOT_DIR/$source" "$target"
}

copy_path "README.md"
copy_path "requirements.txt"
copy_path "configs"
copy_path "src"
copy_path "kaggle_run.py"

if [ -f "$ROOT_DIR/data/peers/README.md" ]; then
  mkdir -p "$PROJECT_DIR/data/peers"
  cp "$ROOT_DIR/data/peers/README.md" "$PROJECT_DIR/data/peers/README.md"
fi

find "$PROJECT_DIR" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$PROJECT_DIR" -type f -name "*.pyc" -delete
find "$PROJECT_DIR" -type f -name ".DS_Store" -delete

(cd "$PACKAGE_ROOT" && zip -qr "$ZIP_PATH" "Quantitative")

echo "created: $ZIP_PATH"
echo "upload this zip to Kaggle Dataset, then add that Dataset to the Notebook."
