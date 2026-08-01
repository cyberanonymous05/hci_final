#!/usr/bin/env bash
# Download the DAiSEE dataset (Kaggle mirror) into data/raw/daisee/.
#
# Prerequisite (one-time): a Kaggle API token at ~/.kaggle/kaggle.json
#   kaggle.com -> profile -> Settings -> API -> "Create New Token" downloads kaggle.json
#   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
#
# Then:  bash scripts/get_daisee.sh
set -euo pipefail

DEST="data/raw/daisee"
SLUG="olgaparfenova/daisee"

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "ERROR: missing ~/.kaggle/kaggle.json (Kaggle API token). See header of this script." >&2
  exit 1
fi
chmod 600 "$HOME/.kaggle/kaggle.json" 2>/dev/null || true

mkdir -p "$DEST"
echo "Downloading $SLUG -> $DEST (large, ~GBs) ..."
kaggle datasets download -d "$SLUG" -p "$DEST" --unzip

echo "Done. Contents:"
ls -la "$DEST"
echo
echo "Next: PYTHONPATH=. python -m eager.run_experiments --real"
