#!/usr/bin/env bash
set -euo pipefail

# Minimal pre-download script (datasets only) using `huggingface-cli download`.
# Usage:
#   bash tools/prepull_hf_min.sh                # uses $HF_HOME or default cache
#   bash tools/prepull_hf_min.sh "/path/to/hf"  # override cache dir

CACHE_DIR="${1:-${HF_HOME:-$HOME/.cache/huggingface}}"
LOCAL_ROOT="$CACHE_DIR"

export HF_HOME="$CACHE_DIR"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

# Edit this list if you need to change datasets.
DATASETS=(
  "MLVU/MVLU"
  "longvideobench/LongVideoBench"
  "nyu-visionx/VSI-Bench"
  "Apollo-LMMs/LongTimeScope"
  "Apollo-LMMs/TimeScope"
  "yale-nlp/TOMATO"
)

dl() {
  local repo_id="$1"; shift
  local type="$1"; shift # dataset | model
  local owner="${repo_id%%/*}"
  local name="${repo_id##*/}"
  local dir_type="${type}s"
  local local_dir="${LOCAL_ROOT}/${dir_type}--${owner}--${name}"
  mkdir -p "$local_dir"
  echo "[prepull] $type: $repo_id -> $local_dir"
  huggingface-cli download "$repo_id" \
    --repo-type "$type" \
    --cache-dir "$CACHE_DIR" \
    --local-dir "$local_dir" \
    --local-dir-use-symlinks False
}

for ds in "${DATASETS[@]}"; do dl "$ds" dataset; done

echo "Done."
