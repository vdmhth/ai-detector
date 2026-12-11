#!/usr/bin/env bash
# Every GPU run in order (comment out what is done).
#   SEEDS="0 1 2" SCENARIOS="s1 s3" bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-0 1 2}
SCENARIOS=${SCENARIOS:-s1 s3}
bash scripts/logprob.sh
for S in $SCENARIOS; do
  bash scripts/train.sh m1 "$S" 0
  bash scripts/train.sh m2 "$S" "$SEEDS"
  bash scripts/train.sh m3_text "$S" "$SEEDS" --knn
  bash scripts/train.sh m3_fusion "$S" "$SEEDS" --knn
  bash scripts/train.sh m3_fusion "$S" "$SEEDS" --supcon binary --knn
  bash scripts/train.sh m4 "$S" 0
done
