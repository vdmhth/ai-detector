#!/usr/bin/env bash
# Train and evaluate one model over seeds; extra arguments go to `python -m src.evaluation`.
#   bash scripts/train.sh MODEL SCENARIO [SEEDS] [options]
#   bash scripts/train.sh m3_text s1 "0 1 2" --supcon binary --knn
# MODEL: m0 m0_style m0_tfidf_style m1 m2 m3_text m3_fusion m4; SCENARIO: s1 s3 s4 s4c s5.
# Output: data/results/<run id>/; log in data/results/log_<scenario>_<model>.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # the `src` package
export PYTHONUNBUFFERED=1                              # output goes through tee
MODEL=$1
SCENARIO=$2
SEEDS=${3:-0}
shift $(( $# < 3 ? $# : 3 ))
mkdir -p data/results
for seed in $SEEDS; do
  echo "=== $MODEL $SCENARIO seed $seed $* ($(date +%H:%M:%S))" | tee -a "data/results/log_${SCENARIO}_${MODEL}.txt"
  python -m src.evaluation "$SCENARIO" --model "$MODEL" --seed "$seed" "$@" 2>&1 | tee -a "data/results/log_${SCENARIO}_${MODEL}.txt"
done
