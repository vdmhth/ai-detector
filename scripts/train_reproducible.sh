#!/usr/bin/env bash
# Train the core detectors, then replay every checkpoint in a fresh process.
# Usage: bash scripts/train_reproducible.sh s1 "0 1 2"
#        MODELS="m2 m3_text m3_fusion" bash scripts/train_reproducible.sh s3 "0"   (subset; default: all core models)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
SCENARIO=${1:-s1}
SEEDS=${2:-0}
STAMP=$(date -u +%Y%m%dT%H%M%S)
MODELS=${MODELS:-"m0 m0_style m0_tfidf_style m1 m2 m3_text m3_fusion"}
failed=()
for model in $MODELS; do
  for seed in $SEEDS; do
    # M1 is zero-shot: one run
    if [[ "$model" == m1 && "$seed" != "${SEEDS%% *}" ]]; then continue; fi
    run_id="${STAMP}_${SCENARIO}_${model}_s${seed}"
    options=()
    if [[ "$model" == m3_* ]]; then options+=(--knn); fi
    bash scripts/train.sh "$model" "$SCENARIO" "$seed" --run-id "$run_id" "${options[@]}"
    store=()
    if [[ "$model" == m1 || "$model" == m2 || "$model" == m3_fusion ]]; then
      store=(--store data/processed/logprob/olmo2_1b)
    fi
    # M3 scores in fp32: a fresh process reproduces them to ~1e-6; decisions and counts must be identical
    if [[ "$model" == m3_* ]]; then store+=(--atol 1e-4 --auroc-atol 1e-4); fi
    while IFS= read -r -d '' manifest; do
      checkpoint=$(dirname "$manifest")
      fold=$(basename "$checkpoint")
      # a failed replay is reported at the end, not fatal
      if ! python -m src.evaluation.reproduce "$checkpoint" "${store[@]}" \
          > "data/results/$run_id/replay_${fold}.json" 2> "data/results/$run_id/replay_${fold}.err"; then
        echo "REPLAY FAILED: $checkpoint (see data/results/$run_id/replay_${fold}.err)"
        tail -5 "data/results/$run_id/replay_${fold}.err"
        failed+=("$checkpoint")
      fi
    done < <(find "checkpoints/$run_id" -name sha256.json -print0)
  done
done
if (( ${#failed[@]} )); then
  printf 'Replay failed for %d checkpoint(s):\n' "${#failed[@]}"
  printf '  %s\n' "${failed[@]}"
  exit 1
fi
