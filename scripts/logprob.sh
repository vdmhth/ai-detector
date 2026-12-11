#!/usr/bin/env bash
# Log-prob features (GPU): optionally compare scorer pairs on S1 val, then extract one pair for every essay.
#   PAIR=olmo2_1b bash scripts/logprob.sh                               extract PAIR (default falcon3_1b)
#   COMPARE="falcon3_1b smollm2_1.7b olmo2_1b" bash scripts/logprob.sh   compare these pairs first
# Output: data/processed/logprob/<pair>/
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # the `src` package
if [ -n "${COMPARE:-}" ]; then
  python -m src.models pairs --pairs $COMPARE
fi
python -m src.models extract --pair "${PAIR:-falcon3_1b}"
