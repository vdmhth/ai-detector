#!/usr/bin/env bash
# Prepare the repo for GPU runs, offline (Kaggle): peft from an attached wheel, data linked from DATA if missing,
# attached log-prob stores copied to data/processed/logprob/. Outside Kaggle: pip install -e ".[gpu]".
#   bash scripts/setup.sh                 (DATA is found under /kaggle/input when not set)
#   DATA=/path/to/dl/data bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if ! python -c "import peft" 2>/dev/null; then
  wheel=$(find /kaggle/input -name 'peft-*.whl' 2>/dev/null | head -1 || true)
  if [ -n "$wheel" ]; then pip install -q --no-deps --no-index "$wheel"; else echo "peft not installed (needed by m4 only)"; fi
fi
if [ ! -f data/processed/assignments.parquet ]; then
  if [ -z "${DATA:-}" ]; then
    found=$(find /kaggle/input -path '*/interim/clean/human.jsonl' 2>/dev/null | head -1 || true)
    DATA=$(dirname "$(dirname "$(dirname "$found")")")
  fi
  [ -f "$DATA/processed/assignments.parquet" ] || { echo "DATA=$DATA has no processed/assignments.parquet" >&2; exit 1; }
  mkdir -p data/processed
  ln -sfn "$DATA/interim" data/interim
  ln -sf "$DATA/processed/assignments.parquet" data/processed/assignments.parquet
fi
mkdir -p data/processed/logprob data/results data/eda
for meta in $(find /kaggle/input -path '*/logprob/*/meta.json' 2>/dev/null || true); do
  pair_dir=$(dirname "$meta")
  [ "$(cd "$pair_dir" && pwd)" = "$(cd data/processed/logprob && pwd)/$(basename "$pair_dir")" ] && continue
  cp -rn "$pair_dir" data/processed/logprob/
  echo "log-prob store copied: $(basename "$pair_dir")"
done
PYTHONPATH=. python - <<'PY'
import torch
import transformers
from src.models.assets import local_models
print("PyTorch:", torch.__version__, "Transformers:", transformers.__version__, "CUDA build:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("BF16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
print("offline models:", sorted(local_models()) or "none (Hugging Face ids need internet)")
PY
