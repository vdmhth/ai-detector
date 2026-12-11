"""Model location: the offline copy from notebooks/prepare_offline_assets (a folder with asset_manifest.json under
$DL_ASSETS or /kaggle/input), else the Hugging Face id."""

import functools
import glob
import json
import os
from pathlib import Path


@functools.lru_cache(maxsize=None)
def local_models():
    found = {}
    for root in filter(None, (os.environ.get("DL_ASSETS"), "/kaggle/input")):
        for manifest in sorted(glob.glob(f"{root}/**/asset_manifest.json", recursive=True)):
            found.setdefault(json.loads(Path(manifest).read_text(encoding="utf-8"))["repo"], str(Path(manifest).parent))
    return found


def resolve(name):
    return name if Path(name).exists() else local_models().get(name, name)
