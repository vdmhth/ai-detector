import json

from src.models import assets


def test_resolve_prefers_attached_offline_copy(tmp_path, monkeypatch):
    copy = tmp_path / "assets" / "microsoft__deberta-v3-base"
    copy.mkdir(parents=True)
    (copy / "asset_manifest.json").write_text(json.dumps({"repo": "microsoft/deberta-v3-base"}), encoding="utf-8")
    monkeypatch.setenv("DL_ASSETS", str(tmp_path))
    assets.local_models.cache_clear()
    try:
        assert assets.resolve("microsoft/deberta-v3-base") == str(copy)
        assert assets.resolve("tiiuae/Falcon3-1B-Base") == "tiiuae/Falcon3-1B-Base"   # not attached: the id itself
        assert assets.resolve(str(tmp_path)) == str(tmp_path)                           # a local dir stays
    finally:
        assets.local_models.cache_clear()
