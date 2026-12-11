"""Inference artifacts for all detectors. Only load trusted local artifacts (M0 uses joblib)."""

import json
from pathlib import Path

import numpy as np


def save(model, directory, kind, pair):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = dict(version=1, kind=kind, name=model.name, pair=pair)
    if kind.startswith("m0"):
        import joblib
        joblib.dump(model.model, directory / "pipeline.joblib")
    elif kind == "m1":
        pass  # zero-shot: nothing to save
    elif kind == "m2":
        import torch
        inputs = model.inputs
        meta.update(batch_size=model.batch_size, max_tokens=inputs.max_tokens,
                    mean=inputs.mean.tolist(), std=inputs.std.tolist(),
                    doc_mean=inputs.doc_mean, doc_std=inputs.doc_std)
        torch.save({k: v.detach().cpu() for k, v in model.net.state_dict().items()}, directory / "detector.pt")
    elif kind == "m4":
        import torch
        model.net.model.config.save_pretrained(directory / "backbone")
        model.net.model.peft_config["default"].save_pretrained(directory / "adapter")
        model.tokenizer.save_pretrained(directory / "backbone")
        model.span_tok.save_pretrained(directory / "span_tokenizer")
        meta.update(batch_size=model.batch_size, max_len=model.max_len,
                    dtypes={k: str(v.dtype).removeprefix("torch.") for k, v in model.net.state_dict().items()})
        # unmerged state: classifier, frozen base and LoRA exactly as trained
        torch.save({k: v.detach().cpu() for k, v in model.net.state_dict().items()}, directory / "detector.pt")
    else:
        raise ValueError(f"Unsupported checkpoint kind: {kind}")
    (directory / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load(directory, store_dir=None):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    kind = meta["kind"]
    if meta["version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    if kind in ("text", "fusion"):
        from .deberta import M3Text
        return M3Text.from_checkpoint(directory, store_dir=store_dir)
    if kind.startswith("m0"):
        import joblib
        from .tfidf import M0
        model = M0()
        model.model = joblib.load(directory / "pipeline.joblib")
    elif kind in ("m1", "m2"):
        if store_dir is None:
            raise ValueError(f"{kind} requires store_dir")
        if kind == "m1":
            from .binoculars import M1
            model = M1(store_dir, meta["pair"])
        else:
            import torch
            from .logprob_cnn import M2, M2Net, LogProbEncoder
            model = M2(store_dir, meta["pair"], batch_size=meta["batch_size"], max_tokens=meta["max_tokens"])
            model.inputs.mean = np.array(meta["mean"], np.float32)
            model.inputs.std = np.array(meta["std"], np.float32)
            model.inputs.doc_mean, model.inputs.doc_std = meta["doc_mean"], meta["doc_std"]
            model.net = M2Net(LogProbEncoder())
            model.net.load_state_dict(torch.load(directory / "detector.pt", map_location="cpu", weights_only=True))
            model.net.eval()
    elif kind == "m4":
        import torch
        from peft import PeftConfig, get_peft_model
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
        from .llm_lora import M4, Logits
        model = M4(str(directory / "backbone"), str(directory / "span_tokenizer"),
                   batch_size=meta["batch_size"], max_len=meta["max_len"])
        config = AutoConfig.from_pretrained(directory / "backbone", local_files_only=True)
        base = AutoModelForSequenceClassification.from_config(config, dtype=torch.float32)
        model.net = Logits(get_peft_model(base, PeftConfig.from_pretrained(directory / "adapter")))
        # restore the run's dtypes (frozen bf16, trainable fp32)
        for key, value in list(model.net.named_parameters()) + list(model.net.named_buffers()):
            if key in meta["dtypes"]:
                value.data = value.data.to(getattr(torch, meta["dtypes"][key]))
        model.net.load_state_dict(torch.load(directory / "detector.pt", map_location="cpu", weights_only=True))
        model.tokenizer = AutoTokenizer.from_pretrained(directory / "backbone", local_files_only=True)
        model.span_tok = AutoTokenizer.from_pretrained(directory / "span_tokenizer", local_files_only=True)
        model.net.eval()
    else:
        raise ValueError(f"Unsupported checkpoint kind: {kind}")
    model.name = meta["name"]
    return model
