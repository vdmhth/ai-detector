"""File formats and deterministic ids (a subset of the generation project's aigt.io)."""

import hashlib
import json
import os
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def words(text):
    return len(text.split())


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def load_context(path):
    """data/external/context.json, written by the generation project's prepare-context."""
    with open(path, encoding="utf-8") as stream:
        context = json.load(stream)
    fingerprint = context.get("fingerprint")
    payload = {key: value for key, value in context.items() if key != "fingerprint"}
    if context.get("schema_version") != 1 or fingerprint != digest(payload):
        raise ValueError("Context schema/fingerprint is invalid; copy a fresh context.json from the generation project")
    return context


def write_artifact(path, content, *, overwrite=False):
    """Atomic write; rewriting the same content is a no-op."""
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") == content:
            return
        if not overwrite:
            raise ValueError(f"{path} already exists with different contents; use --overwrite explicitly")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value, **kwargs):
    write_artifact(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", **kwargs)


def write_jsonl(path, values, **kwargs):
    write_artifact(path, "".join(canonical(value) + "\n" for value in values), **kwargs)
