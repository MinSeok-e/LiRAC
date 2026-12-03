"""Portable, non-pickle data formats and atomic output."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def read_documents(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(not isinstance(r, dict) or not isinstance(r.get("text"), str) or not r["text"].strip() for r in rows):
        raise ValueError("JSONL must contain one nonempty text field per document")
    ids = [str(row.get("id", i)) for i, row in enumerate(rows)]
    if len(set(ids)) != len(ids):
        raise ValueError("Document IDs must be unique")
    # Only these two fields can reach the LLM. Gold labels are deliberately dropped.
    return [{"id": key, "text": row["text"]} for key, row in zip(ids, rows)]
