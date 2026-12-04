"""Small file helpers shared by inference, clustering, and reproduction."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def _atomic_output(path, *, binary=False):
    """Replace a completed file atomically; keep the old file on write failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if binary else "w"
    options = {} if binary else {"encoding": "utf-8"}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            **options,
        ) as stream:
            temporary = Path(stream.name)
            yield stream
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json(path):
    """Read a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    """Save JSON without exposing a partially written response cache."""
    with _atomic_output(path) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_npz(path, **arrays):
    """Save compressed arrays atomically, including interrupted API batches."""
    with _atomic_output(path, binary=True) as stream:
        np.savez_compressed(stream, **arrays)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value):
    """Deterministic JSON fingerprint; independent of dictionary insertion order."""
    serialized = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def load_npz(path):
    """Load numeric/string arrays only; never deserialize pickled objects."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def read_documents(path):
    """Read JSONL and allow only document IDs and text to reach the LLM."""
    documents = []
    seen_ids = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error.msg}"
                ) from error
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("text"), str)
                or not row["text"].strip()
            ):
                raise ValueError(
                    f"JSONL line {line_number} must contain a nonempty text field"
                )
            document_id = str(row.get("id", len(documents)))
            if document_id in seen_ids:
                raise ValueError("Document IDs must be unique")
            seen_ids.add(document_id)
            # Gold labels and any other metadata are deliberately dropped.
            documents.append({"id": document_id, "text": row["text"]})
    if not documents:
        raise ValueError("JSONL must contain at least one document")
    return documents
