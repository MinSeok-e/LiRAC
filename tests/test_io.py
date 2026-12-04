"""Interrupted cache writes must not destroy previously completed results."""

import json

import numpy as np
import pytest

from lirac.io import load_npz, read_documents, write_json, write_npz


def test_failed_npz_write_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "vectors.npz"
    write_npz(path, embeddings=np.ones((2, 3)))
    previous = path.read_bytes()

    def interrupted(stream, **arrays):
        stream.write(b"partial archive")
        raise OSError("simulated disk failure")

    monkeypatch.setattr(np, "savez_compressed", interrupted)
    with pytest.raises(OSError, match="simulated"):
        write_npz(path, embeddings=np.zeros((2, 3)))
    assert path.read_bytes() == previous
    np.testing.assert_array_equal(load_npz(path)["embeddings"], np.ones((2, 3)))
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_json_keeps_the_previous_cache(tmp_path):
    path = tmp_path / "response.json"
    write_json(path, {"status": "valid"})
    with pytest.raises(ValueError):
        write_json(path, {"score": float("nan")})
    assert json.loads(path.read_text()) == {"status": "valid"}
    assert not list(tmp_path.glob("*.tmp"))


def test_document_reader_drops_labels_and_reports_invalid_line(tmp_path):
    path = tmp_path / "documents.jsonl"
    path.write_text("\n" + json.dumps({"text": "Hello", "label": "private"}) + "\n")
    assert read_documents(path) == [{"id": "0", "text": "Hello"}]
    path.write_text('{"text": "Hello"}\nnot-json\n')
    with pytest.raises(ValueError, match="line 2"):
        read_documents(path)
