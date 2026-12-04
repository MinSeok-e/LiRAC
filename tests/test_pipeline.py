import json
from types import SimpleNamespace

import numpy as np
import pytest

from lirac import pipeline
from lirac.io import load_npz


def setup_data(tmp_path):
    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        "\n".join(
            json.dumps(
                {"id": str(i), "text": f"Document {i}", "label": "SECRET_GOLD_LABEL"}
            )
            for i in range(21)
        )
    )
    emb = tmp_path / "embeddings.npy"
    np.save(emb, np.random.RandomState(3).normal(size=(21, 6)))
    path = tmp_path / "candidates.npz"
    pipeline.prepare(
        SimpleNamespace(
            documents=str(docs),
            embeddings=str(emb),
            dataset="bank77",
            criterion=None,
            frozen=None,
            output=str(path),
        )
    )
    return docs, path


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        assert "SECRET_GOLD_LABEL" not in json.dumps(kwargs)
        assert kwargs["reasoning_effort"] == "medium"
        ids = kwargs["response_format"]["json_schema"]["schema"]["properties"][
            "ranking"
        ]["items"]["enum"]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({"ranking": ids, "same_topic_cutoff": 8})
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )


def test_prepare_dry_run_and_resume_without_new_calls(tmp_path, monkeypatch):
    docs, path = setup_data(tmp_path)
    fake = FakeClient()
    monkeypatch.setattr(pipeline, "api_client", lambda base_url: fake)
    args = SimpleNamespace(
        documents=str(docs),
        candidates=str(path),
        output=str(tmp_path / "llm"),
        model="gpt-5-mini-2025-08-07",
        reasoning="medium",
        retry_policy="ksc",
        workers=1,
        base_url=None,
        dry_run=True,
    )
    pipeline.rank(args)
    assert fake.calls == 0
    request = json.loads((tmp_path / "llm/example_request.json").read_text())
    assert "SECRET_GOLD_LABEL" not in json.dumps(request)
    args.dry_run = False
    pipeline.rank(args)
    assert fake.calls == 21
    a = load_npz(tmp_path / "llm/ranking_cutoff.npz")
    assert a["rankings"].shape == (21, 20) and np.all(a["cutoffs"] == 8)
    pipeline.rank(args)
    assert fake.calls == 21
    args.reasoning = "low"
    with pytest.raises(ValueError, match="configuration changed"):
        pipeline.rank(args)


def test_changed_document_order_rejected(tmp_path):
    docs, path = setup_data(tmp_path)
    docs.write_text("\n".join(reversed(docs.read_text().splitlines())))
    with pytest.raises(ValueError, match="do not match"):
        pipeline.rank(SimpleNamespace(documents=str(docs), candidates=str(path)))


def test_truncated_reply_retries_with_historical_budget():
    from lirac.prompts import response_format

    limits = []

    def create(**kwargs):
        limits.append(kwargs["max_completion_tokens"])
        text = (
            ""
            if len(limits) == 1
            else json.dumps({"ranking": ["C001", "C002"], "same_topic_cutoff": 1})
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=text),
                    finish_reason="length" if not text else "stop",
                )
            ],
            usage=None,
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    config = {
        "messages": [],
        "retry_policy": "ksc",
        "max_completion_tokens": 4000,
        "model": "test",
        "response_format": response_format(["C001", "C002"]),
        "reasoning_effort": "medium",
    }
    reply = pipeline.request_one(client, config, [5, 7])
    assert limits == [4000, 5000]
    assert reply["status"] == "valid" and reply["parsed"]["ranking_indices"] == [5, 7]


def test_embedding_batch_cache_resume(tmp_path, monkeypatch):
    docs = tmp_path / "docs.jsonl"
    docs.write_text(
        "\n".join(json.dumps({"id": str(i), "text": f"Text {i}"}) for i in range(3))
    )
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=i, embedding=[float(i), 1.0])
                for i in reversed(range(len(kwargs["input"])))
            ]
        )

    fake = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr(pipeline, "api_client", lambda base_url: fake)
    args = SimpleNamespace(
        documents=str(docs),
        output=str(tmp_path / "e.npz"),
        model="test",
        batch_size=2,
        base_url=None,
    )
    pipeline.embed(args)
    assert len(calls) == 2 and load_npz(tmp_path / "e.npz")["embeddings"].shape == (
        3,
        2,
    )
    pipeline.embed(args)
    assert len(calls) == 2
    args.model = "different"
    with pytest.raises(ValueError, match="cache settings changed"):
        pipeline.embed(args)


def test_custom_pipeline_finishes_with_cluster_assignments(tmp_path, monkeypatch):
    import sys

    from lirac.cli import main

    docs, path = setup_data(tmp_path)
    monkeypatch.setattr(pipeline, "api_client", lambda base_url: FakeClient())
    run = tmp_path / "llm"
    pipeline.rank(
        SimpleNamespace(
            documents=str(docs),
            candidates=str(path),
            output=str(run),
            model="test",
            reasoning="medium",
            retry_policy="ksc",
            workers=1,
            base_url=None,
            dry_run=False,
        )
    )
    out = tmp_path / "cluster"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lirac",
            "cluster",
            "--rankings",
            str(run / "ranking_cutoff.npz"),
            "--clusters",
            "3",
            "--output",
            str(out),
        ],
    )
    main()
    assignments = [
        json.loads(s) for s in (out / "assignments.jsonl").read_text().splitlines()
    ]
    assert len(assignments) == 21 and len({r["cluster"] for r in assignments}) == 3
    assert [r["id"] for r in assignments] == [str(i) for i in range(21)]
    assert "metrics_percent" not in json.loads((out / "result.json").read_text())


def ranking_args(tmp_path, docs, candidates, *, dry_run=False, workers=1):
    return SimpleNamespace(
        documents=str(docs),
        candidates=str(candidates),
        output=str(tmp_path / "llm"),
        model="gpt-5-mini-2025-08-07",
        reasoning="medium",
        retry_policy="ksc",
        workers=workers,
        base_url=None,
        dry_run=dry_run,
    )


def test_complete_cache_needs_no_api_client(tmp_path, monkeypatch):
    docs, candidates = setup_data(tmp_path)
    args = ranking_args(tmp_path, docs, candidates)
    client = FakeClient()
    monkeypatch.setattr(pipeline, "api_client", lambda base_url: client)
    pipeline.rank(args)
    original = load_npz(tmp_path / "llm/ranking_cutoff.npz")

    def no_client(base_url):
        raise AssertionError(
            "Reusing a complete cache must not require an API client or key"
        )

    monkeypatch.setattr(pipeline, "api_client", no_client)
    pipeline.rank(args)
    restored = load_npz(tmp_path / "llm/ranking_cutoff.npz")
    for name in original:
        np.testing.assert_array_equal(original[name], restored[name])


def test_dry_run_builds_only_one_prompt(tmp_path, monkeypatch):
    docs, candidates = setup_data(tmp_path)
    build_messages = pipeline.messages
    calls = []

    def tracked(documents, anchor, order, criterion):
        calls.append(anchor)
        return build_messages(documents, anchor, order, criterion)

    monkeypatch.setattr(pipeline, "messages", tracked)
    pipeline.rank(ranking_args(tmp_path, docs, candidates, dry_run=True))
    assert calls == [0]


def test_failure_does_not_queue_the_whole_corpus(tmp_path, monkeypatch):
    docs, candidates = setup_data(tmp_path)
    monkeypatch.setattr(pipeline, "api_client", lambda base_url: object())
    calls = []

    def failed(client, config, order):
        calls.append(1)
        return {"status": "failed", "parsed": None, "attempts": []}

    monkeypatch.setattr(pipeline, "request_one", failed)
    args = ranking_args(tmp_path, docs, candidates, workers=1)
    with pytest.raises(RuntimeError, match="No valid reply"):
        pipeline.rank(args)
    assert 1 <= len(calls) <= 2
    assert not (tmp_path / "llm/ranking_cutoff.npz").exists()
    calls.clear()
    with pytest.raises(RuntimeError, match="exhausted retries"):
        pipeline.rank(args)
    assert not calls


def test_invalid_cached_decision_is_not_regenerated(tmp_path, monkeypatch):
    docs, candidates = setup_data(tmp_path)
    client = FakeClient()
    monkeypatch.setattr(pipeline, "api_client", lambda base_url: client)
    args = ranking_args(tmp_path, docs, candidates)
    pipeline.rank(args)
    path = tmp_path / "llm/responses/00000000.json"
    record = json.loads(path.read_text())
    record["parsed"]["ranking_indices"][0] = (
        0  # A self candidate is not in this row's inputs.
    )
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid cached decision"):
        pipeline.rank(args)
    assert client.calls == 21


def test_fixed2048_keeps_its_limit_and_stops_after_nine_attempts():
    from lirac.prompts import response_format

    limits = []

    def create(**kwargs):
        limits.append(kwargs["max_completion_tokens"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=""), finish_reason="length"
                )
            ],
            usage=None,
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    config = {
        "messages": [],
        "retry_policy": "fixed2048",
        "max_completion_tokens": 2048,
        "model": "test",
        "response_format": response_format(["C001", "C002"]),
        "reasoning_effort": "omit",
    }
    record = pipeline.request_one(client, config, [5, 7])
    assert limits == [2048] * 9
    assert record["status"] == "failed" and len(record["attempts"]) == 9


def test_embedding_cache_checks_batch_shape(tmp_path, monkeypatch):
    from lirac.io import read_documents, stable_hash, write_json

    docs = tmp_path / "documents.jsonl"
    docs.write_text(json.dumps({"id": "a", "text": "A document"}) + "\n")
    output = tmp_path / "embeddings.npz"
    cache = tmp_path / "embeddings_batches"
    config = {
        "model": "test",
        "documents_hash": stable_hash(read_documents(docs)),
        "batch_size": 2,
        "base_url": "https://api.openai.com/v1",
    }
    write_json(cache / "config.json", config)
    np.savez_compressed(cache / "00000000.npz", embeddings=np.ones((2, 3)))

    def no_client(base_url):
        raise AssertionError("Corrupted caches should fail before an API call")

    monkeypatch.setattr(pipeline, "api_client", no_client)
    args = SimpleNamespace(
        documents=str(docs),
        output=str(output),
        model="test",
        batch_size=2,
        base_url=None,
    )
    with pytest.raises(ValueError, match="Embedding batch"):
        pipeline.embed(args)
