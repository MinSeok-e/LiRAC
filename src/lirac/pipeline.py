"""Fresh-data pipeline: embed documents, prepare neighbors, and obtain decisions.

Each command saves its own artifacts. API clients are created only when a new
request is necessary; a complete response cache can be reused offline.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np

from .core import nearest_candidates, validate_rankings
from .io import (
    load_npz,
    read_documents,
    read_json,
    sha256,
    stable_hash,
    write_json,
    write_npz,
)
from .prompts import (
    CRITERIA,
    PROMPT_VERSION,
    candidate_order,
    messages,
    parse_response,
    response_format,
)

N_CANDIDATES = 20
DEFAULT_API_URL = "https://api.openai.com/v1"


def api_client(base_url=None):
    """Let the SDK read OPENAI_API_KEY; never save credentials in artifacts."""
    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError(
            'Install API support with: pip install -e ".[api]"'
        ) from error
    return OpenAI(base_url=base_url, timeout=120.0, max_retries=3)


def _check_config(path, config, error_message):
    """Reject changes to a cached run before making any API request."""
    if path.exists() and read_json(path) != config:
        raise ValueError(error_message)
    write_json(path, config)


def _validate_embedding_batch(values, expected_rows, dimension=None):
    if (
        values.ndim != 2
        or values.shape[0] != expected_rows
        or values.shape[1] == 0
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Embedding batch must have one finite vector per requested document"
        )
    if dimension is not None and values.shape[1] != dimension:
        raise ValueError("Embedding dimensions differ between batches")


def embed(args):
    """Embed in resumable batches, checking both cached and fresh vectors."""
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    documents = read_documents(args.documents)
    output = Path(args.output)
    cache = output.parent / (output.stem + "_batches")
    cache.mkdir(parents=True, exist_ok=True)
    config = {
        "model": args.model,
        "documents_hash": stable_hash(documents),
        "batch_size": args.batch_size,
        "base_url": args.base_url or DEFAULT_API_URL,
    }
    _check_config(
        cache / "config.json",
        config,
        "Embedding cache settings changed; choose a new output path",
    )
    client = None
    batches = []
    dimension = None
    for start in range(0, len(documents), args.batch_size):
        batch = documents[start : start + args.batch_size]
        path = cache / f"{start:08d}.npz"
        if path.exists():
            values = load_npz(path)["embeddings"]
        else:
            if client is None:
                client = api_client(args.base_url)
            response = client.embeddings.create(
                model=args.model,
                input=[row["text"] for row in batch],
                encoding_format="float",
            )
            ordered = sorted(response.data, key=lambda row: row.index)
            if [row.index for row in ordered] != list(range(len(batch))):
                raise ValueError("Incomplete embedding API response")
            values = np.array([row.embedding for row in ordered], dtype=np.float64)
            _validate_embedding_batch(values, len(batch), dimension)
            write_npz(path, embeddings=values)
        _validate_embedding_batch(values, len(batch), dimension)
        dimension = values.shape[1]
        batches.append(values)

    embeddings = np.concatenate(batches)
    write_npz(
        output,
        embeddings=embeddings,
        documents_hash=np.array(config["documents_hash"]),
        doc_ids=np.array([row["id"] for row in documents]),
    )
    write_json(
        output.with_suffix(".json"),
        {
            **config,
            "identity": stable_hash(config),
            "n_documents": len(documents),
            "dimension": embeddings.shape[1],
        },
    )
    print(f"Saved {len(documents)} document embeddings to {output}")


def _read_embeddings(path, documents):
    if path.suffix == ".npy":
        embeddings = np.load(path, allow_pickle=False)
    else:
        saved = load_npz(path)
        embeddings = saved["embeddings"]
        if "documents_hash" in saved and str(saved["documents_hash"]) != stable_hash(
            documents
        ):
            raise ValueError("Documents/order differ from the embedding input")
    if (
        embeddings.ndim != 2
        or len(embeddings) != len(documents)
        or embeddings.shape[1] == 0
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError("Embeddings must have one finite row per input document")
    return embeddings


def prepare(args):
    """Retrieve and shuffle candidates without using document labels."""
    documents = read_documents(args.documents)
    embedding_path = Path(args.embeddings)
    embeddings = _read_embeddings(embedding_path, documents)
    if len(documents) <= N_CANDIDATES:
        raise ValueError(
            "The paper prompt needs at least 21 documents (20 neighbors + self)"
        )
    criterion = args.criterion or CRITERIA.get(args.dataset)
    if not criterion:
        raise ValueError(
            "Specify --criterion for your own corpus, e.g. 'Group by user intent.'"
        )
    identity = {
        "documents_hash": stable_hash(documents),
        "embeddings_sha256": sha256(embedding_path),
        "dataset": args.dataset,
        "criterion": criterion,
    }
    if args.frozen:
        frozen = load_npz(args.frozen)
        candidates = frozen["candidates"]
        order = frozen["input_order"]
        if candidates.shape != (len(documents), N_CANDIDATES):
            raise ValueError("Frozen candidate shape mismatch")
        if "text_sha256" in frozen:
            actual = np.array(
                [hashlib.sha256(row["text"].encode()).hexdigest() for row in documents]
            )
            if not np.array_equal(actual, frozen["text_sha256"]):
                raise ValueError("Text/order mismatch with frozen paper documents")
        validate_rankings(order, np.zeros(len(documents), dtype=np.int64), candidates)
        identity["frozen_candidates_sha256"] = sha256(args.frozen)
    else:
        candidates = nearest_candidates(embeddings, N_CANDIDATES)
        fingerprint = stable_hash(identity)
        order = np.array(
            [
                candidate_order(row, anchor, fingerprint)
                for anchor, row in enumerate(candidates)
            ],
            dtype=np.int64,
        )
    output = Path(args.output)
    write_npz(
        output,
        candidates=candidates,
        input_order=order,
        doc_ids=np.array([row["id"] for row in documents]),
    )
    write_json(
        output.with_suffix(".json"),
        {
            **identity,
            "n_documents": len(documents),
            "n_candidates": N_CANDIDATES,
            "prompt_version": PROMPT_VERSION,
            "candidate_geometry": "squared_euclidean_original_embeddings",
            "candidate_file_sha256": sha256(output),
            "frozen_order": bool(args.frozen),
        },
    )
    print(f"Prepared {len(documents)} anchors at {output}; no API calls")


def request_one(client, config, ordered_candidates):
    """Return the first valid reply, preserving the historical retry policy."""
    current_messages = list(config["messages"])
    limit = config["max_completion_tokens"]
    attempts = []
    for attempt in range(9):
        request = {
            "model": config["model"],
            "messages": current_messages,
            "response_format": config["response_format"],
            "max_completion_tokens": limit,
        }
        if config["reasoning_effort"] != "omit":
            request["reasoning_effort"] = config["reasoning_effort"]
        response = client.chat.completions.create(**request)
        choice = response.choices[0]
        text = choice.message.content or ""
        try:
            parsed = parse_response(text, ordered_candidates)
            error = None
        except (ValueError, TypeError) as parse_error:
            parsed = None
            error = str(parse_error)
        attempts.append(
            {
                "attempt": attempt,
                "finish_reason": choice.finish_reason,
                "max_completion_tokens": limit,
                "raw_response": text,
                "validation_error": error,
                "usage": response.usage.model_dump() if response.usage else None,
            }
        )
        if parsed is not None:
            return {"status": "valid", "parsed": parsed, "attempts": attempts}
        if config["retry_policy"] == "fixed2048":
            # Same prompt and limit, at most nine attempts; no voting.
            continue
        length_limited = choice.finish_reason == "length" or not text.strip()
        regular_retry = attempt < 2
        cap_retry = length_limited and limit < 8000
        if not regular_retry and not cap_retry:
            break
        if length_limited:
            limit = min(limit + 1000, 8000) if regular_retry else 8000
        else:
            current_messages += [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": f"The previous response was invalid: {error}. Return a complete replacement satisfying every constraint.",
                },
            ]
    return {"status": "failed", "parsed": None, "attempts": attempts}


def _cached_decision(path, identity, ordered_candidates, anchor):
    """Recheck cached decisions; a failed or corrupt cache never triggers a call."""
    record = read_json(path)
    if record["config_hash"] != identity:
        raise ValueError(f"Cache mismatch for document row {anchor}")
    if record["status"] != "valid":
        raise RuntimeError(
            f"Document row {anchor} exhausted retries; inspect {path}. Failed caches are not silently retried."
        )
    try:
        parsed = record["parsed"]
        ids = {
            int(index): f"C{position:03d}"
            for position, index in enumerate(ordered_candidates, 1)
        }
        text = json.dumps(
            {
                "ranking": [ids[index] for index in parsed["ranking_indices"]],
                "same_topic_cutoff": parsed["same_topic_cutoff"],
            }
        )
        return parse_response(text, ordered_candidates)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid cached decision for document row {anchor}: {path}"
        ) from error


def rank(args):
    """Obtain decisions with bounded in-flight prompts and resumable caches."""
    documents = read_documents(args.documents)
    prepared = load_npz(args.candidates)
    metadata = read_json(Path(args.candidates).with_suffix(".json"))
    if (
        stable_hash(documents) != metadata["documents_hash"]
        or sha256(args.candidates) != metadata["candidate_file_sha256"]
    ):
        raise ValueError(
            "Prepared candidates do not match the documents or have changed"
        )
    order = prepared["input_order"]
    validate_rankings(
        order, np.zeros(len(documents), dtype=np.int64), prepared["candidates"]
    )
    if order.shape != (len(documents), N_CANDIDATES):
        raise ValueError("Each document must have exactly 20 prepared candidates")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    output = Path(args.output)
    cache = output / "responses"
    cache.mkdir(parents=True, exist_ok=True)
    config_base = {
        "model": args.model,
        "reasoning_effort": args.reasoning,
        "retry_policy": args.retry_policy,
        "max_completion_tokens": 4000 if args.retry_policy == "ksc" else 2048,
        "prompt_version": PROMPT_VERSION,
        "documents_hash": stable_hash(documents),
        "candidates_sha256": sha256(args.candidates),
        "criterion": metadata["criterion"],
        "base_url": args.base_url or DEFAULT_API_URL,
    }
    _check_config(
        output / "config.json",
        config_base,
        "Run configuration changed; use a new output directory",
    )
    schema = response_format([f"C{index:03d}" for index in range(1, N_CANDIDATES + 1)])

    def request_config(anchor):
        return {
            **config_base,
            "messages": messages(
                documents, anchor, order[anchor], metadata["criterion"]
            ),
            "response_format": schema,
        }

    if args.dry_run:
        write_json(output / "example_request.json", request_config(0))
        print(
            f"Dry run: {len(documents)} logical requests; no API calls. Inspect {output / 'example_request.json'}"
        )
        return

    client = None
    client_lock = Lock()

    def run(anchor):
        nonlocal client
        config = request_config(anchor)
        identity = stable_hash(config)
        path = cache / f"{anchor:08d}.json"
        if path.exists():
            return _cached_decision(path, identity, order[anchor], anchor)
        with client_lock:
            if client is None:
                client = api_client(args.base_url)
        record = request_one(client, config, order[anchor])
        record.update(
            anchor=anchor,
            doc_id=documents[anchor]["id"],
            config_hash=identity,
            candidate_input_order=order[anchor].tolist(),
        )
        write_json(path, record)
        if record["status"] != "valid":
            raise RuntimeError(
                f"No valid reply for row {anchor}; attempts saved to {path}"
            )
        return record["parsed"]

    rankings = np.empty(order.shape, dtype=np.int64)
    cutoffs = np.empty(len(documents), dtype=np.int64)
    # Small windows bound queued futures as well as the large prompt strings.
    # A failure cannot leave the rest of the corpus queued for paid inference.
    window_size = 2 * args.workers
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(documents), window_size):
            anchors = range(start, min(start + window_size, len(documents)))
            for anchor, parsed in zip(anchors, pool.map(run, anchors)):
                rankings[anchor] = parsed["ranking_indices"]
                cutoffs[anchor] = parsed["same_topic_cutoff"]
    validate_rankings(rankings, cutoffs, prepared["candidates"])
    write_npz(
        output / "ranking_cutoff.npz",
        rankings=rankings,
        cutoffs=cutoffs,
        doc_ids=np.array([row["id"] for row in documents]),
    )
    print(
        f"Saved all {len(documents)} rankings and cutoffs to {output / 'ranking_cutoff.npz'}"
    )
