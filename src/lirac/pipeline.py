"""Fresh text -> embeddings -> candidate lists -> cached LLM decisions."""
from __future__ import annotations
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .core import nearest_candidates, validate_rankings
from .io import load_npz, read_documents, read_json, sha256, stable_hash, write_json
from .prompts import CRITERIA, MODEL, PROMPT_VERSION, candidate_order, messages, parse_response, response_format


def api_client(base_url=None):
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError('Install API support with: pip install -e ".[api]"') from e
    # API key is read only by the SDK from OPENAI_API_KEY; never saved to artifacts.
    return OpenAI(base_url=base_url, timeout=120.0, max_retries=3)


def embed(args):
    docs = read_documents(args.documents)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.parent / (out.stem + "_batches")
    cache.mkdir(exist_ok=True)
    config = {"model": args.model, "documents_hash": stable_hash(docs), "batch_size": args.batch_size,
              "base_url": args.base_url or "https://api.openai.com/v1"}
    identity = stable_hash(config)
    manifest = cache / "config.json"
    if manifest.exists() and read_json(manifest) != config:
        raise ValueError("Embedding cache settings changed; choose a new output path")
    write_json(manifest, config)
    client, batches = None, []
    for start in range(0, len(docs), args.batch_size):
        path = cache / f"{start:08d}.npz"
        if path.exists():
            values = load_npz(path)["embeddings"]
        else:
            if client is None:
                client = api_client(args.base_url)
            response = client.embeddings.create(model=args.model,
                input=[r["text"] for r in docs[start:start + args.batch_size]], encoding_format="float")
            ordered = sorted(response.data, key=lambda r: r.index)
            if [r.index for r in ordered] != list(range(min(args.batch_size, len(docs)-start))):
                raise ValueError("Incomplete embedding API response")
            values = np.array([r.embedding for r in ordered], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite embedding response")
            np.savez_compressed(path, embeddings=values)
        batches.append(values)
    e = np.concatenate(batches)
    if len(e) != len(docs):
        raise ValueError("Embedding count mismatch")
    np.savez_compressed(out, embeddings=e, documents_hash=np.array(config["documents_hash"]), doc_ids=np.array([d["id"] for d in docs]))
    write_json(out.with_suffix(".json"), {**config, "identity": identity, "n_documents": len(docs), "dimension": e.shape[1]})
    print(f"Saved {len(e)} document embeddings to {out}")


def prepare(args):
    import hashlib
    docs = read_documents(args.documents)
    path = Path(args.embeddings)
    if path.suffix == ".npy":
        e = np.load(path, allow_pickle=False)
    else:
        saved = load_npz(path)
        e = saved["embeddings"]
        if "documents_hash" in saved and str(saved["documents_hash"]) != stable_hash(docs):
            raise ValueError("Documents/order differ from the embedding input")
    if e.ndim != 2 or len(e) != len(docs) or not np.isfinite(e).all():
        raise ValueError("Embeddings must have one finite row per input document")
    if len(e) < 21:
        raise ValueError("The paper prompt needs at least 21 documents (20 neighbors + self)")
    criterion = args.criterion or CRITERIA.get(args.dataset)
    if not criterion:
        raise ValueError("Specify --criterion for your own corpus, e.g. 'Group by user intent.'")
    identity = {"documents_hash": stable_hash(docs), "embeddings_sha256": sha256(path), "dataset": args.dataset, "criterion": criterion}
    if args.frozen:
        frozen = load_npz(args.frozen)
        candidates, order = frozen["candidates"], frozen["input_order"]
        if candidates.shape != (len(e), 20):
            raise ValueError("Frozen candidate shape mismatch")
        if "text_sha256" in frozen:
            actual = np.array([hashlib.sha256(d["text"].encode()).hexdigest() for d in docs])
            if not np.array_equal(actual, frozen["text_sha256"]):
                raise ValueError("Text/order mismatch with frozen paper documents")
        validate_rankings(order, np.zeros(len(e), dtype=np.int64), candidates)
        identity["frozen_candidates_sha256"] = sha256(args.frozen)
    else:
        candidates = nearest_candidates(e, 20)
        fingerprint = stable_hash(identity)
        order = np.array([candidate_order(row, i, fingerprint) for i, row in enumerate(candidates)], dtype=np.int64)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, candidates=candidates, input_order=order, doc_ids=np.array([d["id"] for d in docs]))
    write_json(out.with_suffix(".json"), {**identity, "n_documents": len(docs), "n_candidates": 20,
        "prompt_version": PROMPT_VERSION, "candidate_geometry": "squared_euclidean_original_embeddings",
        "candidate_file_sha256": sha256(out), "frozen_order": bool(args.frozen)})
    print(f"Prepared {len(docs)} anchors at {out}; no API calls")


def request_one(client, config, ordered_candidates):
    """First valid reply wins. KSC retry policy is preserved as an explicit option."""
    current = list(config["messages"])
    policy = config["retry_policy"]
    cap = config["max_completion_tokens"]
    limit = cap
    attempts = []
    for attempt in range(9):
        kwargs = {"model": config["model"], "messages": current,
                  "response_format": config["response_format"], "max_completion_tokens": limit}
        if config["reasoning_effort"] != "omit":
            kwargs["reasoning_effort"] = config["reasoning_effort"]
        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        text = choice.message.content or ""
        try:
            parsed = parse_response(text, ordered_candidates)
            error = None
        except (ValueError, TypeError) as e:
            parsed, error = None, str(e)
        attempts.append({"attempt": attempt, "finish_reason": choice.finish_reason,
            "max_completion_tokens": limit, "raw_response": text, "validation_error": error,
            "usage": response.usage.model_dump() if response.usage else None})
        if parsed is not None:
            return {"status": "valid", "parsed": parsed, "attempts": attempts}
        if policy == "fixed2048":
            # Same prompt and same limit; at most nine attempts. No voting.
            continue
        length_limited = choice.finish_reason == "length" or not text.strip()
        regular_retry = attempt < 2
        cap_retry = length_limited and limit < 8000
        if not regular_retry and not cap_retry:
            break
        if length_limited:
            limit = min(limit + 1000, 8000) if regular_retry else 8000
        else:
            current += [{"role": "assistant", "content": text}, {"role": "user", "content":
                f"The previous response was invalid: {error}. Return a complete replacement satisfying every constraint."}]
    return {"status": "failed", "parsed": None, "attempts": attempts}


def rank(args):
    docs = read_documents(args.documents)
    prepared = load_npz(args.candidates)
    meta = read_json(Path(args.candidates).with_suffix(".json"))
    if stable_hash(docs) != meta["documents_hash"] or sha256(args.candidates) != meta["candidate_file_sha256"]:
        raise ValueError("Prepared candidates do not match the documents or have changed")
    order = prepared["input_order"]
    validate_rankings(order, np.zeros(len(docs), dtype=np.int64), prepared["candidates"])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "responses"
    cache.mkdir(exist_ok=True)
    config_base = {"model": args.model, "reasoning_effort": args.reasoning,
        "retry_policy": args.retry_policy, "max_completion_tokens": 4000 if args.retry_policy == "ksc" else 2048,
        "prompt_version": PROMPT_VERSION, "documents_hash": stable_hash(docs),
        "candidates_sha256": sha256(args.candidates), "criterion": meta["criterion"],
        "base_url": args.base_url or "https://api.openai.com/v1"}
    config_path = out / "config.json"
    if config_path.exists() and read_json(config_path) != config_base:
        raise ValueError("Run configuration changed; use a new output directory")
    write_json(config_path, config_base)
    configs = []
    for i, row in enumerate(order):
        configs.append({**config_base, "messages": messages(docs, i, row, meta["criterion"]),
                        "response_format": response_format([f"C{j:03d}" for j in range(1,21)])})
    if args.dry_run:
        write_json(out / "example_request.json", configs[0])
        print(f"Dry run: {len(docs)} logical requests; no API calls. Inspect {out / 'example_request.json'}")
        return
    client = api_client(args.base_url)

    def run(i):
        cfg = configs[i]; identity = stable_hash(cfg); path = cache / f"{i:08d}.json"
        if path.exists():
            record = read_json(path)
            if record["config_hash"] != identity:
                raise ValueError(f"Cache mismatch for document row {i}")
            if record["status"] == "valid":
                # Validate cached decisions again rather than silently accepting corruption.
                parsed = record["parsed"]
                ids = {int(j): f"C{k:03d}" for k,j in enumerate(order[i],1)}
                parse_response(json.dumps({"ranking":[ids[j] for j in parsed["ranking_indices"]],
                    "same_topic_cutoff":parsed["same_topic_cutoff"]}),order[i])
                return parsed
            raise RuntimeError(f"Document row {i} exhausted retries; inspect {path}. Failed caches are not silently retried.")
        record = request_one(client, cfg, order[i])
        record.update(anchor=i, doc_id=docs[i]["id"], config_hash=identity, candidate_input_order=order[i].tolist())
        write_json(path, record)
        if record["status"] != "valid":
            raise RuntimeError(f"No valid reply for row {i}; attempts saved to {path}")
        return record["parsed"]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        parsed = list(pool.map(run, range(len(docs))))
    ranks = np.array([p["ranking_indices"] for p in parsed], dtype=np.int64)
    cuts = np.array([p["same_topic_cutoff"] for p in parsed], dtype=np.int64)
    validate_rankings(ranks, cuts, prepared["candidates"])
    np.savez_compressed(out / "ranking_cutoff.npz", rankings=ranks, cutoffs=cuts, doc_ids=np.array([d["id"] for d in docs]))
    print(f"Saved all {len(docs)} rankings and cutoffs to {out / 'ranking_cutoff.npz'}")
