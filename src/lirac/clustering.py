"""Cluster a saved ranking/cutoff file and write portable assignments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .core import build_graph, environment, evaluate, spectral_cluster
from .io import load_npz, write_json


def cluster(args):
    """Build the graph, cluster without labels, then optionally evaluate."""
    decisions = load_npz(args.rankings)
    graph = build_graph(decisions["rankings"], decisions["cutoffs"])
    predicted, audit = spectral_cluster(graph, args.clusters, args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output / "graph.npz", graph)
    np.save(output / "clusters.npy", predicted)
    document_ids = decisions.get("doc_ids", np.arange(len(predicted)).astype(str))
    if document_ids.shape != (len(predicted),):
        raise ValueError("Document ID count does not match the ranking rows")
    with (output / "assignments.jsonl").open("w", encoding="utf-8") as stream:
        for document_id, cluster_id in zip(document_ids, predicted):
            stream.write(
                json.dumps(
                    {"id": str(document_id), "cluster": int(cluster_id)},
                    ensure_ascii=False,
                )
                + "\n"
            )
    report = {
        "n_documents": len(predicted),
        "n_clusters": args.clusters,
        "environment": environment(),
        "solver": audit,
    }
    if args.labels:
        # Evaluation labels are loaded only after the assignments are complete.
        report["metrics_percent"] = evaluate(
            np.load(args.labels, allow_pickle=False), predicted
        )
    write_json(output / "result.json", report)
    print(json.dumps(report, indent=2))
