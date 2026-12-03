"""Command-line interface. The reproduce and cluster commands are offline."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="lirac", description="KSC LiRAC: saved-decision reproduction and a fresh-data pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    replay = sub.add_parser("reproduce", help="Rebuild graphs and rerun clustering using packaged paper decisions (no API)")
    replay.add_argument("--dataset", choices=["all", "bank77", "clinic", "goemo", "massive_D", "massive_I"], default="all")
    replay.add_argument("--suite", choices=["main", "ablation", "models", "budget", "all"], default="main")
    replay.add_argument("--artifacts", help="Optional custom artifact directory")
    replay.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    replay.add_argument("--verify", action="store_true", help="Fail if recomputed ACC/NMI differ from archived results")
    replay.add_argument("--output", default="outputs/reproduction")
    embed = sub.add_parser("embed", help="Generate text-embedding-3-small embeddings (paid API calls)")
    embed.add_argument("--documents", required=True)
    embed.add_argument("--model", default="text-embedding-3-small")
    embed.add_argument("--batch-size", type=int, default=64)
    embed.add_argument("--base-url")
    embed.add_argument("--output", default="outputs/custom/embeddings.npz")
    prepare = sub.add_parser("prepare", help="Find 20 neighbors and create label-free shuffled candidate lists (offline)")
    prepare.add_argument("--documents", required=True)
    prepare.add_argument("--embeddings", required=True)
    prepare.add_argument("--dataset", default="custom")
    prepare.add_argument("--criterion", help="Natural-language clustering criterion, without gold category labels")
    prepare.add_argument("--frozen", help="Optional original inputs.npz to preserve paper candidate IDs and input order")
    prepare.add_argument("--output", default="outputs/custom/candidates.npz")
    rank = sub.add_parser("rank", help="Obtain and cache one ranking/cutoff per document (paid API calls unless --dry-run)")
    rank.add_argument("--documents", required=True)
    rank.add_argument("--candidates", required=True)
    rank.add_argument("--model", default="gpt-5-mini-2025-08-07")
    rank.add_argument("--reasoning", default="medium", help="API reasoning_effort; use omit for a compatible non-reasoning model")
    rank.add_argument("--retry-policy", choices=["ksc", "fixed2048"], default="ksc")
    rank.add_argument("--workers", type=int, default=4)
    rank.add_argument("--base-url")
    rank.add_argument("--dry-run", action="store_true")
    rank.add_argument("--output", default="outputs/custom/llm")
    cluster = sub.add_parser("cluster", help="Build a sigmoid graph and run spectral clustering from saved rankings (offline)")
    cluster.add_argument("--rankings", required=True)
    cluster.add_argument("--clusters", type=int, required=True)
    cluster.add_argument("--seed", type=int, default=0)
    cluster.add_argument("--labels", help="Optional .npy gold-label vector, used only AFTER clustering for evaluation")
    cluster.add_argument("--output", default="outputs/custom/clustering")
    args = parser.parse_args()
    if args.command == "reproduce":
        from .reproduce import reproduce
        reproduce(args)
    elif args.command in ("embed", "prepare", "rank"):
        from . import pipeline
        if getattr(args, "workers", 1) < 1 or getattr(args, "batch_size", 1) < 1:
            parser.error("workers and batch-size must be positive")
        getattr(pipeline, args.command)(args)
    else:
        import numpy as np
        from scipy import sparse
        from .core import build_graph, environment, evaluate, spectral_cluster
        from .io import load_npz, write_json
        a = load_npz(args.rankings)
        w = build_graph(a["rankings"], a["cutoffs"])
        predicted, audit = spectral_cluster(w, args.clusters, args.seed)
        out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(out / "graph.npz", w)
        np.save(out / "clusters.npy", predicted)
        ids = a.get("doc_ids", np.arange(len(predicted)).astype(str))
        with (out / "assignments.jsonl").open("w", encoding="utf-8") as f:
            for key, c in zip(ids, predicted):
                f.write(json.dumps({"id": str(key), "cluster": int(c)}, ensure_ascii=False) + "\n")
        report = {"n_documents": len(predicted), "n_clusters": args.clusters, "environment": environment(), "solver": audit}
        if args.labels:
            report["metrics_percent"] = evaluate(np.load(args.labels, allow_pickle=False), predicted)
        write_json(out / "result.json", report)
        print(json.dumps(report, indent=2))
