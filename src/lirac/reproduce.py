"""Recompute paper graphs and cluster assignments from frozen LLM decisions."""
from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

from .core import build_graph, candidate_metrics, environment, evaluate, spectral_cluster, validate_rankings
from .io import load_npz, read_json, sha256, write_json

ASSETS = Path(__file__).parent / "assets" / "ksc"
DATASETS = ("bank77", "clinic", "goemo", "massive_D", "massive_I")
DISPLAY = {"bank77": "BANK77", "clinic": "CLINC", "goemo": "GoEmo", "massive_D": "Massive-D", "massive_I": "Massive-I"}
METHODS = {"spectral": "Spectral (union cosine)", "gpt5mini": "LiRAC (GPT-5-mini)",
    "fixed_cutoff": "w/o cutoff", "embedding_order": "w/o cutoff & listwise ranking",
    "gemini": "LiRAC (Gemini-3.1-Flash-Lite)", "qwen9b": "LiRAC (Qwen3.5-9B, non-thinking)",
    "qwen35b": "LiRAC (Qwen3.5-35B-A3B-FP8, non-thinking)"}


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_artifacts(root, manifest):
    for relative, digest in manifest["files"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Frozen artifact checksum mismatch: {relative}")


def scenarios(suite):
    items = []
    if suite in ("main", "all"):
        items += [("spectral", -1, 0), ("gpt5mini", -1, 100)]
    if suite in ("ablation", "all"):
        items += [(x, -1, 100) for x in ("gpt5mini", "fixed_cutoff", "embedding_order")]
    if suite in ("models", "all"):
        items += [(x, -1, 100) for x in ("gpt5mini", "gemini", "qwen9b", "qwen35b")]
    if suite in ("budget", "all"):
        items += [("spectral", -1, 0), ("gpt5mini", -1, 100)]
        items += [(f"budget_{pct}", s, pct) for pct in (10, 30, 50) for s in range(5)]
    return list(dict.fromkeys(items))


def render_table(rows, datasets, path):
    import html
    methods = list(dict.fromkeys(r["method"] for r in rows))
    out = ["<table>", '<tr><th rowspan="2">Method</th>']
    out += [f'<th colspan="2">{DISPLAY[d]}</th>' for d in datasets]
    out += ['<th rowspan="2">Mean ACC</th><th rowspan="2">Mean NMI</th></tr>',
            '<tr>' + '<th>ACC</th><th>NMI</th>' * len(datasets) + '</tr>']
    for method in methods:
        name = METHODS.get(method, f"LiRAC ({method.replace('budget_', '')}% random anchors)")
        out.append(f"<tr><td>{html.escape(name)}</td>")
        group = [r for r in rows if r["method"] == method]
        for d in datasets:
            row = next(r for r in group if r["dataset"] == d)
            out += [f'<td>{row[m]:.2f}</td>' for m in ("ACC", "NMI")]
        out += [f'<td>{np.mean([r[m] for r in group]):.2f}</td>' for m in ("ACC", "NMI")]
        out.append("</tr>")
    out.append("</table>\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def reproduce(args):
    root = Path(args.artifacts) if args.artifacts else ASSETS
    manifest = read_json(root / "manifest.json")
    check_artifacts(root, manifest)
    expected = read_json(root / "expected.json")
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds
    if len(set(seeds)) != len(seeds) or any(s < 0 or s > 9 for s in seeds):
        raise ValueError("KSC solver seeds must be distinct values from 0 through 9")
    if args.verify and seeds != list(range(10)):
        raise ValueError("Use all ten solver seeds for --verify against paper aggregates")
    per_seed, summaries, selections, mismatches = [], [], [], []
    for d in datasets:
        folder = root / d
        inputs = load_npz(folder / "inputs.npz")
        n, k = manifest["datasets"][d]["n_documents"], manifest["datasets"][d]["n_clusters"]
        base = sparse.load_npz(folder / "baseline_cosine.npz").tocsr()
        gpt = load_npz(folder / "gpt5mini.npz")
        predictions_ref = load_npz(folder / "reference_partitions.npz")["gpt5mini"]
        grouped = defaultdict(list)
        for method, sampling_seed, pct in scenarios(args.suite):
            if method == "spectral":
                w = base
            elif method.startswith("budget_"):
                order = np.random.RandomState(sampling_seed).permutation(n)
                anchors = order[:n * pct // 100]
                w = build_graph(gpt["rankings"], gpt["cutoffs"], anchors=anchors, baseline=base)
            else:
                a = gpt if method in ("fixed_cutoff", "embedding_order") else load_npz(folder / f"{method}.npz")
                ranks = inputs["candidates"] if method == "embedding_order" else a["rankings"]
                cuts = np.full(n, 10, dtype=np.int64) if method in ("fixed_cutoff", "embedding_order") else a["cutoffs"]
                validate_rankings(ranks, cuts, inputs["candidates"])
                w = build_graph(ranks, cuts)
                selections.append({"dataset": d, "method": method, **candidate_metrics(inputs["labels"], ranks, cuts)})
            run_dir = output / d / method / f"sample_{sampling_seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            sparse.save_npz(run_dir / "graph.npz", w)
            metrics, partitions, audits = [], [], []
            for seed in seeds:
                predicted, audit = spectral_cluster(w, k, seed)
                score = evaluate(inputs["labels"], predicted)
                score["reference_partition_ARI"] = float(adjusted_rand_score(predictions_ref[seed], predicted)) if method == "gpt5mini" else None
                per_seed.append({"dataset": d, "method": method, "sampling_seed": sampling_seed, "spectral_seed": seed, **score})
                metrics.append(score); partitions.append(predicted); audits.append(audit)
            np.savez_compressed(run_dir / "partitions.npz", predictions=np.array(partitions), seeds=seeds)
            write_json(run_dir / "solver_audit.json", audits)
            trial = {m: float(np.mean([x[m] for x in metrics])) for m in ("ACC", "NMI", "ARI")}
            grouped[method].append(trial)
            print(f"{d:10s} {method:16s} sample={sampling_seed:2d} ACC={trial['ACC']:.2f} NMI={trial['NMI']:.2f}", flush=True)
        for method, trials in grouped.items():
            row = {"dataset": d, "method": method, "sampling_repeats": len(trials), "spectral_repeats": len(seeds)}
            for metric in ("ACC", "NMI", "ARI"):
                row[metric] = float(np.mean([x[metric] for x in trials]))
                row[f"{metric}_sampling_sd"] = float(np.std([x[metric] for x in trials], ddof=1)) if len(trials) > 1 else 0.0
            reference = expected[method][d]
            row["ACC_reference_delta"] = row["ACC"] - reference["ACC"]
            row["NMI_reference_delta"] = row["NMI"] - reference["NMI"]
            row["matches_reference"] = abs(row["ACC_reference_delta"]) < 1e-8 and abs(row["NMI_reference_delta"]) < 1e-8
            if not row["matches_reference"]:
                mismatches.append({"dataset": d, "method": method, "delta_ACC": row["ACC_reference_delta"], "delta_NMI": row["NMI_reference_delta"]})
            summaries.append(row)
    macro = []
    for method in dict.fromkeys(r["method"] for r in summaries):
        group = [r for r in summaries if r["method"] == method]
        macro.append({"method": method, "datasets": len(group), **{m: float(np.mean([r[m] for r in group])) for m in ("ACC", "NMI", "ARI")}})
    csv_write(output / "per_seed.csv", per_seed)
    csv_write(output / "dataset_results.csv", summaries)
    csv_write(output / "macro_results.csv", macro)
    csv_write(output / "selection_quality.csv", selections)
    render_table(summaries, datasets, output / "table.html")
    result = {"status": "complete", "suite": args.suite, "datasets": list(datasets), "environment": environment(),
        "manifest_sha256": sha256(root / "manifest.json"), "api_calls": 0,
        "spectral_fits": len(per_seed), "metrics_unit": "percent", "macro": macro, "reference_mismatches": mismatches}
    write_json(output / "summary.json", result)
    print(json.dumps(macro, indent=2), flush=True)
    if args.verify and mismatches:
        raise RuntimeError("Reference mismatches recorded in summary.json; no values were replaced with paper numbers")
