"""Replay the KSC experiments from saved LLM decisions, without API calls.

The orchestration follows four steps: load and verify artifacts, build one graph
per condition, evaluate solver repeats, and summarize the results.
"""

from __future__ import annotations

import csv
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

from .core import (
    build_graph,
    candidate_metrics,
    environment,
    evaluate,
    spectral_cluster,
    validate_rankings,
)
from .io import load_npz, read_json, sha256, write_json, write_npz

ASSETS = Path(__file__).parent / "assets" / "ksc"
DATASETS = ("bank77", "clinic", "goemo", "massive_D", "massive_I")
METRICS = ("ACC", "NMI", "ARI")
DISPLAY = {
    "bank77": "BANK77",
    "clinic": "CLINC",
    "goemo": "GoEmo",
    "massive_D": "Massive-D",
    "massive_I": "Massive-I",
}
METHODS = {
    "spectral": "Spectral (union cosine)",
    "gpt5mini": "LiRAC (GPT-5-mini)",
    "fixed_cutoff": "w/o cutoff",
    "embedding_order": "w/o cutoff & listwise ranking",
    "gemini": "LiRAC (Gemini-3.1-Flash-Lite)",
    "qwen9b": "LiRAC (Qwen3.5-9B, non-thinking)",
    "qwen35b": "LiRAC (Qwen3.5-35B-A3B-FP8, non-thinking)",
}


class Scenario(NamedTuple):
    """One graph; sampling_seed=-1 denotes a condition without random sampling."""

    method: str
    sampling_seed: int
    anchor_percent: int


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_artifacts(root, manifest):
    """Validate all frozen inputs before evaluating any condition."""
    for relative, digest in manifest["files"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Frozen artifact checksum mismatch: {relative}")


def scenarios(suite):
    """Enumerate distinct graphs, sharing conditions present in several suites."""
    items = []
    if suite in ("main", "all", "budget"):
        items += [Scenario("spectral", -1, 0), Scenario("gpt5mini", -1, 100)]
    if suite in ("ablation", "all"):
        items += [
            Scenario(method, -1, 100)
            for method in ("gpt5mini", "fixed_cutoff", "embedding_order")
        ]
    if suite in ("models", "all"):
        items += [
            Scenario(method, -1, 100)
            for method in ("gpt5mini", "gemini", "qwen9b", "qwen35b")
        ]
    if suite in ("budget", "all"):
        items += [
            Scenario(f"budget_{percent}", seed, percent)
            for percent in (10, 30, 50)
            for seed in range(5)
        ]
    if not items:
        raise ValueError(f"Unknown experiment suite: {suite}")
    return list(dict.fromkeys(items))


def render_table(rows, datasets, path):
    """Render the paper's method rows and grouped dataset/metric columns."""
    methods = list(dict.fromkeys(row["method"] for row in rows))
    by_method = {
        method: [row for row in rows if row["method"] == method] for method in methods
    }
    lookup = {(row["method"], row["dataset"]): row for row in rows}
    lines = ["<table>", '<tr><th rowspan="2">Method</th>']
    lines += [f'<th colspan="2">{DISPLAY[dataset]}</th>' for dataset in datasets]
    lines += [
        '<th rowspan="2">Mean ACC</th><th rowspan="2">Mean NMI</th></tr>',
        "<tr>" + "<th>ACC</th><th>NMI</th>" * len(datasets) + "</tr>",
    ]
    for method in methods:
        name = METHODS.get(
            method, f"LiRAC ({method.replace('budget_', '')}% random anchors)"
        )
        lines.append(f"<tr><td>{html.escape(name)}</td>")
        for dataset in datasets:
            row = lookup[method, dataset]
            lines += [f"<td>{row[metric]:.2f}</td>" for metric in ("ACC", "NMI")]
        group = by_method[method]
        lines += [
            f"<td>{np.mean([row[metric] for row in group]):.2f}</td>"
            for metric in ("ACC", "NMI")
        ]
        lines.append("</tr>")
    lines.append("</table>\n")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def _scenario_graph(scenario, inputs, baseline, decisions):
    """Build one condition; label-dependent diagnostics happen separately."""
    if scenario.method == "spectral":
        return baseline, None
    n_documents = len(inputs["candidates"])
    if scenario.method.startswith("budget_"):
        order = np.random.RandomState(scenario.sampling_seed).permutation(n_documents)
        anchors = order[: n_documents * scenario.anchor_percent // 100]
        main = decisions["gpt5mini"]
        graph = build_graph(
            main["rankings"], main["cutoffs"], anchors=anchors, baseline=baseline
        )
        return graph, None
    is_ablation = scenario.method in ("fixed_cutoff", "embedding_order")
    selected = decisions["gpt5mini" if is_ablation else scenario.method]
    rankings = (
        inputs["candidates"]
        if scenario.method == "embedding_order"
        else selected["rankings"]
    )
    cutoffs = (
        np.full(n_documents, 10, dtype=np.int64) if is_ablation else selected["cutoffs"]
    )
    validate_rankings(rankings, cutoffs, inputs["candidates"])
    return build_graph(rankings, cutoffs), (rankings, cutoffs)


def _evaluate_graph(graph, k, seeds, labels, reference_partitions, run_dir):
    """Save a graph and evaluate every requested solver seed on that graph."""
    run_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(run_dir / "graph.npz", graph)
    metrics, partitions, audits = [], [], []
    for seed in seeds:
        predicted, audit = spectral_cluster(graph, k, seed)
        score = evaluate(labels, predicted)
        score["reference_partition_ARI"] = (
            float(adjusted_rand_score(reference_partitions[seed], predicted))
            if reference_partitions is not None
            else None
        )
        metrics.append(score)
        partitions.append(predicted)
        audits.append(audit)
    write_npz(run_dir / "partitions.npz", predictions=np.array(partitions), seeds=seeds)
    write_json(run_dir / "solver_audit.json", audits)
    trial = {
        metric: float(np.mean([score[metric] for score in metrics]))
        for metric in METRICS
    }
    return metrics, trial


def _dataset_summary(dataset, grouped_trials, expected, n_seeds):
    """Average solver trials over sampling repeats and compare references."""
    summaries, mismatches = [], []
    for method, trials in grouped_trials.items():
        row = {
            "dataset": dataset,
            "method": method,
            "sampling_repeats": len(trials),
            "spectral_repeats": n_seeds,
        }
        for metric in METRICS:
            values = [trial[metric] for trial in trials]
            row[metric] = float(np.mean(values))
            row[f"{metric}_sampling_sd"] = (
                float(np.std(values, ddof=1)) if len(trials) > 1 else 0.0
            )
        reference = expected[method][dataset]
        row["ACC_reference_delta"] = row["ACC"] - reference["ACC"]
        row["NMI_reference_delta"] = row["NMI"] - reference["NMI"]
        row["matches_reference"] = (
            abs(row["ACC_reference_delta"]) < 1e-8
            and abs(row["NMI_reference_delta"]) < 1e-8
        )
        if not row["matches_reference"]:
            mismatches.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "delta_ACC": row["ACC_reference_delta"],
                    "delta_NMI": row["NMI_reference_delta"],
                }
            )
        summaries.append(row)
    return summaries, mismatches


def _macro_results(summaries):
    results = []
    for method in dict.fromkeys(row["method"] for row in summaries):
        group = [row for row in summaries if row["method"] == method]
        results.append(
            {
                "method": method,
                "datasets": len(group),
                **{
                    metric: float(np.mean([row[metric] for row in group]))
                    for metric in METRICS
                },
            }
        )
    return results


def reproduce(args):
    """Run verified inputs through graph construction, clustering, and reporting."""
    seeds = list(args.seeds)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(seed < 0 or seed > 9 for seed in seeds)
    ):
        raise ValueError("KSC solver seeds must be distinct values from 0 through 9")
    if args.verify and seeds != list(range(10)):
        raise ValueError(
            "Use all ten solver seeds for --verify against paper aggregates"
        )
    conditions = scenarios(args.suite)
    root = Path(args.artifacts) if args.artifacts else ASSETS
    manifest = read_json(root / "manifest.json")
    check_artifacts(root, manifest)
    expected = read_json(root / "expected.json")
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    per_seed, summaries, selections, mismatches = [], [], [], []

    for dataset in datasets:
        folder = root / dataset
        inputs = load_npz(folder / "inputs.npz")
        k = manifest["datasets"][dataset]["n_clusters"]
        baseline = sparse.load_npz(folder / "baseline_cosine.npz").tocsr()
        reference_partitions = load_npz(folder / "reference_partitions.npz")["gpt5mini"]
        # Load each model's decisions once, even when several conditions reuse it.
        decisions = {"gpt5mini": load_npz(folder / "gpt5mini.npz")}
        for condition in conditions:
            method = condition.method
            if method in ("gemini", "qwen9b", "qwen35b") and method not in decisions:
                decisions[method] = load_npz(folder / f"{method}.npz")
        grouped_trials = defaultdict(list)

        for condition in conditions:
            method, sampling_seed, _ = condition
            graph, selection = _scenario_graph(condition, inputs, baseline, decisions)
            if selection is not None:
                selections.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        **candidate_metrics(inputs["labels"], *selection),
                    }
                )
            run_dir = output / dataset / method / f"sample_{sampling_seed}"
            reference = reference_partitions if method == "gpt5mini" else None
            metrics, trial = _evaluate_graph(
                graph, k, seeds, inputs["labels"], reference, run_dir
            )
            for seed, score in zip(seeds, metrics):
                per_seed.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "sampling_seed": sampling_seed,
                        "spectral_seed": seed,
                        **score,
                    }
                )
            grouped_trials[method].append(trial)
            print(
                f"{dataset:10s} {method:16s} sample={sampling_seed:2d} ACC={trial['ACC']:.2f} NMI={trial['NMI']:.2f}",
                flush=True,
            )

        dataset_rows, dataset_mismatches = _dataset_summary(
            dataset, grouped_trials, expected, len(seeds)
        )
        summaries.extend(dataset_rows)
        mismatches.extend(dataset_mismatches)

    macro = _macro_results(summaries)
    csv_write(output / "per_seed.csv", per_seed)
    csv_write(output / "dataset_results.csv", summaries)
    csv_write(output / "macro_results.csv", macro)
    csv_write(output / "selection_quality.csv", selections)
    render_table(summaries, datasets, output / "table.html")
    result = {
        "status": "complete",
        "suite": args.suite,
        "datasets": list(datasets),
        "environment": environment(),
        "manifest_sha256": sha256(root / "manifest.json"),
        "api_calls": 0,
        "spectral_fits": len(per_seed),
        "metrics_unit": "percent",
        "macro": macro,
        "reference_mismatches": mismatches,
    }
    write_json(output / "summary.json", result)
    print(json.dumps(macro, indent=2), flush=True)
    if args.verify and mismatches:
        raise RuntimeError(
            "Reference mismatches recorded in summary.json; no values were replaced with paper numbers"
        )
