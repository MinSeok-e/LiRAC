"""CLI definitions and dispatch; numerical work lives in dedicated modules."""

from __future__ import annotations

import argparse

from .prompts import MODEL, REASONING_EFFORT


def positive_integer(value):
    """Reject invalid worker/batch counts before creating an output directory."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser():
    """Keep command names and defaults compatible with the original release."""
    parser = argparse.ArgumentParser(
        prog="lirac",
        description="KSC LiRAC: saved-decision reproduction and a fresh-data pipeline",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    reproduce = commands.add_parser(
        "reproduce",
        help="Rebuild graphs and rerun clustering using packaged paper decisions (no API)",
    )
    reproduce.add_argument(
        "--dataset",
        choices=["all", "bank77", "clinic", "goemo", "massive_D", "massive_I"],
        default="all",
    )
    reproduce.add_argument(
        "--suite",
        choices=["main", "ablation", "models", "budget", "all"],
        default="main",
    )
    reproduce.add_argument("--artifacts", help="Optional custom artifact directory")
    reproduce.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    reproduce.add_argument(
        "--verify",
        action="store_true",
        help="Fail if recomputed ACC/NMI differ from archived results",
    )
    reproduce.add_argument("--output", default="outputs/reproduction")

    embed = commands.add_parser(
        "embed", help="Generate text-embedding-3-small embeddings (paid API calls)"
    )
    embed.add_argument("--documents", required=True)
    embed.add_argument("--model", default="text-embedding-3-small")
    embed.add_argument("--batch-size", type=positive_integer, default=64)
    embed.add_argument("--base-url")
    embed.add_argument("--output", default="outputs/custom/embeddings.npz")

    prepare = commands.add_parser(
        "prepare",
        help="Find 20 neighbors and create label-free shuffled candidate lists (offline)",
    )
    prepare.add_argument("--documents", required=True)
    prepare.add_argument("--embeddings", required=True)
    prepare.add_argument("--dataset", default="custom")
    prepare.add_argument(
        "--criterion",
        help="Natural-language clustering criterion, without gold category labels",
    )
    prepare.add_argument(
        "--frozen",
        help="Optional original inputs.npz to preserve paper candidate IDs and input order",
    )
    prepare.add_argument("--output", default="outputs/custom/candidates.npz")

    rank = commands.add_parser(
        "rank",
        help="Obtain and cache one ranking/cutoff per document (paid API calls unless --dry-run)",
    )
    rank.add_argument("--documents", required=True)
    rank.add_argument("--candidates", required=True)
    rank.add_argument("--model", default=MODEL)
    rank.add_argument(
        "--reasoning",
        default=REASONING_EFFORT,
        help="API reasoning_effort; use omit for a compatible non-reasoning model",
    )
    rank.add_argument("--retry-policy", choices=["ksc", "fixed2048"], default="ksc")
    rank.add_argument("--workers", type=positive_integer, default=4)
    rank.add_argument("--base-url")
    rank.add_argument("--dry-run", action="store_true")
    rank.add_argument("--output", default="outputs/custom/llm")

    cluster = commands.add_parser(
        "cluster",
        help="Build a sigmoid graph and run spectral clustering from saved rankings (offline)",
    )
    cluster.add_argument("--rankings", required=True)
    cluster.add_argument("--clusters", type=positive_integer, required=True)
    cluster.add_argument("--seed", type=int, default=0)
    cluster.add_argument(
        "--labels",
        help="Optional .npy gold-label vector, used only AFTER clustering for evaluation",
    )
    cluster.add_argument("--output", default="outputs/custom/clustering")
    return parser


def main(argv=None):
    """Dispatch lazily so --help does not load scientific packages or API SDKs."""
    args = build_parser().parse_args(argv)
    if args.command == "reproduce":
        from .reproduce import reproduce

        reproduce(args)
    elif args.command == "cluster":
        from .clustering import cluster

        cluster(args)
    else:
        from . import pipeline

        getattr(pipeline, args.command)(args)
