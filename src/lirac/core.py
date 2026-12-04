"""LiRAC's numerical steps: retrieval, graph construction, and clustering.

Gold labels enter only the two evaluation functions. Graph construction and
spectral clustering operate entirely on embeddings or saved LLM decisions.
"""

from __future__ import annotations

import importlib
import math
import platform
import warnings
from unittest.mock import patch

import numpy as np
import scipy
import sklearn
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits


def validate_rankings(rankings, cutoffs, candidates=None):
    """Check row-index permutations and integer cutoffs before building edges."""
    rankings = np.asarray(rankings)
    cutoffs = np.asarray(cutoffs)
    if rankings.ndim != 2 or not np.issubdtype(rankings.dtype, np.integer):
        raise ValueError(
            "rankings must be an N x M integer array of document row indices"
        )
    n_documents, n_candidates = rankings.shape
    if not 0 < n_candidates < n_documents:
        raise ValueError("Each document needs between 1 and N-1 candidates")
    if cutoffs.shape != (n_documents,) or not np.issubdtype(cutoffs.dtype, np.integer):
        raise ValueError("cutoffs must be an integer vector of length N")
    if np.any((rankings < 0) | (rankings >= n_documents)):
        raise ValueError("Candidate row index out of range")
    if np.any(rankings == np.arange(n_documents)[:, None]):
        raise ValueError("Self candidates are not allowed")
    sorted_rankings = np.sort(rankings, axis=1)
    if np.any(np.diff(sorted_rankings, axis=1) == 0):
        raise ValueError("Duplicate candidates in a ranking")
    if np.any((cutoffs < 0) | (cutoffs > n_candidates)):
        raise ValueError("Cutoff must be between 0 and M, inclusive")
    if candidates is not None:
        candidates = np.asarray(candidates)
        if candidates.shape != rankings.shape or not np.issubdtype(
            candidates.dtype, np.integer
        ):
            raise ValueError("Candidate array must match the ranking array")
        if not np.array_equal(np.sort(candidates, axis=1), sorted_rankings):
            raise ValueError("Ranking is not a permutation of the candidate list")
    return rankings, cutoffs


def sigmoid_score(rank: int, cutoff: int, tau: float = 0.5) -> float:
    """Keep the paper's scalar arithmetic, including the small positive tail."""
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive and finite")
    z = (float(cutoff) + 0.5 - rank) / tau
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exponential = math.exp(z)
    return exponential / (1.0 + exponential)


def directed_scores(rankings, cutoffs, anchors=None, tau=0.5):
    """Score selected anchors; unobserved directions have weight zero.

    There are only M+1 possible cutoffs. Compute each cutoff/rank combination
    once, using the original scalar function for identical floating-point values.
    """
    rankings, cutoffs = validate_rankings(rankings, cutoffs)
    n_documents, n_candidates = rankings.shape
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive and finite")
    if anchors is None:
        anchors = np.arange(n_documents, dtype=np.int64)
    else:
        anchors = np.asarray(anchors)
        if anchors.size == 0:
            anchors = anchors.astype(np.int64)
        if not np.issubdtype(anchors.dtype, np.integer):
            raise ValueError("anchors must be integer row indices")
    if (
        anchors.ndim != 1
        or len(np.unique(anchors)) != len(anchors)
        or np.any((anchors < 0) | (anchors >= n_documents))
    ):
        raise ValueError("anchors must be distinct row indices")
    if not len(anchors):
        return sparse.csr_matrix((n_documents, n_documents), dtype=np.float64)

    score_table = np.array(
        [
            [sigmoid_score(rank, cutoff, tau) for rank in range(1, n_candidates + 1)]
            for cutoff in range(n_candidates + 1)
        ],
        dtype=np.float64,
    )
    values = score_table[cutoffs[anchors]].ravel()
    rows = np.repeat(anchors, n_candidates)
    columns = rankings[anchors].ravel()
    return sparse.csr_matrix(
        (values, (rows, columns)), shape=(n_documents, n_documents)
    )


def symmetrize(directed):
    """Average both directions, retaining half of a unilateral observation."""
    graph = ((directed + directed.T) * 0.5).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def build_graph(rankings, cutoffs, *, anchors=None, baseline=None, tau=0.5):
    """Build LiRAC, preserving baseline cosine only on wholly unobserved pairs."""
    directed = directed_scores(rankings, cutoffs, anchors, tau)
    observed = symmetrize(directed)
    if baseline is None:
        if anchors is not None and len(anchors) != len(rankings):
            raise ValueError("Partial-anchor graphs require a baseline cosine graph")
        return observed

    validate_graph(baseline)
    if baseline.shape != directed.shape:
        raise ValueError("Baseline shape mismatch")
    seen = directed.copy()
    seen.data[:] = 1.0
    touched = (seen + seen.T).tocsr()
    touched.data[:] = 1.0
    graph = (baseline - baseline.multiply(touched) + observed).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def validate_graph(graph):
    """Require a finite, symmetric, nonnegative float64 CSR affinity."""
    if not sparse.isspmatrix_csr(graph) or graph.dtype != np.float64:
        raise ValueError("Expected float64 CSR affinity")
    if (
        graph.shape[0] != graph.shape[1]
        or graph.shape[0] < 2
        or not graph.has_canonical_format
    ):
        raise ValueError("Expected a square, canonical sparse graph")
    if (
        not np.isfinite(graph.data).all()
        or np.any(graph.data < 0)
        or np.any(graph.diagonal() != 0)
    ):
        raise ValueError("Affinity must be finite, nonnegative and have zero diagonal")
    difference = graph - graph.T
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
        raise ValueError("Affinity must be symmetric")
    if not np.any(graph.data > 0):
        raise ValueError("Affinity has no positive edges")


def spectral_cluster(graph, k, seed=0):
    """Run the fixed KSC backend; never silently switch eigensolvers.

    scikit-learn can fall back after an ARPACK failure. The scoped guards below
    make that an explicit error, rather than silently changing the experiment.
    This function is serial; run independent jobs in separate processes.
    """
    validate_graph(graph)
    if sklearn.__version__ != "1.4.2":
        raise RuntimeError("KSC reproduction requires scikit-learn 1.4.2")
    if not 1 < k < graph.shape[0]:
        raise ValueError("Need 1 < number of clusters < number of documents")
    module = importlib.import_module("sklearn.manifold._spectral_embedding")
    original_eigsh = module.eigsh
    solver_calls = []

    def tracked(*args, **kwargs):
        solver_calls.append("arpack")
        return original_eigsh(*args, **kwargs)

    def no_fallback(*args, **kwargs):
        raise RuntimeError("ARPACK failed; KSC reproduction forbids changing solvers")

    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        with (
            patch.object(module, "eigsh", tracked),
            patch.object(module, "lobpcg", no_fallback),
            patch.object(module, "eigh", no_fallback),
        ):
            predicted = SpectralClustering(
                n_clusters=k,
                n_components=k,
                affinity="precomputed",
                eigen_solver="arpack",
                eigen_tol="auto",
                assign_labels="cluster_qr",
                random_state=seed,
            ).fit_predict(graph)
    if solver_calls != ["arpack"] or len(np.unique(predicted)) != k:
        raise RuntimeError("Unexpected spectral solver path or cluster count")
    audit = {
        "seed": seed,
        "solver_calls": solver_calls,
        "warnings": sorted({str(item.message) for item in caught}),
    }
    return predicted.astype(np.int64), audit


def evaluate(labels, predicted):
    """Posthoc ACC (Hungarian), NMI (arithmetic normalization), and ARI; percent."""
    labels = np.asarray(labels)
    predicted = np.asarray(predicted)
    if labels.ndim != 1 or predicted.shape != labels.shape or not len(labels):
        raise ValueError("Labels and predictions must be equal nonempty 1-D arrays")
    _, gold_ids = np.unique(labels, return_inverse=True)
    _, cluster_ids = np.unique(predicted, return_inverse=True)
    counts = np.zeros((cluster_ids.max() + 1, gold_ids.max() + 1), dtype=np.int64)
    np.add.at(counts, (cluster_ids, gold_ids), 1)
    rows, columns = linear_sum_assignment(-counts)
    return {
        "ACC": float(100 * counts[rows, columns].sum() / len(labels)),
        "NMI": float(
            100
            * normalized_mutual_info_score(
                gold_ids, cluster_ids, average_method="arithmetic"
            )
        ),
        "ARI": float(100 * adjusted_rand_score(gold_ids, cluster_ids)),
    }


def candidate_metrics(labels, rankings, cutoffs):
    """Evaluate the selected prefix and ranking; never used to choose outputs."""
    rankings, cutoffs = validate_rankings(rankings, cutoffs)
    labels = np.asarray(labels)
    if labels.shape != (len(rankings),):
        raise ValueError("Evaluation label count mismatch")
    truth = labels[rankings] == labels[:, None]
    chosen = np.arange(rankings.shape[1])[None, :] < cutoffs[:, None]
    true_positive = int((truth & chosen).sum())
    false_positive = int((~truth & chosen).sum())
    false_negative = int((truth & ~chosen).sum())
    discounts = 1.0 / np.log2(np.arange(2, rankings.shape[1] + 2))
    ideal = np.sort(truth, axis=1)[:, ::-1] @ discounts
    dcg = truth @ discounts
    ndcg = np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)
    n_selected = true_positive + false_positive
    n_positive = true_positive + false_negative
    f1_denominator = 2 * true_positive + false_positive + false_negative
    return {
        "precision": 100 * true_positive / n_selected if n_selected else 0.0,
        "recall": 100 * true_positive / n_positive if n_positive else 0.0,
        "f1": 200 * true_positive / f1_denominator if f1_denominator else 0.0,
        "ndcg20_all": float(100 * ndcg.mean()),
        "mean_cutoff": float(cutoffs.mean()),
    }


def _nearest_indices(distances, count):
    """Partially select neighbors, then order by distance and original row ID.

    argpartition alone can arbitrarily drop candidates tied at the boundary.
    Refill boundary ties in row-index order to match a full stable argsort.
    """
    selected = np.argpartition(distances, count - 1, axis=1)[:, :count]
    result = np.empty(selected.shape, dtype=np.int64)
    for row_index, indices in enumerate(selected):
        row = distances[row_index]
        boundary = row[indices].max()
        tied = np.flatnonzero(row == boundary)
        if len(tied) > 1:
            closer = np.flatnonzero(row < boundary)
            indices = np.concatenate((closer, tied[: count - len(closer)]))
        result[row_index] = indices[np.lexsort((indices, row[indices]))]
    return result


def nearest_candidates(embeddings, count=20, batch_size=128):
    """Exact squared-Euclidean neighbors without sorting every distance."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if (
        embeddings.ndim != 2
        or not np.isfinite(embeddings).all()
        or not isinstance(count, (int, np.integer))
        or not 0 < count < len(embeddings)
    ):
        raise ValueError("Need finite N x D embeddings with N > candidate count")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    n_documents = len(embeddings)
    result = np.empty((n_documents, count), dtype=np.int64)
    norm_squared = np.einsum("ij,ij->i", embeddings, embeddings)
    with threadpool_limits(limits=1):
        for start in range(0, n_documents, batch_size):
            stop = min(start + batch_size, n_documents)
            distances = (
                norm_squared[start:stop, None]
                + norm_squared[None, :]
                - 2.0 * (embeddings[start:stop] @ embeddings.T)
            )
            np.maximum(distances, 0.0, out=distances)
            distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
            result[start:stop] = _nearest_indices(distances, count)
    return result


def union_cosine_graph(embeddings, candidates):
    """Embedding-only control: one cosine weight per unordered candidate pair."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    candidates = np.asarray(candidates)
    validate_rankings(candidates, np.zeros(len(embeddings), dtype=np.int64))
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.isfinite(embeddings).all() or np.any(norms == 0):
        raise ValueError("Cosine needs finite, nonzero embeddings")
    normalized = embeddings / norms[:, None]
    weights = np.empty(candidates.shape, dtype=np.float64)
    for start in range(0, len(embeddings), 128):
        stop = min(start + 128, len(embeddings))
        weights[start:stop] = np.einsum(
            "id,ijd->ij",
            normalized[start:stop],
            normalized[candidates[start:stop]],
        )
    if np.any(weights < 0):
        raise ValueError("Negative candidate cosine; KSC does not silently clip it")
    rows = np.repeat(np.arange(len(embeddings)), candidates.shape[1])
    directed = sparse.csr_matrix(
        (weights.ravel(), (rows, candidates.ravel())),
        shape=(len(embeddings), len(embeddings)),
    )
    graph = directed.maximum(directed.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def environment():
    """Numerical environment recorded alongside every experiment."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "threads": 1,
    }
