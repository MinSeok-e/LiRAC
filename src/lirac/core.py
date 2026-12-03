"""Label-free graph construction and the fixed KSC spectral backend."""
from __future__ import annotations

import importlib
import math
import platform
import warnings
from unittest.mock import patch

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits


def validate_rankings(rankings, cutoffs, candidates=None):
    rankings, cutoffs = np.asarray(rankings), np.asarray(cutoffs)
    if rankings.ndim != 2 or not np.issubdtype(rankings.dtype, np.integer):
        raise ValueError("rankings must be an N x M integer array of document row indices")
    n, m = rankings.shape
    if not 0 < m < n:
        raise ValueError("Each document needs between 1 and N-1 candidates")
    if cutoffs.shape != (n,) or not np.issubdtype(cutoffs.dtype, np.integer):
        raise ValueError("cutoffs must be an integer vector of length N")
    if np.any((rankings < 0) | (rankings >= n)):
        raise ValueError("Candidate row index out of range")
    if np.any(rankings == np.arange(n)[:, None]):
        raise ValueError("Self candidates are not allowed")
    if np.any(np.diff(np.sort(rankings, axis=1), axis=1) == 0):
        raise ValueError("Duplicate candidates in a ranking")
    if np.any((cutoffs < 0) | (cutoffs > m)):
        raise ValueError("Cutoff must be between 0 and M, inclusive")
    if candidates is not None:
        candidates = np.asarray(candidates)
        if candidates.shape != rankings.shape or not np.issubdtype(candidates.dtype, np.integer):
            raise ValueError("Candidate array must match the ranking array")
        if not np.array_equal(np.sort(candidates, axis=1), np.sort(rankings, axis=1)):
            raise ValueError("Ranking is not a permutation of the candidate list")
    return rankings, cutoffs


def sigmoid_score(rank, cutoff, tau=0.5):
    """Scalar arithmetic preserves the original KSC floating-point convention."""
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive and finite")
    z = (float(cutoff) + 0.5 - rank) / tau
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def directed_scores(rankings, cutoffs, anchors=None, tau=0.5):
    rankings, cutoffs = validate_rankings(rankings, cutoffs)
    n, m = rankings.shape
    if anchors is None:
        anchors = np.arange(n, dtype=np.int64)
    else:
        anchors = np.asarray(anchors, dtype=np.int64)
    if anchors.ndim != 1 or len(np.unique(anchors)) != len(anchors) or np.any((anchors < 0) | (anchors >= n)):
        raise ValueError("anchors must be distinct row indices")
    values = np.array([[sigmoid_score(r, cutoffs[i], tau) for r in range(1, m + 1)]
                       for i in anchors], dtype=np.float64).ravel()
    return sparse.csr_matrix((values, (np.repeat(anchors, m), rankings[anchors].ravel())), shape=(n, n))


def symmetrize(a):
    graph = ((a + a.T) * 0.5).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def build_graph(rankings, cutoffs, *, anchors=None, baseline=None, tau=0.5):
    """If partially observed, preserve cosine on wholly unobserved edges only."""
    a = directed_scores(rankings, cutoffs, anchors, tau)
    observed = symmetrize(a)
    if baseline is None:
        if anchors is not None and len(anchors) != len(rankings):
            raise ValueError("Partial-anchor graphs require a baseline cosine graph")
        return observed
    validate_graph(baseline)
    if baseline.shape != a.shape:
        raise ValueError("Baseline shape mismatch")
    seen = a.copy()
    seen.data[:] = 1.0
    touched = (seen + seen.T).tocsr()
    touched.data[:] = 1.0
    graph = (baseline - baseline.multiply(touched) + observed).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    return graph


def validate_graph(w):
    if not sparse.isspmatrix_csr(w) or w.dtype != np.float64:
        raise ValueError("Expected float64 CSR affinity")
    if w.shape[0] != w.shape[1] or w.shape[0] < 2 or not w.has_canonical_format:
        raise ValueError("Expected a square, canonical sparse graph")
    if not np.isfinite(w.data).all() or np.any(w.data < 0) or np.any(w.diagonal() != 0):
        raise ValueError("Affinity must be finite, nonnegative and have zero diagonal")
    d = w - w.T
    if d.nnz and np.max(np.abs(d.data)) > 1e-12:
        raise ValueError("Affinity must be symmetric")
    if not np.any(w.data > 0):
        raise ValueError("Affinity has no positive edges")


def spectral_cluster(w, k, seed=0):
    """No evaluation labels are accepted here. No silent solver fallback."""
    validate_graph(w)
    if sklearn.__version__ != "1.4.2":
        raise RuntimeError("KSC reproduction requires scikit-learn 1.4.2")
    if not 1 < k < w.shape[0]:
        raise ValueError("Need 1 < number of clusters < number of documents")
    module = importlib.import_module("sklearn.manifold._spectral_embedding")
    original_eigsh, calls = module.eigsh, []

    def tracked(*args, **kwargs):
        calls.append("arpack")
        return original_eigsh(*args, **kwargs)

    def no_fallback(*args, **kwargs):
        raise RuntimeError("ARPACK failed; KSC reproduction forbids changing solvers")

    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        with patch.object(module, "eigsh", tracked), patch.object(module, "lobpcg", no_fallback), patch.object(module, "eigh", no_fallback):
            predicted = SpectralClustering(n_clusters=k, n_components=k,
                affinity="precomputed", eigen_solver="arpack", eigen_tol="auto",
                assign_labels="cluster_qr", random_state=seed).fit_predict(w)
    if calls != ["arpack"] or len(np.unique(predicted)) != k:
        raise RuntimeError("Unexpected spectral solver path or cluster count")
    return predicted.astype(np.int64), {"seed": seed, "solver_calls": calls,
        "warnings": sorted({str(item.message) for item in caught})}


def evaluate(labels, predicted):
    """Posthoc ACC (Hungarian), NMI (arithmetic normalization), ARI; percent."""
    y, p = np.asarray(labels), np.asarray(predicted)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Labels and predictions must be equal nonempty 1-D arrays")
    _, yi = np.unique(y, return_inverse=True)
    _, pi = np.unique(p, return_inverse=True)
    counts = np.zeros((pi.max() + 1, yi.max() + 1), dtype=np.int64)
    np.add.at(counts, (pi, yi), 1)
    rows, cols = linear_sum_assignment(-counts)
    return {"ACC": float(100 * counts[rows, cols].sum() / len(y)),
            "NMI": float(100 * normalized_mutual_info_score(yi, pi, average_method="arithmetic")),
            "ARI": float(100 * adjusted_rand_score(yi, pi))}


def candidate_metrics(labels, rankings, cutoffs):
    rankings, cutoffs = validate_rankings(rankings, cutoffs)
    labels = np.asarray(labels)
    if labels.shape != (len(rankings),):
        raise ValueError("Evaluation label count mismatch")
    truth = labels[rankings] == labels[:, None]
    chosen = np.arange(rankings.shape[1])[None, :] < cutoffs[:, None]
    tp = int((truth & chosen).sum())
    fp = int((~truth & chosen).sum())
    fn = int((truth & ~chosen).sum())
    discounts = 1.0 / np.log2(np.arange(2, rankings.shape[1] + 2))
    ideal = np.sort(truth, axis=1)[:, ::-1] @ discounts
    dcg = truth @ discounts
    ndcg = np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)
    return {"precision": 100 * tp / (tp + fp) if tp + fp else 0.0,
            "recall": 100 * tp / (tp + fn) if tp + fn else 0.0,
            "f1": 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "ndcg20_all": float(100 * ndcg.mean()), "mean_cutoff": float(cutoffs.mean())}


def nearest_candidates(embeddings, count=20, batch_size=128):
    e = np.asarray(embeddings, dtype=np.float64)
    if e.ndim != 2 or not np.isfinite(e).all() or not 0 < count < len(e):
        raise ValueError("Need finite N x D embeddings with N > candidate count")
    result = np.empty((len(e), count), dtype=np.int64)
    # Same batched norm identity and index tie-break as the KSC retrieval code.
    norm_sq = np.einsum("ij,ij->i", e, e)
    with threadpool_limits(limits=1):
        for start in range(0, len(e), batch_size):
            stop = min(start + batch_size, len(e))
            distances = norm_sq[start:stop, None] + norm_sq[None, :] - 2.0 * (e[start:stop] @ e.T)
            np.maximum(distances, 0.0, out=distances)
            distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
            result[start:stop] = np.argsort(distances, axis=1, kind="stable")[:, :count]
    return result


def union_cosine_graph(embeddings, candidates):
    e = np.asarray(embeddings, dtype=np.float64)
    candidates = np.asarray(candidates)
    validate_rankings(candidates, np.zeros(len(e), dtype=np.int64))
    norms = np.linalg.norm(e, axis=1)
    if not np.isfinite(e).all() or np.any(norms == 0):
        raise ValueError("Cosine needs finite, nonzero embeddings")
    normed = e / norms[:, None]
    weights = np.empty(candidates.shape, dtype=np.float64)
    for start in range(0, len(e), 128):
        stop = min(start + 128, len(e))
        weights[start:stop] = np.einsum("id,ijd->ij", normed[start:stop], normed[candidates[start:stop]])
    if np.any(weights < 0):
        raise ValueError("Negative candidate cosine; KSC does not silently clip it")
    a = sparse.csr_matrix((weights.ravel(), (np.repeat(np.arange(len(e)), candidates.shape[1]), candidates.ravel())), shape=(len(e), len(e)))
    w = a.maximum(a.T).tocsr()
    w.setdiag(0)
    w.eliminate_zeros()
    w.sort_indices()
    return w


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "threads": 1}
