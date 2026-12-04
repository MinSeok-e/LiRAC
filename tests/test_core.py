import numpy as np
import pytest
from scipy import sparse

from lirac.core import (
    build_graph,
    evaluate,
    nearest_candidates,
    sigmoid_score,
    validate_rankings,
)
from lirac.prompts import parse_response


def fixture_rankings():
    return np.array([[1, 2], [0, 2], [3, 4], [2, 4], [0, 3]]), np.array([1, 0, 2, 1, 1])


def test_cutoff_boundary_and_nonzero_outside():
    np.testing.assert_allclose(
        [sigmoid_score(r, 2) for r in range(1, 5)],
        [
            0.9525741268224334,
            0.7310585786300049,
            0.2689414213699951,
            0.04742587317756679,
        ],
    )
    assert 0 < sigmoid_score(20, 0) < 1e-15


def test_symmetry_mutual_and_unilateral():
    ranks, cuts = fixture_rankings()
    w = build_graph(ranks, cuts).toarray()
    assert w[0, 1] == pytest.approx((sigmoid_score(1, 1) + sigmoid_score(1, 0)) / 2)
    assert w[0, 2] == pytest.approx(sigmoid_score(2, 1) / 2)
    assert np.array_equal(w, w.T)
    assert not np.any(w.diagonal())


def test_partial_budget_missing_direction_is_zero_not_cosine():
    ranks, cuts = fixture_rankings()
    baseline = sparse.csr_matrix(np.full((5, 5), 0.8) - np.eye(5) * 0.8)
    w = build_graph(ranks, cuts, anchors=np.array([0]), baseline=baseline).toarray()
    assert w[0, 1] == pytest.approx(sigmoid_score(1, 1) / 2)
    assert w[2, 3] == pytest.approx(0.8)
    assert np.array_equal(
        build_graph(
            ranks, cuts, anchors=np.array([], dtype=int), baseline=baseline
        ).toarray(),
        baseline.toarray(),
    )
    support = build_graph(ranks, cuts)
    support.data[:] = 0.8
    assert np.array_equal(
        build_graph(ranks, cuts, anchors=np.arange(5), baseline=support).toarray(),
        build_graph(ranks, cuts).toarray(),
    )


def test_bad_rankings_rejected():
    ranks, cuts = fixture_rankings()
    ranks[0] = [1, 1]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_rankings(ranks, cuts)
    with pytest.raises(ValueError):
        parse_response('{"ranking":["C001","C001"],"same_topic_cutoff":1}', [1, 2])
    with pytest.raises(ValueError):
        parse_response('{"ranking":["C001","C002"],"same_topic_cutoff":true}', [1, 2])


def test_hungarian_accuracy_is_label_permutation_invariant():
    result = evaluate(np.array([0, 0, 1, 1, 2, 2]), np.array([2, 2, 0, 0, 1, 1]))
    assert result == {"ACC": 100.0, "NMI": 100.0, "ARI": 100.0}


def test_euclidean_search_excludes_self_and_breaks_ties_by_index():
    e = np.array([[0.0], [1.0], [-1.0], [4.0]])
    np.testing.assert_array_equal(nearest_candidates(e, 2)[0], [1, 2])


@pytest.mark.parametrize("batch_size", [1, 7, 128])
@pytest.mark.parametrize("count", [1, 5, 20])
def test_partial_neighbor_selection_matches_full_stable_sort(batch_size, count):
    # Repeated points force ties across the kth boundary, including zero distance.
    from threadpoolctl import threadpool_limits

    embeddings = np.random.RandomState(17).randint(-2, 3, size=(43, 4)).astype(float)
    embeddings[10:15] = embeddings[0]
    norms = np.einsum("ij,ij->i", embeddings, embeddings)
    expected = []
    with threadpool_limits(limits=1):
        for start in range(0, len(embeddings), batch_size):
            stop = min(start + batch_size, len(embeddings))
            distances = (
                norms[start:stop, None]
                + norms[None, :]
                - 2.0 * (embeddings[start:stop] @ embeddings.T)
            )
            np.maximum(distances, 0.0, out=distances)
            distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
            expected.extend(np.argsort(distances, axis=1, kind="stable")[:, :count])
    np.testing.assert_array_equal(
        nearest_candidates(embeddings, count, batch_size), expected
    )


def test_score_lookup_preserves_every_cutoff_and_unilateral_weight():
    from lirac.core import directed_scores

    n = 23
    rankings = np.array(
        [[(anchor + offset) % n for offset in range(1, 21)] for anchor in range(n)]
    )
    cutoffs = np.arange(n) % 21
    observed = directed_scores(rankings, cutoffs).toarray()
    expected = np.zeros((n, n))
    for anchor in range(n):
        for rank, candidate in enumerate(rankings[anchor], start=1):
            expected[anchor, candidate] = sigmoid_score(rank, cutoffs[anchor])
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(
        build_graph(rankings, cutoffs).toarray(), (expected + expected.T) / 2
    )


def test_neighbor_search_rejects_empty_batches():
    with pytest.raises(ValueError, match="batch_size"):
        nearest_candidates(np.eye(4), count=2, batch_size=0)
