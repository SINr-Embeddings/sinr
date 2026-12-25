"""Top-k selections break ties by index, whatever the numpy version (#161)."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import sinr.graph_embeddings as ge
from sinr._ranking import bottom_k_indices, top_k_indices


@pytest.mark.parametrize("seed", range(50))
def test_same_as_stable_sort(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 60))
    values = rng.integers(0, 5, n).astype(float)  # many ties
    for k in range(0, n + 2):
        np.testing.assert_array_equal(top_k_indices(values, k), np.argsort(-values, kind="stable")[:k])
        np.testing.assert_array_equal(bottom_k_indices(values, k), np.argsort(values, kind="stable")[:k])


def test_ties_keep_lowest_indices():
    values = np.array([0.5, 1.0, 0.5, 1.0, 0.5])
    assert top_k_indices(values, 3).tolist() == [1, 3, 0]
    assert bottom_k_indices(values, 2).tolist() == [0, 2]


def _vectors(matrix):
    vectors = ge.SINrVectors("ties")
    vectors.set_vectors(csr_matrix(matrix))
    return vectors


def test_get_topk_and_bottomk():
    vectors = _vectors(np.array([[0.2, 0.4, 0.4, 0.0, 0.4]]))
    assert vectors._get_topk(0, 2).tolist() == [1, 2]
    assert vectors._get_bottomk(0, 2).tolist() == [3, 0]


def test_sparsify_keeps_dimensions_of_lowest_index():
    vectors = _vectors(np.array([[0.1, 0.3, 0.3, 0.3, 0.2],
                                 [0.0, 0.5, 0.0, 0.5, 0.5]]))
    vectors.sparsify(2)
    np.testing.assert_array_equal(vectors.vectors.toarray(), [[0.0, 0.3, 0.3, 0.0, 0.0],
                                                              [0.0, 0.5, 0.0, 0.5, 0.0]])


@pytest.mark.parametrize("seed", range(20))
def test_rows_same_as_one_row_at_a_time(seed):
    from sinr._ranking import top_k_indices_rows

    rng = np.random.default_rng(seed)
    values = rng.integers(0, 4, (int(rng.integers(1, 12)), int(rng.integers(1, 40)))).astype(float)
    for k in range(0, values.shape[1] + 2):
        expected = np.array([top_k_indices(row, k) for row in values]).reshape(values.shape[0], -1)
        np.testing.assert_array_equal(top_k_indices_rows(values, k), expected)
