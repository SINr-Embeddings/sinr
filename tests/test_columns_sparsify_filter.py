"""Vectorized sparsify (PERF-03), dimension filter without densification (PERF-04), columns read from a CSC copy
(PERF-05)."""
import numpy as np
import pytest
import scipy.sparse as sp

import sinr.graph_embeddings as ge
from sinr._ranking import top_k_indices


def make_vectors(seed=0, n_words=80, n_dims=30, density=0.3, ties=True):
    rng = np.random.default_rng(seed)
    matrix = sp.random(n_words, n_dims, density=density, format="csr", random_state=seed)
    if ties:  # few distinct values: many ties
        matrix.data = rng.integers(1, 4, matrix.nnz) / 4
    vectors = ge.SINrVectors("toy")
    vectors.set_vocabulary([f"w{i}" for i in range(n_words)])
    vectors.set_vectors(matrix)
    return vectors


def sparsify_reference(matrix, k):
    """Row by row, as before 1.5.0 (with the tie rule of #161)."""
    rows, cols, data = [], [], []
    for i in range(matrix.shape[0]):
        start, end = matrix.indptr[i], matrix.indptr[i + 1]
        values, indices = matrix.data[start:end], matrix.indices[start:end]
        selected = top_k_indices(values, k) if k < len(values) else np.arange(len(values))
        rows += [i] * len(selected)
        cols += indices[selected].tolist()
        data += values[selected].tolist()
    return sp.csr_matrix((data, (rows, cols)), shape=matrix.shape)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("k", [0, 1, 3, 10, 100])
def test_sparsify_same_as_row_by_row(seed, k):
    vectors = make_vectors(seed)
    expected = sparsify_reference(vectors.vectors, k)
    vectors.sparsify(k)
    assert (vectors.vectors != expected).nnz == 0
    assert vectors.vectors.nnz == expected.nnz
    assert vectors.vectors.has_sorted_indices and vectors.vectors.dtype == np.float64


def test_columns_read_from_csc_copy():
    vectors = make_vectors(ties=False)
    for d in range(vectors.get_number_of_dimensions()):
        expected = vectors.vectors.getcol(d).toarray().ravel()
        np.testing.assert_array_equal(vectors._get_vector(d, row=False), expected)
        np.testing.assert_array_equal(vectors.get_my_vector(d, row=False), expected)
        assert vectors.dim_nnz_count(d) == vectors.vectors.getcol(d).nnz
    vectors.set_vectors(sp.identity(vectors.vectors.shape[0], format="csr"))  # the copy follows the vectors
    np.testing.assert_array_equal(vectors._get_vector(2, row=False), np.eye(vectors.vectors.shape[0])[:, 2])


def test_filter_keeps_np_and_communities_aligned():
    vectors = make_vectors(ties=False)
    n_dims = vectors.get_number_of_dimensions()
    vectors.np = vectors.vectors * 2
    vectors.communities_sets = [{i} for i in range(n_dims)]
    vectors.community_membership = list(range(n_dims)) + [-1] * (vectors.vectors.shape[0] - n_dims)
    nnz = np.array([vectors.vectors.getcol(d).nnz for d in range(n_dims)])
    low, high = np.percentile(nnz, 25), np.percentile(nnz, 75)
    kept = np.flatnonzero((nnz >= low) & (nnz <= high))
    dense = vectors.vectors.toarray()
    vectors.remove_communities_dim_nnz(threshold_min=low, threshold_max=high)
    np.testing.assert_array_equal(vectors.vectors.toarray(), dense[:, kept])
    np.testing.assert_array_equal(vectors.np.toarray(), 2 * dense[:, kept])
    assert list(vectors.communities_sets) == [{d} for d in kept]
    assert vectors.community_membership[:n_dims] == [int(np.searchsorted(kept, d)) if d in kept else -1
                                                     for d in range(n_dims)]
