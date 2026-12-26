"""Vocabulary index (PERF-01), nearest neighbors by matrix product (PERF-06) and batched VarNN (PERF-07)."""
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

import sinr.graph_embeddings as ge
import sinr.text.evaluate as ev


def make_vectors(n_words=300, n_dims=40, density=0.15, seed=0, name="toy", n_neighbors=11, empty_row=True):
    matrix = sp.random(n_words, n_dims, density=density, format="lil", random_state=seed)
    if empty_row:
        matrix[5] = 0  # an empty vector
    vectors = ge.SINrVectors(name, n_jobs=1, n_neighbors=n_neighbors)
    vectors.set_vocabulary([f"w{i}" for i in range(n_words)])
    vectors.set_vectors(sp.csr_matrix(matrix))
    return vectors


def sklearn_neighbors(vectors, rows, k):
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(vectors.vectors)
    dist, idx = nn.kneighbors(vectors.vectors[rows])
    return idx[:, 1:], 1 - dist[:, 1:]


def test_same_neighbors_as_sklearn():
    vectors = make_vectors()
    rows = [r for r in range(0, 300, 7) if r != 5]
    idx, sims = vectors.nearest_neighbors(rows, 10)
    ref_idx, ref_sims = sklearn_neighbors(vectors, rows, 10)
    np.testing.assert_allclose(sims, ref_sims, atol=1e-12)
    np.testing.assert_array_equal(idx, ref_idx)  # random values: no ties


def test_most_similar_format_and_topn():
    vectors = make_vectors()
    res = vectors.most_similar("w3")
    assert res["object "] == "w3"
    assert len(res["neighbors "]) == 10  # n_neighbors - 1
    assert "w3" not in [w for w, _ in res["neighbors "]]
    ref_idx, ref_sims = sklearn_neighbors(vectors, [3], 10)
    assert res["neighbors "] == [(f"w{i}", round(s, 2)) for i, s in zip(ref_idx[0], ref_sims[0])]
    assert len(vectors.most_similar("w3", topn=4)["neighbors "]) == 4


def test_blocks_give_the_same_result():
    vectors = make_vectors()
    rows = list(range(300))
    full = vectors.nearest_neighbors(rows, 8)
    for batch_size in (1, 7, 300):
        blocks = vectors.nearest_neighbors(rows, 8, batch_size=batch_size)
        np.testing.assert_array_equal(blocks[0], full[0])
        np.testing.assert_array_equal(blocks[1], full[1])


def test_ties_and_identical_vectors():
    vectors = ge.SINrVectors("ties", n_neighbors=3)
    vectors.set_vocabulary(["a", "b", "c", "d"])
    vectors.set_vectors(sp.csr_matrix(np.array([[1.0, 0], [1.0, 0], [2.0, 0], [0, 1.0]])))
    idx, sims = vectors.nearest_neighbors(["b"], 2)
    assert idx.tolist() == [[0, 2]]  # the query itself is excluded, ties by index
    np.testing.assert_allclose(sims, [[1.0, 1.0]])
    idx, _ = vectors.nearest_neighbors(["b"], 2, exclude_self=False)
    assert idx.tolist() == [[0, 1]]


def test_index_and_membership():
    vectors = make_vectors()
    assert vectors._get_index("w42") == 42
    assert vectors._get_index(np.int32(42)) == 42 and vectors._get_index(np.int64(7)) == 7
    assert "w42" in vectors and "nope" not in vectors and 3 in vectors and 300 not in vectors
    with pytest.raises(ge.WordNotInVocabularyError, match="nope"):
        vectors._get_index("nope")
    with pytest.raises(KeyError):
        vectors.get_my_vector("nope")
    with pytest.raises(ValueError):  # as list.index before 1.5.0
        vectors.obj_nnz_count("nope")


def test_duplicated_word_keeps_first_index_as_list_index():
    vectors = ge.SINrVectors("dup")
    vectors.set_vocabulary(["a", "b", "a"])
    vectors.set_vectors(sp.identity(3, format="csr"))
    assert vectors._get_index("a") == 0


def test_caches_follow_vocab_and_vectors():
    vectors = make_vectors()
    vectors.most_similar("w1")
    vectors.set_vocabulary([f"x{i}" for i in range(300)])
    assert vectors._get_index("x9") == 9 and "w9" not in vectors
    vectors.vocab = vectors.vocab + ["extra"]  # replaced without set_vocabulary
    assert vectors._get_index("extra") == 300
    vectors.vocab = vectors.vocab[:300]
    new = sp.identity(300, format="csr")
    vectors.vectors = new  # replaced without set_vectors
    assert vectors.nearest_neighbors([0], 1)[1][0, 0] == 0.0


def test_save_without_neighbors_and_load_old_models(tmp_path):
    vectors = make_vectors()
    vectors.most_similar("w1")
    path = tmp_path / "model.pk"
    vectors.save(str(path))
    state = pickle.loads(path.read_bytes())
    assert not set(state) & set(ge.SINrVectors._TRANSIENT)
    # a model saved before 1.5.0 holds a fitted NearestNeighbors
    state["neighbors"] = NearestNeighbors(n_neighbors=3).fit(vectors.vectors)
    old = tmp_path / "old.pk"
    old.write_bytes(pickle.dumps(state))
    loaded = ge.SINrVectors("old")
    loaded.load(str(old))
    assert "neighbors" not in loaded.__dict__
    assert loaded.most_similar("w1") == vectors.most_similar("w1")


def test_neighbors_attribute_is_deprecated_but_works():
    vectors = make_vectors()
    with pytest.warns(DeprecationWarning):
        nn = vectors.neighbors
    assert nn.kneighbors(vectors.vectors[0])[1].shape == (1, vectors.n_neighbors)


def test_varnn_same_as_sklearn_implementation():
    # dense enough so that no neighbor has a similarity of 0: scikit-learn breaks those ties arbitrarily
    model1 = make_vectors(density=0.6, seed=1, name="m1", empty_row=False)
    model2 = make_vectors(n_words=250, density=0.6, seed=2, name="m2", empty_row=False)
    shared = list(set(model1.vocab) & set(model2.vocab))
    nn1 = NearestNeighbors(n_neighbors=25, metric="cosine").fit(model1.vectors)
    nn2 = NearestNeighbors(n_neighbors=25, metric="cosine").fit(model2.vectors)
    expected = [ev.varnn_from_models(model1, model2, w, 25, nn1, nn2) for w in shared]
    assert ev.varnn_across_models(model1, model2, k=25) == expected
    assert ev.varnn_from_models(model1, model2, shared[0], 25) == expected[0]
    assert ev.scores_varnn(model1, model2, k=25) == pytest.approx(np.mean([e[0] for e in expected]))


def test_varnn_ties_at_zero_similarity_are_deterministic():
    # sparse vectors: the end of a neighbor list is made of words with a similarity of 0, taken by increasing index
    model1 = make_vectors(seed=1, name="m1")
    model2 = make_vectors(seed=1, name="m2")  # same vectors
    assert all(score == (0.0, 1) for score in ev.varnn_across_models(model1, model2, k=25))
