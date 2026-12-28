"""Bugs found by static analysis (ruff): exception never raised, mutable default arguments."""
import numpy as np
import pytest

import sinr.text.evaluate as ev


def test_fetch_simlex_rejects_unknown_dataset(tmp_path, monkeypatch):
    """The RuntimeError of v1.4.2 was created but never raised: an empty file was written, then read."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="which"):
        ev.fetch_SimLex(which="42")
    assert list(tmp_path.iterdir()) == []  # no temporary file left behind


class ToyVectors:
    vocab = ["a", "b"]
    _vectors = {0: np.array([1.0, 0.0]), 1: np.array([0.0, 1.0])}

    def _get_index(self, word):
        return self.vocab.index(word)

    def _get_vector(self, index):
        return self._vectors[index]


def test_vectorizer_default_labels_are_not_shared():
    vectors, y = ev.vectorizer(ToyVectors(), [["a"], ["b", "unknown"]])
    assert y == []
    np.testing.assert_array_equal(vectors, [[1.0, 0.0], [0.0, 1.0]])
    _, y2 = ev.vectorizer(ToyVectors(), [["a"], ["x"]], y=np.array([0, 1]))
    assert y2 == [0]  # label of the document without known words removed
    assert ev.vectorizer(ToyVectors(), [["a"]])[1] == []


def test_clf_score_without_params():
    from sklearn.dummy import DummyClassifier

    clf = DummyClassifier(strategy="constant", constant=1).fit([[0], [1]], [0, 1])
    assert ev.clf_score(clf, [[0], [1]], [1, 1]) == 1.0
    assert ev.clf_score(clf, [[0], [1]], [0, 1], scoring="f1", params={"pos_label": 1}) == pytest.approx(2 / 3)


def test_get_value_dim_per_word_returns_the_value():
    """#173: get_value_dim_per_word returned True (the marker of with_value), now the value, with a deprecation."""
    import scipy.sparse as sp
    import sinr.graph_embeddings as ge

    matrix = sp.random(6, 4, density=0.5, format="csr", random_state=0)
    vectors = ge.SINrVectors("toy")
    vectors.set_vocabulary([f"w{i}" for i in range(6)])
    vectors.set_vectors(matrix)
    dense = matrix.toarray()
    for word in range(6):
        for dim in range(4):
            assert vectors.get_value_obj_dim(f"w{word}", dim) == dense[word, dim]
            assert vectors.get_value_obj_dim(word, dim) == dense[word, dim]
            with pytest.warns(DeprecationWarning):
                assert vectors.get_value_dim_per_word(f"w{word}", dim) == dense[word, dim]
    assert vectors.get_value_obj_dim("w1", -1) == dense[1, -1]
