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
