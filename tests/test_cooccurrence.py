"""Unit tests of the NumPy construction of the cooccurrence matrix (#148)."""
import numpy as np
import pytest

from sinr.text.cooccurrence import Cooccurrence, construct_cooccurrence_matrix


def dense(corpus, dictionary, window, **kwargs):
    return construct_cooccurrence_matrix(corpus, dictionary, window, **kwargs).toarray()


DICT = {"a": 0, "b": 1, "c": 2, "d": 3}


def test_window_and_weight():
    m = dense([["a", "b", "c", "d"]], DICT, 1)
    expected = np.zeros((4, 4))
    expected[0, 1] = expected[1, 2] = expected[2, 3] = 2
    np.testing.assert_array_equal(m, expected)
    m = dense([["a", "b", "c", "d"]], DICT, 2)
    expected[0, 2] = expected[1, 3] = 2
    np.testing.assert_array_equal(m, expected)


def test_upper_triangular_and_order_independent():
    np.testing.assert_array_equal(dense([["d", "a"]], DICT, 1), dense([["a", "d"]], DICT, 1))
    m = construct_cooccurrence_matrix([["d", "c", "b", "a"]], DICT, 3).tocoo()
    assert (m.row < m.col).all()


def test_no_self_cooccurrence_and_repetitions_counted():
    m = dense([["a", "a", "b", "a"]], DICT, 1)
    assert m[0, 0] == 0
    assert m[0, 1] == 4  # (a, b) and (b, a)


def test_no_cooccurrence_across_sentences():
    assert dense([["a"], ["b"]], DICT, 5).sum() == 0
    assert dense([["a", "b"], ["c", "d"]], DICT, 5)[1, 2] == 0


def test_window_zero_and_empty_corpus():
    assert dense([["a", "b"]], DICT, 0).sum() == 0
    assert dense([], DICT, 2).shape == (4, 4)
    assert dense([[], ["a"]], DICT, 2).sum() == 0


def test_unknown_words_are_ignored_but_keep_distances():
    # v1.4.2 silently truncated the sentence at the first unknown word
    assert dense([["a", "x", "b"]], DICT, 1).sum() == 0
    assert dense([["a", "x", "b"]], DICT, 2)[0, 1] == 2


@pytest.mark.parametrize("chunk_tokens", [1, 3, 7, 10**6])
def test_chunks_do_not_change_the_result(chunk_tokens):
    rng = np.random.default_rng(0)
    words = list(DICT)
    corpus = [[words[i] for i in rng.integers(0, 4, rng.integers(0, 12))] for _ in range(50)]
    np.testing.assert_array_equal(dense(corpus, DICT, 3, chunk_tokens=chunk_tokens), dense(corpus, DICT, 3))


def test_fit_builds_lexicographic_dictionary():
    c = Cooccurrence()
    c.fit([["b", "a"], ["c", "a"]], window=1)
    assert c.dictionary == {"a": 0, "b": 1, "c": 2}
    assert c.matrix.dtype == np.float64
    np.testing.assert_array_equal(c.matrix.toarray(), [[0, 2, 2], [0, 0, 0], [0, 0, 0]])
