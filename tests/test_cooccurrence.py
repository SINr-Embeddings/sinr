"""Unit tests of the NumPy construction of the cooccurrence matrix (#148).

Corpus
------
These tests use no file: each test writes its own tiny corpus inline. A corpus has the
format that ``Cooccurrence.fit`` receives in the SINr pipeline (for instance the output of
``sinr.text.preprocess.extract_text``): a list of sentences, each sentence being a list of
tokens that are already tokenized and filtered. Most tests use the 4-word vocabulary ``DICT``
(``a``..``d`` mapped to ids 0..3), so that the expected matrices can be written by hand.
The comparison with the old Cython code (v1.4.2) on a real corpus (a sample of the OANC)
is done by ``tests/test_regression.py``, against the frozen fixtures of ``tests/data``.

Conventions checked
-------------------
``construct_cooccurrence_matrix(corpus, dictionary, window)`` returns a ``len(dictionary)``
square sparse matrix where:

* two words co-occur if they are in the same sentence and at most ``window`` tokens apart;
* each cooccurrence of words ``i`` and ``j`` adds 2 to entry ``(min(i, j), max(i, j))``,
  so the matrix is upper triangular (SINr builds an undirected graph from it);
* a word never co-occurs with itself (empty diagonal), even when repeated;
* words missing from the dictionary produce no cooccurrence, but still occupy a position,
  so they count in the distance between the other words.
"""
import numpy as np
import pytest

from sinr.text.cooccurrence import Cooccurrence, construct_cooccurrence_matrix


def dense(corpus, dictionary, window, **kwargs):
    """Build the cooccurrence matrix and return it as a dense NumPy array.

    The function returns a sparse COO matrix: converting it lets the tests compare it with
    a hand-written array and index its entries directly (e.g. ``m[0, 1]``).
    """
    return construct_cooccurrence_matrix(corpus, dictionary, window, **kwargs).toarray()


#: Toy vocabulary shared by the tests: word -> row/column of the matrix.
DICT = {"a": 0, "b": 1, "c": 2, "d": 3}


def test_window_and_weight():
    """Only pairs at distance <= window co-occur, and each cooccurrence weighs 2.

    Corpus: the single sentence ``a b c d``.
    - window 1: only neighbours co-occur, so (a, b), (b, c) and (c, d) are 2, all the rest 0.
    - window 2: the pairs at distance 2, (a, c) and (b, d), are added; (a, d), at distance 3,
      is still 0.
    """
    m = dense([["a", "b", "c", "d"]], DICT, 1)
    expected = np.zeros((4, 4))
    expected[0, 1] = expected[1, 2] = expected[2, 3] = 2
    np.testing.assert_array_equal(m, expected)
    m = dense([["a", "b", "c", "d"]], DICT, 2)
    expected[0, 2] = expected[1, 3] = 2
    np.testing.assert_array_equal(m, expected)


def test_upper_triangular_and_order_independent():
    """The order of the words does not matter, and every entry is above the diagonal.

    - ``d a`` and ``a d`` give the same matrix: the single entry (0, 3) = 2.
    - ``d c b a`` with window 3 (all the 6 pairs co-occur, in reverse id order): every stored
      entry still has row < column, i.e. the matrix is strictly upper triangular.
    """
    np.testing.assert_array_equal(dense([["d", "a"]], DICT, 1), dense([["a", "d"]], DICT, 1))
    m = construct_cooccurrence_matrix([["d", "c", "b", "a"]], DICT, 3).tocoo()
    assert (m.row < m.col).all()


def test_no_self_cooccurrence_and_repetitions_counted():
    """A word does not co-occur with itself, but each occurrence of a pair is counted.

    Corpus: ``a a b a`` with window 1, i.e. the neighbouring pairs (a, a), (a, b) and (b, a).
    - (a, a) is ignored: the diagonal entry (0, 0) stays 0.
    - (a, b) and (b, a) are two cooccurrences of the same pair, both stored in (0, 1):
      2 + 2 = 4.
    """
    m = dense([["a", "a", "b", "a"]], DICT, 1)
    assert m[0, 0] == 0
    assert m[0, 1] == 4  # (a, b) and (b, a)


def test_no_cooccurrence_across_sentences():
    """The window never crosses a sentence boundary, even when it is larger than the sentence.

    The sentences of a chunk are concatenated in one array, so this checks that pairs that
    are close in that array but come from two different sentences are dropped.
    - ``[a] [b]`` with window 5: a and b are adjacent in the array, yet the matrix is empty.
    - ``[a b] [c d]`` with window 5: b and c are adjacent in the array, yet (b, c) = 0.
    """
    assert dense([["a"], ["b"]], DICT, 5).sum() == 0
    assert dense([["a", "b"], ["c", "d"]], DICT, 5)[1, 2] == 0


def test_window_zero_and_empty_corpus():
    """Degenerate inputs give an empty matrix of the size of the dictionary, without error.

    - window 0: no distance to look at, so no cooccurrence.
    - empty corpus: no chunk at all, the result is still a 4 x 4 (all-zero) matrix.
    - an empty sentence and a one-word sentence: no pair can be formed.
    """
    assert dense([["a", "b"]], DICT, 0).sum() == 0
    assert dense([], DICT, 2).shape == (4, 4)
    assert dense([[], ["a"]], DICT, 2).sum() == 0


def test_unknown_words_are_ignored_but_keep_distances():
    """A word missing from the dictionary is skipped, but it keeps its place in the sentence.

    Corpus: ``a x b``, where ``x`` is not in ``DICT``.
    - window 1: the only pairs, (a, x) and (x, b), involve x, so the matrix is empty
      (a and b are at distance 2, not 1: x is not removed from the sentence).
    - window 2: (a, b), at distance 2, co-occurs: (0, 1) = 2. The Cython code returned 0 here,
      because it stopped reading the sentence at x.
    """
    # v1.4.2 silently truncated the sentence at the first unknown word
    assert dense([["a", "x", "b"]], DICT, 1).sum() == 0
    assert dense([["a", "x", "b"]], DICT, 2)[0, 1] == 2


@pytest.mark.parametrize("chunk_tokens", [1, 3, 7, 10**6])
def test_chunks_do_not_change_the_result(chunk_tokens):
    """Processing the corpus by chunks gives exactly the same matrix as in one pass.

    Corpus: 50 random sentences of 0 to 11 words drawn from ``DICT`` (seeded, so always the
    same), window 3. The corpus is cut into chunks of whole sentences of about
    ``chunk_tokens`` tokens: 1 gives (about) one sentence per chunk, 3 and 7 give chunks of a
    few sentences, 10**6 gives a single chunk. Each result must be equal to the one of the
    default chunk size (a single chunk here), since a chunk never splits a sentence.
    """
    rng = np.random.default_rng(0)
    words = list(DICT)
    corpus = [[words[i] for i in rng.integers(0, 4, rng.integers(0, 12))] for _ in range(50)]
    np.testing.assert_array_equal(dense(corpus, DICT, 3, chunk_tokens=chunk_tokens), dense(corpus, DICT, 3))


def test_fit_builds_lexicographic_dictionary():
    """``Cooccurrence.fit`` builds the dictionary itself, then the matrix, as before #148.

    Corpus: ``[b a] [c a]`` with window 1.
    - dictionary: the words sorted in lexicographic order get the ids 0, 1, 2, whatever
      their order of appearance: {a: 0, b: 1, c: 2}.
    - matrix: float64, like the Cython version. (b, a) gives (0, 1) = 2, (c, a) gives
      (0, 2) = 2; b and c are in different sentences, so (1, 2) = 0.
    """
    c = Cooccurrence()
    c.fit([["b", "a"], ["c", "a"]], window=1)
    assert c.dictionary == {"a": 0, "b": 1, "c": 2}
    assert c.matrix.dtype == np.float64
    np.testing.assert_array_equal(c.matrix.toarray(), [[0, 2, 2], [0, 0, 0], [0, 0, 0]])
