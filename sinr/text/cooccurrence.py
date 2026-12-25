# Cooccurrence matrix construction tools.
# The Cooccurrence class is adapted from glove-python originally written by Maciej Kula
# https://github.com/maciejkula
import itertools
import pickle

import numpy as np
import scipy.sparse as sp

#: Default number of tokens processed at once by `construct_cooccurrence_matrix` (bounds memory usage).
CHUNK_TOKENS = 1_000_000


def _iter_chunks(corpus, dictionary, chunk_tokens):
    """Yield (word ids, sentence ids) arrays for consecutive chunks of sentences of about `chunk_tokens` tokens.

    Words missing from `dictionary` get the id -1: they are kept so that distances between words are preserved.
    """
    sentences, n_tokens = [], 0
    for words in corpus:
        sentences.append(words)
        n_tokens += len(words)
        if n_tokens >= chunk_tokens:
            yield _to_arrays(sentences, dictionary, n_tokens)
            sentences, n_tokens = [], 0
    if n_tokens:
        yield _to_arrays(sentences, dictionary, n_tokens)


def _to_arrays(sentences, dictionary, n_tokens):
    get = dictionary.get
    ids = np.fromiter((get(w, -1) for words in sentences for w in words), dtype=np.int64, count=n_tokens)
    lengths = np.fromiter((len(words) for words in sentences), dtype=np.int64, count=len(sentences))
    sentence_ids = np.repeat(np.arange(len(sentences), dtype=np.int64), lengths)
    return ids, sentence_ids


def _chunk_matrix(ids, sentence_ids, size, window_size):
    """Cooccurrences of one chunk: pairs of words of the same sentence at distance 1..window_size."""
    rows, cols = [], []
    for distance in range(1, min(window_size, ids.size - 1) + 1):
        left, right = ids[:-distance], ids[distance:]
        keep = (sentence_ids[:-distance] == sentence_ids[distance:]) & (left != right) & (left >= 0) & (right >= 0)
        left, right = left[keep], right[keep]
        rows.append(np.minimum(left, right))  # upper triangular: (smallest id, largest id)
        cols.append(np.maximum(left, right))
    if not rows:
        return sp.csr_matrix((size, size), dtype=np.float64)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    # Duplicated (row, col) pairs are summed by the conversion to CSR
    return sp.csr_matrix((np.full(rows.size, 2.0), (rows, cols)), shape=(size, size))


def construct_cooccurrence_matrix(corpus, dictionary, window_size, chunk_tokens=CHUNK_TOKENS):
    """Construct the cooccurrence matrix of a corpus, using a given dictionary and window size.

    The matrix accounts for the number of cooccurrences of words, no matter the
    order in which they appear in the corpus. Consequently, the cooccurrence
    matrix is upper triangular (undirected graph in SINr): each cooccurrence of
    two different words w_i, w_j (i < j) within `window_size` words in the same
    sentence adds 2 to entry (i, j). Cooccurrences of a word with itself are ignored.
    Words missing from the dictionary are ignored, but still count in the distances.

    Implemented with NumPy, by chunks of sentences of about `chunk_tokens` tokens to bound memory usage.

    :param corpus: The sentences from the corpus.
    :type corpus: iterable of list[str]
    :param dictionary: A dictionary mapping of words to their ids in the vocabulary (in lexicographic order)
    :type dictionary: dict[str:int]
    :param window_size: The size of the symmetric moving window.
    :type window_size: int
    :param chunk_tokens: Approximate number of tokens processed at once, defaults to 1,000,000.
    :type chunk_tokens: int
    :returns: The cooccurrence matrix built from the corpus.
    :rtype: scipy.sparse.coo_matrix

    """
    size = len(dictionary)
    window_size = int(window_size)
    matrix = sp.csr_matrix((size, size), dtype=np.float64)
    for ids, sentence_ids in _iter_chunks(corpus, dictionary, chunk_tokens):
        matrix = matrix + _chunk_matrix(ids, sentence_ids, size, window_size)
    return matrix.tocoo()


class Cooccurrence(object):
    """Class for constructing a cooccurrence matrix
    from a corpus.
    
    A dictionnary mapping the vocabulary of the corpus in lexicographic order
    will be constructed as well as the cooccurrence matrix.


    """

    def __init__(self):

        self.dictionary = {}
        self.matrix = None

    def fit(self, corpus, window=2):
        """Perform a pass through the corpus to construct
        the cooccurrence matrix.

        :param corpus: List of lists of strings (words) from the corpus.
        :type corpus: list[list[str]]
        :param window: The length of the (symmetric) context window used for cooccurrence, defaults to 2
        :type window: int

        """
        words_sorted = sorted(set(itertools.chain(*corpus)))
        self.dictionary   = dict(zip(words_sorted, range(len(words_sorted))))
        del words_sorted
        self.matrix = construct_cooccurrence_matrix(corpus,
                                                    self.dictionary,
                                                    int(window))

    def save(self, filename):
        """Save cooccurrence object to a pickle file.

        :param filename: Output path to the filename of the pickle file.
        :type filename: str

        """
        with open(filename, 'wb') as savefile:
            pickle.dump((self.dictionary, self.matrix),
                        savefile,
                        protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filename):
        """Load Cooccurrence object from pickle.

        :param filename: Path to the pickle file.
        :type filename: str
        :returns: An instance of the :class: Cooccurrence.
        :rtype: SINr.cooccurrence.Cooccurrence

        """
        instance = cls()

        with open(filename, 'rb') as savefile:
            instance.dictionary, instance.matrix = pickle.load(savefile)

        return instance
