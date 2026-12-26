"""Top-k selections that do not depend on how numpy breaks ties.

`numpy.argpartition` and the default `numpy.argsort` are not stable: when values are tied, the selected indices
differ between numpy versions (1.x and 2.x do differ). These functions return the same indices as a stable sort,
whatever the numpy version: largest values first and, between equal values, the lowest index first.
They run in linear time, as `argpartition`, plus the sort of the `k` selected values.
"""
import numpy as np


def top_k_indices(values, k):
    """Indices of the `k` largest values, largest first; equal values are ordered by increasing index.

    Same result as ``numpy.argsort(-values, kind="stable")[:k]``.

    :param values: 1-D array of numbers (NaN not supported)
    :type values: numpy.ndarray
    :param k: number of indices to return, at most ``len(values)``
    :type k: int
    :returns: the indices
    :rtype: numpy.ndarray
    """
    values = np.asarray(values).ravel()
    n = values.shape[0]
    k = min(int(k), n)
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    if k == n:
        return np.argsort(-values, kind="stable")
    kth = values[np.argpartition(values, n - k)[n - k]]  # the k-th largest value
    above = np.flatnonzero(values > kth)
    tied = np.flatnonzero(values == kth)[: k - above.size]  # the lowest indices among the values equal to kth
    selected = np.concatenate((above, tied))
    return selected[np.lexsort((selected, -values[selected]))]


def bottom_k_indices(values, k):
    """Indices of the `k` smallest values, smallest first; equal values are ordered by increasing index.

    Same result as ``numpy.argsort(values, kind="stable")[:k]``.
    """
    return top_k_indices(-np.asarray(values).ravel(), k)


def top_k_indices_rows(values, k):
    """`top_k_indices` applied to each row of a 2-D array, without a Python loop over the rows.

    :param values: 2-D array of numbers (NaN not supported)
    :type values: numpy.ndarray
    :param k: number of indices per row, at most ``values.shape[1]``
    :type k: int
    :returns: array of shape ``(values.shape[0], k)``
    :rtype: numpy.ndarray
    """
    values = np.asarray(values)
    n_rows, n_cols = values.shape
    k = min(int(k), n_cols)
    if k <= 0 or n_rows == 0:
        return np.empty((n_rows, max(k, 0)), dtype=np.intp)
    kth = np.partition(values, n_cols - k, axis=1)[:, n_cols - k][:, None]  # k-th largest value of each row
    above = values > kth
    tied = values == kth
    missing = k - above.sum(axis=1, keepdims=True)  # how many tied values each row still needs
    selected = above | (tied & (np.cumsum(tied, axis=1) <= missing))  # the lowest indices among the ties
    cols = np.nonzero(selected)[1].reshape(n_rows, k)  # k per row, in increasing index
    order = np.lexsort((cols, -np.take_along_axis(values, cols, axis=1)), axis=-1)
    return np.take_along_axis(cols, order, axis=1)
