"""Regression tests: compare the current code against outputs frozen with SINr v1.4.2.

Fixtures are produced by ``tests/make_fixtures.py`` (see its docstring) from the OANC sample in
``tests/data``; ``tests/data/fixtures_v1.4.2/README.md`` describes each file. Each test below recomputes one
step of ``make_fixtures.main()`` (the step number is given in its docstring) with the current code, using the
same ``PARAMS`` and helpers, and compares the result with the file written by that step. Louvain is not reproducible across networkit versions: the reference partition is
re-injected instead of re-running community detection.

Top-k selections (dimensions, stereotypes, descriptors, sparsify) are compared up to ties: numpy 2.x breaks
ties differently in argpartition, so items of equal value at the boundary of a top-k may differ.

Known bugs of v1.4.2 frozen in the fixtures:
- get_matching_communities (#147): the transferred vectors of v1.4.2 are wrong on two dimensions;
  ``test_transfer_vectors_regression`` excludes them, ``test_transfer_matching_is_consistent`` is an
  oracle independent of v1.4.2 (expected to fail until the bug is fixed).
"""
import gzip
import json
from pathlib import Path

import networkit as nk
import numpy as np
import pytest
import scipy.sparse as sp

import sinr.graph_embeddings as ge
from sinr.text.cooccurrence import Cooccurrence
from sinr.text.pmi import pmi_filter
from tests.make_fixtures import PARAMS, build_sinr, cooc_pmi, corpus_sentences, dim_json

FIX = Path(__file__).parent / "data" / "fixtures_v1.4.2"
DATA = Path(__file__).parent / "data"

pytestmark = pytest.mark.skipif(not FIX.exists(), reason="regression fixtures not generated")


# ---------------------------------------------------------------- helpers
def load_csr(name):
    f = np.load(FIX / name)
    return sp.coo_matrix((f["data"], (f["row"], f["col"])), shape=tuple(f["shape"])).tocsr()


def assert_sparse_equal(actual, expected, exact=False, rtol=1e-9, atol=1e-12):
    a, e = sp.csr_matrix(actual), sp.csr_matrix(expected)
    a.sum_duplicates(); e.sum_duplicates()
    a.eliminate_zeros(); e.eliminate_zeros()
    assert a.shape == e.shape, f"shape {a.shape} != {e.shape}"
    assert a.nnz == e.nnz, f"nnz {a.nnz} != {e.nnz}"
    a.sort_indices(); e.sort_indices()
    np.testing.assert_array_equal(a.indptr, e.indptr)
    np.testing.assert_array_equal(a.indices, e.indices)
    if exact:
        np.testing.assert_array_equal(a.data, e.data)
    else:
        np.testing.assert_allclose(a.data, e.data, rtol=rtol, atol=atol)


def load_json_gz(name):
    with gzip.open(FIX / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def make_partition(vector):
    vector = np.asarray(vector)
    p = nk.Partition(len(vector))
    p.setUpperBound(int(vector.max()) + 1)
    for u, c in enumerate(vector):
        p.addToSubset(int(c), u)
    return p


def most_similar_pairs(vec, word):
    """(word, similarity) pairs from most_similar, whatever the return format (its key has a trailing space in v1.4.2)."""
    res = vec.most_similar(word)
    if isinstance(res, dict):
        res = res.get("neighbors", res.get("neighbors "))
    return [(w, float(s)) for w, s in res]


def assert_topk_equivalent(actual, expected, atol=1e-9):
    """Two top-k selections, given as (value, item) pairs, are equal up to ties.

    Same values (as a sorted list), and same items among those strictly above the smallest selected value:
    only items tied at the boundary of the top-k may differ.
    """
    va = np.sort([float(v) for v, _ in actual])[::-1]
    ve = np.sort([float(v) for v, _ in expected])[::-1]
    np.testing.assert_allclose(va, ve, rtol=0, atol=atol)
    if len(ve):
        bound = ve[-1] + atol
        assert {i for v, i in actual if v > bound} == {i for v, i in expected if v > bound}


def assert_dims_equivalent(actual, expected, key, word_values):
    """get_obj_stereotypes / get_obj_descriptors outputs equal up to ties (dimensions, then words).

    `word_values[d]` is the value of the queried word on dimension d (used to select the dimensions).
    """
    act = {d["dimension"]: d[key] for d in actual}
    exp = {d["dimension"]: d[key] for d in expected}
    assert_topk_equivalent([(word_values[d], d) for d in act], [(word_values[d], d) for d in exp])
    for d in set(act) & set(exp):  # the same dimension must be described the same way
        assert_topk_equivalent([(round(float(v), 2), o) for v, o in act[d]],
                               [(round(float(v), 2), o) for v, o in exp[d]], atol=1e-6)


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def corpora():
    """(full, small) tokenized corpora, built as in make_fixtures (``corpus_sentences``)."""
    return corpus_sentences()


@pytest.fixture(scope="module")
def sinr_model():
    """SINr model of the full corpus, with NR/NP extracted from the reference partition.

    Starts from the frozen PMI matrix (``cooc_w5_pmi.npz``, step 2) rather than recomputing it, and re-injects
    ``partition.npy`` (step 4) instead of running Louvain: the tests of steps 3 and 5 to 8 thus do not depend
    on the networkit version nor on a regression of the earlier steps (which have their own tests).
    """
    dictionary = json.loads((FIX / "cooc_dictionary.json").read_text())
    model = build_sinr(load_csr("cooc_w5_pmi.npz").tocoo(), dictionary)
    model.extract_embeddings(make_partition(np.load(FIX / "partition.npy")))
    return model


@pytest.fixture(scope="module")
def vectors(sinr_model):
    """SINrVectors with every option (``ModelBuilder(...).with_all()``), as in step 6."""
    return ge.ModelBuilder(sinr_model, "ref", n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).with_all().build()


@pytest.fixture(scope="module")
def queries():
    """Reference answers of step 6 (``queries.json.gz``): query words, dimensions and their results."""
    return load_json_gz("queries.json.gz")


# ---------------------------------------------------------------- text
@pytest.mark.parametrize("config", ["default_minfreq2", "no_lemma_lemma_pos", "stopwords_kept"])
def test_extract_text(tmp_path, config):
    """Step 1: ``extract_text`` on ``oanc_sample.vrt.gz`` gives the same sentences as v1.4.2, for each of the
    three settings of make_fixtures. Fixture: ``extract_text.json.gz``. Tolerance: none (exact equality)."""
    from sinr.text.preprocess import extract_text
    kwargs = {
        "default_minfreq2": dict(min_freq=2),
        "no_lemma_lemma_pos": dict(min_freq=2, lemmatize=False, with_lemma_pos=True),
        "stopwords_kept": dict(min_freq=1, stop_words=True, min_length_word=1),
    }[config]
    vrt = tmp_path / "sample.vrt"
    with gzip.open(DATA / "oanc_sample.vrt.gz", "rt", encoding="utf-8") as f:
        vrt.write_text(f.read(), encoding="utf-8")
    assert extract_text(str(vrt), **kwargs) == load_json_gz("extract_text.json.gz")[config]


@pytest.mark.parametrize("window", PARAMS["windows"])
def test_cooccurrence(corpora, window):
    """Step 2: ``Cooccurrence.fit`` on the full corpus gives the same dictionary and the same raw matrix as
    v1.4.2, for windows 2 and 5. Also checks the SINr convention (upper triangular, no diagonal).
    Fixtures: ``cooc_dictionary.json``, ``cooc_w{window}.npz``. Tolerance: none (exact counts)."""
    full, _ = corpora
    c = Cooccurrence()
    c.fit(full, window=window)
    assert c.dictionary == json.loads((FIX / "cooc_dictionary.json").read_text())
    assert_sparse_equal(c.matrix, load_csr(f"cooc_w{window}.npz"), exact=True)
    # SINr convention: upper triangular, no diagonal
    m = c.matrix.tocoo()
    assert (m.row < m.col).all()


def test_pmi_filter():
    """Step 2: ``pmi_filter`` applied to the frozen window-5 matrix keeps the same entries with the same values.
    Fixtures: ``cooc_w5.npz`` (input), ``cooc_w5_pmi.npz`` (expected). Tolerance: none (exact equality)."""
    filtered = pmi_filter(load_csr("cooc_w5.npz").tocoo())
    assert_sparse_equal(filtered, load_csr("cooc_w5_pmi.npz"), exact=True)


# ---------------------------------------------------------------- graph and embeddings
def test_graph(sinr_model):
    """Step 3: the graph built by ``load_from_cooc_pkl`` has the same vocabulary (isolated nodes removed), the
    same numbers of nodes and edges, the same total weight and the same weighted degree for each node.
    Fixtures: ``graph_vocab.json``, ``graph.npz``. Tolerance: relative 1e-12 on weights."""
    g = sinr_model.get_cooc_graph()
    ref = np.load(FIX / "graph.npz")
    assert sinr_model.get_vocabulary() == json.loads((FIX / "graph_vocab.json").read_text())
    assert g.numberOfNodes() == int(ref["n_nodes"])
    assert g.numberOfEdges() == int(ref["n_edges"])
    np.testing.assert_allclose(g.totalEdgeWeight(), float(ref["total_weight"]), rtol=1e-12)
    deg = np.array([g.weightedDegree(u) for u in range(g.upperNodeIdBound())])
    np.testing.assert_allclose(deg, ref["weighted_degree"], rtol=1e-12)


def test_nr(sinr_model):
    """Step 5: the Node Recall matrix, computed from the reference partition, has the same sparsity pattern and
    the same values. Fixture: ``nr.npz``. Tolerance: relative 1e-9 on values."""
    assert_sparse_equal(sinr_model.get_nr(), load_csr("nr.npz"))


def test_np(sinr_model):
    """Step 5: same as ``test_nr`` for the Node Predominance matrix. Fixture: ``np.npz``.
    Tolerance: relative 1e-9 on values."""
    assert_sparse_equal(sinr_model.get_np(), load_csr("np.npz"))


# ---------------------------------------------------------------- SINrVectors queries
def test_most_similar(vectors, queries):
    """Step 6: ``most_similar`` returns, for each query word, the same similarity values, and every neighbour
    strictly closer than the last one returned by v1.4.2. Fixture: ``queries.json.gz`` (``neighbors``).
    Tolerance: absolute 1e-9; neighbours tied with the last one may differ (order of ties)."""
    for w in queries["words"]:
        ref = queries["neighbors"][w]
        current = most_similar_pairs(vectors, w)
        # Same similarity profile (robust to the ordering of ties)
        np.testing.assert_allclose(sorted(s for _, s in current), sorted(s for _, s in ref["most_similar"]), atol=1e-9)
        # Neighbors strictly closer than the last returned one must all be present
        dist = np.array(ref["dist"][1:])
        sure = {vectors.vocab[i] for i, d in zip(ref["idx"][1:], dist) if d < dist[-1] - 1e-9}
        assert sure <= {x for x, _ in current}, f"neighbors of {w!r} changed"


def word_row(vectors, w):
    return vectors.vectors[vectors.vocab.index(w)].toarray().ravel()


def test_topk_dims_and_membership(vectors, queries):
    """Step 6: for each query word, ``get_topk_dims`` selects the same top-5 dimensions and
    ``get_community_membership`` gives the same community. Fixture: ``queries.json.gz`` (``topk_dims``,
    ``community``). Tolerance: top-k compared up to ties (``assert_topk_equivalent``); membership exact."""
    for w in queries["words"]:
        row = word_row(vectors, w)
        assert_topk_equivalent([(row[d], int(d)) for d in vectors.get_topk_dims(w, topk=5)],
                               [(row[d], d) for d in queries["topk_dims"][w]])
        assert int(vectors.get_community_membership(w)) == queries["community"][w]


def test_obj_stereotypes_descriptors(vectors, queries):
    """Step 6: for each query word, ``get_obj_stereotypes`` and ``get_obj_descriptors`` select the same
    dimensions, and describe each common dimension with the same words. Fixture: ``queries.json.gz``
    (``obj_stereotypes``, ``obj_descriptors``). Tolerance: up to ties, on dimensions then on words
    (``assert_dims_equivalent``); values rounded to 2 decimals."""
    for w in queries["words"]:
        row = word_row(vectors, w)
        assert_dims_equivalent(vectors.get_obj_stereotypes(w, topk_dim=5, topk_val=5),
                               queries["obj_stereotypes"][w], "stereotypes", row)
        assert_dims_equivalent(vectors.get_obj_descriptors(w, topk_dim=5, topk_val=5),
                               queries["obj_descriptors"][w], "descriptors", row)


def test_dim_stereotypes_descriptors(vectors, queries):
    """Step 6: for each query dimension, ``get_dimension_stereotypes_idx`` and ``get_dimension_descriptors_idx``
    return the same top-10 words with the same values. Fixture: ``queries.json.gz`` (``dim_stereotypes``,
    ``dim_descriptors``). Tolerance: up to ties (``assert_topk_equivalent``), absolute 1e-9 on values."""
    for d in queries["dims"]:
        assert_topk_equivalent(dim_json(vectors.get_dimension_stereotypes_idx(d, topk=10)),
                               queries["dim_stereotypes"][str(d)])
        assert_topk_equivalent(dim_json(vectors.get_dimension_descriptors_idx(d, topk=10)),
                               queries["dim_descriptors"][str(d)])


# ---------------------------------------------------------------- post-processing
def _fresh(sinr_model, name):
    """New interpretable vectors: post-processing modifies vectors in place, so each test needs its own copy."""
    return ge.InterpretableWordsModelBuilder(sinr_model, name, n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).build()


def test_sparsify(sinr_model):
    """Step 7: ``sparsify(10)`` keeps, in each row, the same top-10 values as v1.4.2.
    Fixture: ``sparsify_k10.npz``. Tolerance: same shape and number of non-zeros; each row compared up to ties
    (numpy 2.x breaks ties of ``argpartition`` differently), absolute 1e-12 on values."""
    v = _fresh(sinr_model, "s")
    v.sparsify(PARAMS["sparsify_k"])
    actual, expected = sp.csr_matrix(v.vectors), load_csr(f"sparsify_k{PARAMS['sparsify_k']}.npz")
    assert actual.shape == expected.shape and actual.nnz == expected.nnz
    for i in range(expected.shape[0]):  # each row keeps its top-k values, up to ties
        a, e = actual[i], expected[i]
        assert_topk_equivalent(list(zip(a.data, a.indices)), list(zip(e.data, e.indices)), atol=1e-12)


def test_binarize(sinr_model):
    """Step 7: ``binarize()`` gives the same binary matrix. Fixture: ``binarize.npz``.
    Tolerance: none (exact equality)."""
    v = _fresh(sinr_model, "b")
    v.binarize()
    assert_sparse_equal(v.vectors, load_csr("binarize.npz"), exact=True)


def test_remove_communities_dim_nnz(sinr_model):
    """Step 7: ``remove_communities_dim_nnz(threshold_min=5)`` removes the same dimensions: same vectors and same
    community memberships. Fixtures: ``dim_filter.npz``, ``dim_filter_membership.npy``.
    Tolerance: relative 1e-9 on vector values; memberships exact."""
    v = _fresh(sinr_model, "f")
    v.remove_communities_dim_nnz(threshold_min=PARAMS["dim_nnz_min"])
    assert_sparse_equal(v.vectors, load_csr("dim_filter.npz"))
    np.testing.assert_array_equal(np.asarray(v.community_membership), np.load(FIX / "dim_filter_membership.npy"))


# ---------------------------------------------------------------- transfer
# In v1.4.2, community ids of the transferred (small) partition depended on the iteration order of
# Python sets of strings, which changes between processes (hash randomization): they are compared up
# to a relabeling (#147). The community wrongly projected by #147 is the same in every run on this sample.
def canonical_labels(vector):
    """Map community ids to their order of first appearance."""
    mapping = {}
    for c in vector:
        if c not in mapping:
            mapping[c] = len(mapping)
    return mapping


@pytest.fixture(scope="module")
def transfer(sinr_model, corpora):
    """Step 8 recomputed: transfer of the communities of the full model to the small corpus, by hand (labels,
    NR/NP, matching) and with ``transfert_sinr``, plus the reference ``transfer.json``."""
    _, small = corpora
    big = _fresh(sinr_model, "big")
    small_dict, small_pmi = cooc_pmi(small, PARAMS["graph_window"])
    small_sinr = build_sinr(small_pmi, small_dict)
    small_sinr._transfert_communities_labels(big.get_communities_as_labels_sets())
    small_sinr.extract_embeddings()
    small_vec = _fresh(small_sinr, "small")
    src_to_tgt, tgt_to_src = big.get_matching_communities(small_vec)
    transferred = big.transfert_sinr(build_sinr(small_pmi, small_dict), n_neighbors=PARAMS["n_neighbors"], n_jobs=1)
    return dict(small_partition=[int(c) for c in small_sinr.get_communities().getVector()], small_vec=small_vec,
                src_to_tgt=list(src_to_tgt), tgt_to_src=list(tgt_to_src), transferred=transferred,
                ref=json.loads((FIX / "transfer.json").read_text()))


def test_transfer_partition_and_matching(transfer):
    """Step 8: the partition of the small model obtained by label transfer, and the matching ``src_to_tgt``
    of the communities, are the same as in v1.4.2. Fixture: ``transfer.json`` (``small_partition``,
    ``src_to_tgt``). Tolerance: community ids compared up to a relabelling (``canonical_labels``)."""
    ref = transfer["ref"]
    cur_map, ref_map = canonical_labels(transfer["small_partition"]), canonical_labels(ref["small_partition"])
    assert [cur_map[c] for c in transfer["small_partition"]] == [ref_map[c] for c in ref["small_partition"]]
    assert [cur_map[t] if t != -1 else -1 for t in transfer["src_to_tgt"]] == \
        [ref_map[t] if t != -1 else -1 for t in ref["src_to_tgt"]]


def test_transfer_vocab_and_membership(transfer):
    """Step 8: the vectors returned by ``transfert_sinr`` have the same vocabulary and the same community
    memberships. Fixture: ``transfer.json`` (``vocab``, ``community_membership``). Tolerance: none."""
    assert list(transfer["transferred"].vocab) == transfer["ref"]["vocab"]
    assert [int(c) for c in transfer["transferred"].community_membership] == transfer["ref"]["community_membership"]


def _bug04_columns(src_to_tgt, tgt_to_src):
    """Big-model dimensions that #147 corrupted in v1.4.2: the one wrongly receiving the last target
    community, and the true source of the last target community."""
    last = len(tgt_to_src) - 1
    cols = {tgt_to_src[last]}
    cols.update(s for s, t in enumerate(src_to_tgt) if t == last)
    return cols


def test_transfer_vectors_regression(transfer):
    """Step 8: the transferred vectors equal v1.4.2 outside the two columns that v1.4.2 got wrong (#147).
    Fixtures: ``transfer_vectors.npz``, ``transfer.json`` (to locate the wrong columns).
    Tolerance: relative 1e-9 on values; the two columns of #147 are excluded."""
    ref = transfer["ref"]
    skip = _bug04_columns(ref["src_to_tgt"], ref["tgt_to_src"])
    assert len(skip) == 2
    keep = np.array([c not in skip for c in range(transfer["transferred"].vectors.shape[1])])
    assert_sparse_equal(transfer["transferred"].vectors[:, keep], load_csr("transfer_vectors.npz")[:, keep])


@pytest.mark.xfail(strict=True, reason="#147: an unmatched community (-1) overwrites the last target community")
def test_transfer_matching_is_consistent(transfer):
    """Step 8, oracle (independent of v1.4.2 outputs): tgt_to_src is the inverse of src_to_tgt and each big-model
    dimension of the transferred vectors holds exactly the matched small-model dimension.
    Fixture: none. Strict xfail: it fails with v1.4.2 (#147) and must pass, with the mark removed, once fixed."""
    src_to_tgt, tgt_to_src = transfer["src_to_tgt"], transfer["tgt_to_src"]
    for s, t in enumerate(src_to_tgt):
        if t != -1:
            assert tgt_to_src[t] == s
    for t, s in enumerate(tgt_to_src):
        assert s == -1 or src_to_tgt[s] == t
    small = transfer["small_vec"].vectors.tocsc()
    expected = sp.lil_matrix(transfer["transferred"].vectors.shape)
    for s, t in enumerate(src_to_tgt):
        if t != -1:
            expected[:, s] = small[:, t]
    assert_sparse_equal(transfer["transferred"].vectors, expected.tocsr())
