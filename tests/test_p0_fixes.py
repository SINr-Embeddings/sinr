"""Tests of the P0 fixes.

#146 (SINr.run), #147 (matching of communities, transfer determinism), #149 (graph construction with
networkit >= 11.1).
"""
import os
import subprocess
import sys
from pathlib import Path

import networkit as nk
import pytest

import sinr.graph_embeddings as ge

ROOT = Path(__file__).resolve().parent.parent


def two_cliques_graph():
    """Two 5-cliques linked by one edge: Louvain finds the two cliques."""
    g = nk.Graph(10, weighted=True)
    for offset in (0, 5):
        for u in range(5):
            for v in range(u + 1, 5):
                g.addEdge(offset + u, offset + v, 1.0)
    g.addEdge(4, 5, 1.0)
    return g


# ---------------------------------------------------------------- #146: SINr.run
def test_run_detects_communities_and_extracts_embeddings():
    nk.engineering.setSeed(0, False)
    model = ge.SINr.load_from_graph(two_cliques_graph())
    assert model.run(gamma=1, par="none", inspect=False) is model
    assert model.get_communities().numberOfSubsets() == 2
    assert model.get_nr().shape == (10, 2)


def test_run_equals_detect_then_extract():
    nk.engineering.setSeed(0, False)
    a = ge.SINr.load_from_graph(two_cliques_graph()).run(gamma=1, par="none", inspect=False)
    nk.engineering.setSeed(0, False)
    b = ge.SINr.load_from_graph(two_cliques_graph())
    b.extract_embeddings(b.detect_communities(gamma=1, par="none", inspect=False))
    assert a.get_communities().getVector() == b.get_communities().getVector()
    assert (a.get_nr() != b.get_nr()).nnz == 0


# ---------------------------------------------------------------- #147: matching
def toy_vectors(vocab, communities):
    v = ge.SINrVectors("toy")
    v.set_vocabulary(vocab)
    v.communities_sets = [set(vocab.index(w) for w in com) for com in communities]
    return v


def test_matching_unmatched_source_does_not_overwrite_last_target():
    # The last source community has no counterpart: v1.4.2 wrote its index into tgt_to_src[-1]
    src = toy_vectors(list("abcde"), [{"a", "b"}, {"d", "e"}, {"c"}])
    tgt = toy_vectors(list("abd"), [{"a", "b"}, {"d"}])
    src_to_tgt, tgt_to_src = src.get_matching_communities(tgt)
    assert src_to_tgt == [0, 1, -1]
    assert tgt_to_src == [0, 1]


def test_matching_unmatched_target():
    src = toy_vectors(list("ab"), [{"a"}, {"b"}])
    tgt = toy_vectors(list("abz"), [{"a"}, {"z"}, {"b"}])
    assert src.get_matching_communities(tgt) == ([0, 2], [0, -1, 1])


def test_matching_largest_overlap_then_lowest_index():
    src = toy_vectors(list("abcdef"), [{"a", "b", "c", "d"}, {"e", "f"}])
    # src 0 shares 1 word with tgt 0 and 3 words with tgt 1; tgt 2 shares 1 word with each source (tie)
    tgt = toy_vectors(list("abcdef"), [{"a"}, {"b", "c", "d"}, {"e"}, {"f"}])
    src_to_tgt, tgt_to_src = src.get_matching_communities(tgt)
    assert src_to_tgt == [1, 2]
    assert tgt_to_src == [0, 0, 1, 1]


# ---------------------------------------------------------------- #147: determinism of the transfer
SCRIPT = """
import json, numpy as np
import sinr.graph_embeddings as ge
from tests.make_fixtures import PARAMS, build_sinr, cooc_pmi, corpus_sentences
from tests.test_regression import FIX, load_csr, make_partition
import logging; logging.disable(logging.CRITICAL)
_, small = corpus_sentences()
dictionary = json.loads((FIX / "cooc_dictionary.json").read_text())
model = build_sinr(load_csr("cooc_w5_pmi.npz").tocoo(), dictionary)
model.extract_embeddings(make_partition(np.load(FIX / "partition.npy")))
big = ge.InterpretableWordsModelBuilder(model, "big", n_jobs=1, n_neighbors=5).build()
d, m = cooc_pmi(small, PARAMS["graph_window"])
s = build_sinr(m, d)
s._transfert_communities_labels(big.get_communities_as_labels_sets())
partition = s.get_communities().getVector()
t = big.transfert_sinr(build_sinr(m, d), n_neighbors=5, n_jobs=1).vectors.tocoo()
print("@@" + json.dumps([list(partition), t.row.tolist(), t.col.tolist(), np.round(t.data, 12).tolist()]))
"""


@pytest.mark.skipif(not (ROOT / "tests" / "data" / "fixtures_v1.4.2").exists(), reason="fixtures not generated")
def test_transfer_is_identical_across_processes():
    """In v1.4.2 the community ids of the transferred partition changed with PYTHONHASHSEED."""
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(ROOT))
        proc = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, cwd=ROOT,
                              timeout=600)
        assert proc.returncode == 0, proc.stderr[-2000:]
        outs.append(next(line for line in proc.stdout.splitlines() if line.startswith("@@")))
    assert outs[0] == outs[1]


def test_graph_from_matrix_has_one_node_per_word():
    """networkit >= 11.1: addEdge(addMissing=True) no longer creates the nodes between the endpoints."""
    import scipy.sparse as sp
    from sinr.graph_embeddings import get_graph_from_matrix

    matrix = sp.coo_matrix(([1.0, 2.0], ([3, 0], [5, 1])), shape=(7, 7))
    graph = get_graph_from_matrix(matrix)
    assert graph.numberOfNodes() == graph.upperNodeIdBound() == 7
    assert graph.numberOfEdges() == 2 and graph.weight(3, 5) == 1.0 and graph.weight(0, 1) == 2.0


def test_transfer_communities_labels_without_refine():
    """#171: the refine parameter, which called a method that does not exist, is removed."""
    model = ge.SINr.load_from_graph(two_cliques_graph())
    model.wrd_to_idx = {f"w{i}": i for i in range(10)}
    with pytest.raises(TypeError):
        model._transfert_communities_labels([], refine=True)
    model._transfert_communities_labels([{"w0", "w1", "w2", "absent"}, {"w5"}, {"w7", "w8"}])
    membership = model.communities.getVector()
    assert membership[0] == membership[1] == membership[2]
    assert membership[7] == membership[8] != membership[0]
    # Words in no community, or alone of their community in this graph, stay singletons
    others = [membership[i] for i in (3, 4, 5, 6, 9)]
    assert len(set(others)) == 5 and not set(others) & {membership[0], membership[7]}


def assert_same_sparse(a, b):
    import numpy as np
    import scipy.sparse as sp
    a, b = sp.csr_matrix(a), sp.csr_matrix(b)
    a.sort_indices(); b.sort_indices()
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_allclose(a.data, b.data, rtol=1e-12, atol=0)


def _extracted(**kwargs):
    model = ge.SINr.load_from_graph(two_cliques_graph())
    model.extract_embeddings(model.detect_communities(gamma=1, par="none", inspect=False), **kwargs)
    return model


def test_extract_embeddings_computes_np_on_demand():
    """#175: n_jobs was passed as compute_np; NP is now computed by default only when asked for."""
    lazy, eager = _extracted(), _extracted(compute_np=True)
    assert lazy.np is None and eager.np is not None
    # Computed from NR and the degrees, without extracting the adjacency again: equal up to rounding
    assert_same_sparse(lazy.get_np(), eager.get_np())
    assert lazy.np is not None  # cached
    model = ge.OnlyGraphModelBuilder(_extracted(), "graph").build()
    assert_same_sparse(model.np, eager.get_np())


def test_extract_embeddings_merge_gives_nfm():
    merged, lazy = _extracted(merge=True), _extracted()
    nr = merged.get_nr()
    assert merged.nfm is not None and merged.nfm.shape == (nr.shape[0], 2 * nr.shape[1])
    assert_same_sparse(merged.get_nfm(), lazy.get_nfm())
    builder = ge.ModelBuilder(lazy, "nfm").with_embeddings_nfm()  # raised NoEmbeddingExtractedException before
    assert builder.model.vectors.shape == (nr.shape[0], 2 * nr.shape[1])


def test_get_np_before_extraction_raises():
    model = ge.SINr.load_from_graph(two_cliques_graph())
    with pytest.raises(ge.NoEmbeddingExtractedException):
        model.get_np()
    with pytest.raises(ge.NoEmbeddingExtractedException):
        model.get_nfm()
