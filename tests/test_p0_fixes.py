"""Tests of the P0 fixes: #146 (SINr.run) and #147 (matching of communities, transfer determinism).

- #146: ``SINr.run()`` passed the graph as ``gamma``. It must now detect the communities, extract the
  embeddings and return the object.
- #147: ``get_matching_communities`` pairs the communities of two models (used by ``transfert_sinr``). In
  v1.4.2 it took the last overlapping community instead of the best one, and an unmatched source community
  overwrote the pairing of the last target community. The matching tests use small hand-built models whose
  expected pairing can be read from the test.
- Transfer determinism: in v1.4.2 the ids of the transferred communities depended on the iteration order of
  Python sets, hence on ``PYTHONHASHSEED``.

All of these tests except ``test_matching_unmatched_target`` (a guard for the -1 case) fail on v1.4.2.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import networkit as nk
import numpy as np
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
    # run() must chain the two steps and return the model, so that it can be chained in turn
    nk.engineering.setSeed(0, False)
    model = ge.SINr.load_from_graph(two_cliques_graph())
    assert model.run(gamma=1, par="none", inspect=False) is model
    assert model.get_communities().numberOfSubsets() == 2
    assert model.get_nr().shape == (10, 2)


def test_run_equals_detect_then_extract():
    # run() must give exactly what the two steps called by hand give, with the same seed
    nk.engineering.setSeed(0, False)
    a = ge.SINr.load_from_graph(two_cliques_graph()).run(gamma=1, par="none", inspect=False)
    nk.engineering.setSeed(0, False)
    b = ge.SINr.load_from_graph(two_cliques_graph())
    b.extract_embeddings(b.detect_communities(gamma=1, par="none", inspect=False))
    assert a.get_communities().getVector() == b.get_communities().getVector()
    # Sparse matrices: no differing entry means equal matrices
    assert (a.get_nr() != b.get_nr()).nnz == 0


# ---------------------------------------------------------------- #147: matching
def toy_vectors(vocab, communities):
    """SINrVectors with only what the matching needs: a vocabulary and communities given as sets of words.

    get_matching_communities only reads the communities, through get_communities_as_labels_sets, so no graph
    or vectors are needed. The communities are stored as sets of word indices, as in a real model.
    """
    v = ge.SINrVectors("toy")
    v.set_vocabulary(vocab)
    v.communities_sets = [set(vocab.index(w) for w in com) for com in communities]
    return v


def test_matching_unmatched_source_does_not_overwrite_last_target():
    # "c" is not in the target vocabulary, so source community 2 ({c}) has no counterpart.
    # v1.4.2 then wrote its index into tgt_to_src[-1], so tgt_to_src was [0, 2]: target community 1 ({d})
    # pointed to {c} instead of {d, e}.
    src = toy_vectors(list("abcde"), [{"a", "b"}, {"d", "e"}, {"c"}])
    tgt = toy_vectors(list("abd"), [{"a", "b"}, {"d"}])
    src_to_tgt, tgt_to_src = src.get_matching_communities(tgt)
    assert src_to_tgt == [0, 1, -1]
    assert tgt_to_src == [0, 1]


def test_matching_unmatched_target():
    # Target community 1 ({z}) shares no word with the source: it is paired with -1. v1.4.2 already did this
    # right; the test guards the -1 case of the new implementation.
    src = toy_vectors(list("ab"), [{"a"}, {"b"}])
    tgt = toy_vectors(list("abz"), [{"a"}, {"z"}, {"b"}])
    assert src.get_matching_communities(tgt) == ([0, 2], [0, -1, 1])


def test_matching_largest_overlap_then_lowest_index():
    src = toy_vectors(list("abcdef"), [{"a", "b", "c", "d"}, {"e", "f"}])
    tgt = toy_vectors(list("abcdef"), [{"a"}, {"b", "c", "d"}, {"e"}, {"f"}])
    src_to_tgt, tgt_to_src = src.get_matching_communities(tgt)
    # Source side:
    # - src 0 shares 1 word with tgt 0 and 3 words with tgt 1: the largest overlap wins, tgt 1;
    # - src 1 shares 1 word with tgt 2 and 1 word with tgt 3 (tie): the lowest index wins, tgt 2.
    #   v1.4.2 kept the last overlapping community, tgt 3.
    assert src_to_tgt == [1, 2]
    # Target side: each target community is included in one source community. The pairing is not one-to-one:
    # two target communities can point to the same source community.
    assert tgt_to_src == [0, 0, 1, 1]


# ---------------------------------------------------------------- #147: determinism of the transfer
# PYTHONHASHSEED is only read when the interpreter starts, so the transfer is run in two child processes with
# different seeds. The script builds the big model from the frozen v1.4.2 fixtures: the partition is loaded,
# not detected, so Louvain plays no part. It then transfers the communities to the small corpus and prints,
# on one line prefixed with "@@" (to find it among other output):
# - the transferred partition, where the bug showed up (its community ids changed with the seed);
# - the transferred vectors in COO form (rows, columns, values rounded to 12 digits), to check the whole
#   transfer. It uses a fresh SINr object because transfert_sinr modifies the one it receives.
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
        # PYTHONPATH: import sinr and tests from this checkout, not from an installed version
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(ROOT))
        proc = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, cwd=ROOT,
                              timeout=600)
        assert proc.returncode == 0, proc.stderr[-2000:]
        outs.append(next(line for line in proc.stdout.splitlines() if line.startswith("@@")))
    # Same partition and same vectors whatever the hash seed
    assert outs[0] == outs[1]
