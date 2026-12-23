"""Tests of the P0 fixes: #146 (SINr.run)."""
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

