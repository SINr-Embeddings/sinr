"""add_edges_from_sentences (#177): accented words, tokenized sentences, weights as sinr.text.cooccurrence."""
import numpy as np
import pytest
import scipy.sparse as sp

import sinr.graph_embeddings as ge
from sinr.text.cooccurrence import construct_cooccurrence_matrix

VOCAB = ["société", "réseau", "cheval", "pré", "ville", "année"]


def model_with_oov(oov):
    n = len(VOCAB)
    chain = sp.coo_matrix((np.full(n - 1, 2.0), (np.arange(n - 1), np.arange(1, n))), shape=(n, n))
    model = ge.SINr.load_from_adjacency_matrix(chain, labels={w: i for i, w in enumerate(VOCAB)})
    return model, model.add_oov_words(oov)


def weights(graph):
    return {(min(u, v), max(u, v)): w for u, v, w in graph.iterEdgesWeights()}


SENTENCES = [["été", "société", "inconnu", "réseau", "été"], ["cheval", "été", "pré", "automne", "ville"],
             ["automne", "pré", "été", "x", "y", "z", "année"]]


@pytest.mark.parametrize("window", [1, 2, 3, 10])
def test_weights_as_cooccurrence_matrix(window):
    model, new_ids = model_with_oov(["été", "automne"])
    before = weights(model.cooc_graph)
    model.add_edges_from_sentences(SENTENCES, new_ids, window_size=window)
    after = weights(model.cooc_graph)
    added = {pair: w - before.get(pair, 0) for pair, w in after.items() if w != before.get(pair, 0)}
    expected = construct_cooccurrence_matrix(SENTENCES, model.wrd_to_idx, window).todok()
    oov = set(new_ids.values())
    expected = {pair: w for pair, w in expected.items() if oov & set(pair)}
    assert added == expected and expected


def test_accented_words_and_strings():
    # Before, words with non-ASCII characters were dropped: "été" got no edge
    model, new_ids = model_with_oov(["été"])
    model.add_edges_from_sentences(["L'été, la Société du réseau."], new_ids, window_size=2)
    ete = new_ids["été"]
    societe, reseau = model.wrd_to_idx["société"], model.wrd_to_idx["réseau"]
    assert model.cooc_graph.weight(ete, societe) == 2.0
    assert not model.cooc_graph.hasEdge(ete, reseau)  # tokens: l, été, la, société, du, réseau: distance 4


def test_tokenizer_and_min_cooccurrence():
    model, new_ids = model_with_oov(["été"])
    model.add_edges_from_sentences(["été|ville", "été|ville|pré"], new_ids, window_size=1, min_cooccurrence=2,
                                   tokenizer=lambda s: s.split("|"))
    ete = new_ids["été"]
    assert model.cooc_graph.weight(ete, model.wrd_to_idx["ville"]) == 4.0
    assert not model.cooc_graph.hasEdge(ete, model.wrd_to_idx["pré"])
