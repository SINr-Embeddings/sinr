"""Generate the reference outputs ("fixtures") used by the regression tests.

Run ONCE with the reference version of SINr (v1.4.2, Cython build), from the repository root::

    PYTHONPATH=. python tests/make_fixtures.py

The outputs are written in ``tests/data/fixtures_v1.4.2`` and must then be considered frozen:
the regression tests (``tests/test_regression.py``) compare the current code against them.
Regenerate only on purpose (e.g. an intended change of behaviour), and document why.
``tests/data/fixtures_v1.4.2/README.md`` describes each file and the test that reads it.

Input data (in ``tests/data``, see its README):

- ``oanc_sample.vrt.gz``: 2,000 annotated sentences, input of ``extract_text`` (step 1);
- ``oanc_sample_tokens.txt.gz``: the tokenized sample, from which ``corpus_sentences`` builds the
  *full* corpus (steps 2 to 7) and the *small* corpus (step 8).

Steps of ``main()`` and files they write (the step numbers are repeated as comments in ``main()``):

1. ``extract_text`` on the VRT sample, three settings      -> ``extract_text.json.gz``
2. Co-occurrence (windows 2 and 5) and PMI filtering        -> ``cooc_w2.npz``, ``cooc_w5.npz``,
                                                              ``cooc_w5_pmi.npz``, ``cooc_dictionary.json``
3. Graph built by ``SINr.load_from_cooc_pkl``               -> ``graph.npz``, ``graph_vocab.json``
4. Louvain community detection                             -> ``partition.npy``
5. Node Recall / Node Predominance                         -> ``nr.npz``, ``np.npz``
6. Queries on ``SINrVectors`` (neighbours, stereotypes...)  -> ``queries.json.gz``
7. Post-processing of vectors                              -> ``sparsify_k10.npz``, ``binarize.npz``,
                                                              ``dim_filter.npz``, ``dim_filter_membership.npy``
8. Transfer of the communities to the small corpus         -> ``transfer_vectors.npz``, ``transfer.json``

``meta.json`` (versions, ``PARAMS``, number of communities) is written last. Sparse matrices are stored
by ``save_coo`` in COO form (keys ``row``, ``col``, ``data``, ``shape``).

``PARAMS`` and the helpers ``corpus_sentences``, ``build_sinr``, ``cooc_pmi`` and ``dim_json`` are
imported by ``tests/test_regression.py``: the tests recompute each stage exactly as done here. Changing
them changes the tests too.

Louvain is not reproducible across networkit versions, so the partition computed here is
stored and re-injected by the tests instead of re-running community detection.
"""
import gzip
import json
import os
import pickle
import platform
import tempfile
from collections import Counter
from pathlib import Path

import networkit as nk
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn

import sinr
import sinr.graph_embeddings as ge
from sinr.text.cooccurrence import Cooccurrence
from sinr.text.pmi import pmi_filter
from sinr.text.preprocess import extract_text

DATA = Path(__file__).parent / "data"
OUT = DATA / "fixtures_v1.4.2"

# Parameters shared with tests/test_regression.py (imported from there) and saved in meta.json.
# Changing one of them changes both the fixtures and the tests: regenerate the fixtures afterwards.
PARAMS = dict(
    min_freq=5,          # frequency threshold applied to the tokenized sample (full corpus, 4,075 words)
    small_min_freq=8,    # frequency threshold for the "small" corpus used for transfer (step 8)
    windows=[2, 5],      # cooccurrence windows (step 2: one cooc_w{window}.npz per window)
    graph_window=5,      # window of the matrix used to build the graph (after PMI filtering)
    gamma=2,             # Louvain resolution (~300 communities on the sample, step 4)
    seed=42,             # networkit seed for Louvain (step 4)
    n_neighbors=21,      # neighbours computed by the SINrVectors builders (steps 6 to 8)
    sparsify_k=10,       # values kept per vector by sparsify (step 7)
    dim_nnz_min=5,       # threshold_min of remove_communities_dim_nnz (step 7)
    n_query_words=20,    # number of words queried in step 6 (see query_words)
    n_query_dims=10,     # number of dimensions queried in step 6, evenly spaced
)


def load_tokens():
    """Sentences of ``oanc_sample_tokens.txt.gz``, as lists of tokens (one sentence per line)."""
    with gzip.open(DATA / "oanc_sample_tokens.txt.gz", "rt", encoding="utf-8") as f:
        return [line.split() for line in f]


def filter_freq(sentences, min_freq):
    """Remove the words seen fewer than ``min_freq`` times, then the sentences left with fewer than 2 words
    (they produce no cooccurrence)."""
    counts = Counter(w for s in sentences for w in s)
    out = [[w for w in s if counts[w] >= min_freq] for s in sentences]
    return [s for s in out if len(s) > 1]


def corpus_sentences():
    """Full and "small" corpora, frequency filtered.

    The full corpus is the whole sample filtered with ``min_freq``; it feeds steps 2 to 7. The small corpus
    is the first half of the sentences filtered with ``small_min_freq``: its vocabulary is a strict subset,
    which is what the transfer of step 8 needs. Also used by the ``corpora`` fixture of the tests.
    """
    tokens = load_tokens()
    full = filter_freq(tokens, PARAMS["min_freq"])
    small = filter_freq(tokens[: len(tokens) // 2], PARAMS["small_min_freq"])
    return full, small


def query_words(vocab_counts, n):
    """Deterministic set of ``n`` query words for step 6.

    Words are ranked by decreasing frequency (ties broken alphabetically). The first half are the most
    frequent words; the second half are taken at regular ranks, so that rare words are queried too.
    """
    ranked = [w for w, _ in sorted(vocab_counts.items(), key=lambda x: (-x[1], x[0]))]
    half = n // 2
    step = max(1, len(ranked) // (2 * half))
    return ranked[:half] + ranked[half * step:: step][:n - half]


def save_coo(path, m):
    """Save a sparse matrix in COO form (keys row, col, data, shape); read back by ``load_csr`` in the tests."""
    m = m.tocoo()
    np.savez_compressed(path, row=m.row, col=m.col, data=m.data, shape=np.array(m.shape))


def build_sinr(matrix_coo, dictionary):
    """Build a SINr object the way users do (pickle of (dict, matrix) + load_from_cooc_pkl).

    ``load_from_cooc_pkl`` builds the cooccurrence graph and drops isolated nodes, so the vocabulary of the
    model (``get_vocabulary``) can be smaller than ``dictionary``: 4,074 words instead of 4,075 here.
    """
    with tempfile.NamedTemporaryFile(suffix=".pk", delete=False) as f:
        pickle.dump((dictionary, matrix_coo), f)
        path = f.name
    try:
        return ge.SINr.load_from_cooc_pkl(path)
    finally:
        os.remove(path)


def cooc_pmi(sentences, window):
    """Cooccurrence dictionary and PMI-filtered matrix of ``sentences`` (used for the small corpus, step 8)."""
    c = Cooccurrence()
    c.fit(sentences, window=window)
    return c.dictionary, pmi_filter(c.matrix)


def detect(model):
    """Louvain on one thread with a fixed seed: reproducible with a given networkit version only (step 4)."""
    nk.engineering.setNumberOfThreads(1)
    nk.engineering.setSeed(PARAMS["seed"], False)
    return model.detect_communities(gamma=PARAMS["gamma"], par="none", inspect=False)


def dim_json(in_dim):
    """(value, word) pairs of the interpreters of a dimension, as JSON-friendly lists (step 6)."""
    return [[float(v), o] for v, o in in_dim.get_interpreters()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "sinr": sinr.__version__, "networkit": nk.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "python": platform.python_version(),
        "params": PARAMS,
    }

    # 1. extract_text on a small VRT, with three settings (default, no lemmatization with lemma_pos, stop words
    #    kept). The VRT is decompressed to a temporary file because extract_text reads a path.
    #    -> extract_text.json.gz (test_extract_text)
    with tempfile.TemporaryDirectory() as tmp:
        vrt = Path(tmp) / "sample.vrt"
        with gzip.open(DATA / "oanc_sample.vrt.gz", "rt", encoding="utf-8") as f:
            vrt.write_text(f.read(), encoding="utf-8")
        extracted = {
            "default_minfreq2": extract_text(str(vrt), min_freq=2),
            "no_lemma_lemma_pos": extract_text(str(vrt), min_freq=2, lemmatize=False, with_lemma_pos=True),
            "stopwords_kept": extract_text(str(vrt), min_freq=1, stop_words=True, min_length_word=1),
        }
    with gzip.open(OUT / "extract_text.json.gz", "wt", encoding="utf-8") as f:
        json.dump(extracted, f)

    # 2. Cooccurrence matrices (raw, one per window) and PMI filtering of the graph_window matrix. The dictionary
    #    is the same for every window, so only the one of graph_window is saved.
    #    -> cooc_w2.npz, cooc_w5.npz, cooc_dictionary.json (test_cooccurrence), cooc_w5_pmi.npz (test_pmi_filter)
    full, small = corpus_sentences()
    for w in PARAMS["windows"]:
        c = Cooccurrence()
        c.fit(full, window=w)
        save_coo(OUT / f"cooc_w{w}.npz", c.matrix)
        if w == PARAMS["graph_window"]:
            dictionary = c.dictionary
            pmi_mat = pmi_filter(c.matrix)
            save_coo(OUT / f"cooc_w{w}_pmi.npz", pmi_mat)
    (OUT / "cooc_dictionary.json").write_text(json.dumps(dictionary))

    # 3. Graph built by load_from_cooc_pkl (after compaction of isolated nodes). The graph itself is not saved,
    #    only a summary: node and edge counts, total weight, weighted degree of each node, and the vocabulary.
    #    -> graph.npz, graph_vocab.json (test_graph)
    model = build_sinr(pmi_mat, dictionary)
    g = model.get_cooc_graph()
    vocab = model.get_vocabulary()  # index -> word after compaction
    deg = np.array([g.weightedDegree(u) for u in range(g.upperNodeIdBound())])
    np.savez_compressed(OUT / "graph.npz", weighted_degree=deg,
                        n_nodes=g.numberOfNodes(), n_edges=g.numberOfEdges(), total_weight=g.totalEdgeWeight())
    (OUT / "graph_vocab.json").write_text(json.dumps(vocab))

    # 4. Louvain partition. It is not tested (Louvain depends on the networkit version): the sinr_model fixture
    #    of the tests re-injects it, so that steps 5 to 8 are compared on the same communities.
    #    -> partition.npy, and n_communities in meta.json
    communities = detect(model)
    np.save(OUT / "partition.npy", np.asarray(communities.getVector(), dtype=np.int64))
    meta["n_communities"] = communities.numberOfSubsets()

    # 5. Node Recall and Node Predominance matrices (words x communities).
    #    -> nr.npz (test_nr), np.npz (test_np)
    model.extract_embeddings(communities)
    save_coo(OUT / "nr.npz", model.get_nr())
    save_coo(OUT / "np.npz", model.get_np())

    # 6. SINrVectors queries on n_query_words words (query_words) and n_query_dims evenly spaced dimensions:
    #    nearest neighbours (raw kneighbors output and most_similar), stereotypes and descriptors of words and of
    #    dimensions, top-5 dimensions and community of each word.
    #    -> queries.json.gz (test_most_similar, test_topk_dims_and_membership, test_obj_stereotypes_descriptors,
    #       test_dim_stereotypes_descriptors)
    vec = ge.ModelBuilder(model, "ref", n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).with_all().build()
    counts = Counter(w for s in full for w in s)
    qwords = [w for w in query_words(counts, PARAMS["n_query_words"]) if w in set(vocab)]
    qdims = list(range(0, vec.get_number_of_dimensions(), max(1, vec.get_number_of_dimensions() // PARAMS["n_query_dims"])))[: PARAMS["n_query_dims"]]
    queries = {"words": qwords, "dims": qdims, "neighbors": {}, "obj_stereotypes": {}, "obj_descriptors": {},
               "dim_stereotypes": {}, "dim_descriptors": {}, "topk_dims": {}, "community": {}}
    for w in qwords:
        idx = vec._get_index(w)
        dist, nbr = vec.neighbors.kneighbors(vec.vectors[idx, :], return_distance=True)
        queries["neighbors"][w] = {"idx": nbr.ravel().tolist(), "dist": dist.ravel().tolist(),
                                   "most_similar": vec.most_similar(w)["neighbors "]}
        queries["obj_stereotypes"][w] = vec.get_obj_stereotypes(w, topk_dim=5, topk_val=5)
        queries["obj_descriptors"][w] = vec.get_obj_descriptors(w, topk_dim=5, topk_val=5)
        queries["topk_dims"][w] = [int(d) for d in vec.get_topk_dims(w, topk=5)]
        queries["community"][w] = int(vec.get_community_membership(w))
    for d in qdims:
        queries["dim_stereotypes"][d] = dim_json(vec.get_dimension_stereotypes_idx(d, topk=10))
        queries["dim_descriptors"][d] = dim_json(vec.get_dimension_descriptors_idx(d, topk=10))
    with gzip.open(OUT / "queries.json.gz", "wt", encoding="utf-8") as f:
        json.dump(queries, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 7. Post-processing of vectors. Each operation modifies the vectors in place, so each one starts from a
    #    fresh InterpretableWordsModelBuilder.
    #    -> sparsify_k10.npz (test_sparsify), binarize.npz (test_binarize),
    #       dim_filter.npz and dim_filter_membership.npy (test_remove_communities_dim_nnz)
    v = ge.InterpretableWordsModelBuilder(model, "s", n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).build()
    v.sparsify(PARAMS["sparsify_k"])
    save_coo(OUT / f"sparsify_k{PARAMS['sparsify_k']}.npz", v.vectors)
    v = ge.InterpretableWordsModelBuilder(model, "b", n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).build()
    v.binarize()
    save_coo(OUT / "binarize.npz", v.vectors)
    v = ge.InterpretableWordsModelBuilder(model, "f", n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).build()
    v.remove_communities_dim_nnz(threshold_min=PARAMS["dim_nnz_min"])
    save_coo(OUT / "dim_filter.npz", v.vectors)
    np.save(OUT / "dim_filter_membership.npy", np.asarray(v.community_membership, dtype=np.int64))

    # 8. Transfer of the communities of the big (full) model to the small corpus. Two paths are recorded:
    #    - by hand: label transfer, NR/NP of the small model and matching of the communities
    #      (small_partition, src_to_tgt, tgt_to_src);
    #    - in one call: transfert_sinr, which returns the small-corpus vectors on the big-model dimensions.
    #    The matching bug #147 of v1.4.2 is captured in these outputs (two wrong columns in transfer_vectors).
    #    -> transfer.json (test_transfer_partition_and_matching, test_transfer_vocab_and_membership),
    #       transfer_vectors.npz (test_transfer_vectors_regression)
    small_dict, small_pmi = cooc_pmi(small, PARAMS["graph_window"])
    big = ge.InterpretableWordsModelBuilder(model, "big", n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).build()
    small_sinr = build_sinr(small_pmi, small_dict)
    small_sinr._transfert_communities_labels(big.get_communities_as_labels_sets())
    small_sinr.extract_embeddings()
    small_vec = ge.InterpretableWordsModelBuilder(small_sinr, "small", n_jobs=1, n_neighbors=PARAMS["n_neighbors"]).build()
    src_to_tgt, tgt_to_src = big.get_matching_communities(small_vec)
    transferred = big.transfert_sinr(build_sinr(small_pmi, small_dict), n_neighbors=PARAMS["n_neighbors"], n_jobs=1)
    save_coo(OUT / "transfer_vectors.npz", transferred.vectors)
    (OUT / "transfer.json").write_text(json.dumps({
        "vocab": list(transferred.vocab),
        "community_membership": [int(c) for c in transferred.community_membership],
        "small_partition": [int(c) for c in small_sinr.get_communities().getVector()],
        "src_to_tgt": [int(x) for x in src_to_tgt],
        "tgt_to_src": [int(x) for x in tgt_to_src],
        "n_src_without_match": int(sum(1 for x in src_to_tgt if x == -1)),
    }))

    # Versions and parameters, written last so that n_communities (step 4) is included.
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(json.dumps(meta, indent=2))
    print(f"Fixtures written in {OUT} ({total / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
