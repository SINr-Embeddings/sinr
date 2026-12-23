"""Generate the reference outputs ("fixtures") used by the regression tests.

Run ONCE with the reference version of SINr (v1.4.2, Cython build), from the repository root::

    PYTHONPATH=. python tests/make_fixtures.py

The outputs are written in ``tests/data/fixtures_v1.4.2`` and must then be considered frozen:
the regression tests (``tests/test_regression.py``) compare the current code against them.
Regenerate only on purpose (e.g. an intended change of behaviour), and document why.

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

# Parameters shared with tests/test_regression.py (imported from there)
PARAMS = dict(
    min_freq=5,          # frequency threshold applied to the tokenized sample
    small_min_freq=8,    # frequency threshold for the "small" corpus used for transfer
    windows=[2, 5],      # cooccurrence windows
    graph_window=5,      # window of the matrix used to build the graph (after PMI filtering)
    gamma=2,             # Louvain resolution (~300 communities on the sample)
    seed=42,
    n_neighbors=21,
    sparsify_k=10,
    dim_nnz_min=5,
    n_query_words=20,
    n_query_dims=10,
)


def load_tokens():
    with gzip.open(DATA / "oanc_sample_tokens.txt.gz", "rt", encoding="utf-8") as f:
        return [line.split() for line in f]


def filter_freq(sentences, min_freq):
    counts = Counter(w for s in sentences for w in s)
    out = [[w for w in s if counts[w] >= min_freq] for s in sentences]
    return [s for s in out if len(s) > 1]


def corpus_sentences():
    """Full and "small" (first half) corpora, frequency filtered."""
    tokens = load_tokens()
    full = filter_freq(tokens, PARAMS["min_freq"])
    small = filter_freq(tokens[: len(tokens) // 2], PARAMS["small_min_freq"])
    return full, small


def query_words(vocab_counts, n):
    """Deterministic set of query words: the most frequent ones + words at regular frequency ranks."""
    ranked = [w for w, _ in sorted(vocab_counts.items(), key=lambda x: (-x[1], x[0]))]
    half = n // 2
    step = max(1, len(ranked) // (2 * half))
    return ranked[:half] + ranked[half * step:: step][:n - half]


def save_coo(path, m):
    m = m.tocoo()
    np.savez_compressed(path, row=m.row, col=m.col, data=m.data, shape=np.array(m.shape))


def build_sinr(matrix_coo, dictionary):
    """Build a SINr object the way users do (pickle of (dict, matrix) + load_from_cooc_pkl)."""
    with tempfile.NamedTemporaryFile(suffix=".pk", delete=False) as f:
        pickle.dump((dictionary, matrix_coo), f)
        path = f.name
    try:
        return ge.SINr.load_from_cooc_pkl(path)
    finally:
        os.remove(path)


def cooc_pmi(sentences, window):
    c = Cooccurrence()
    c.fit(sentences, window=window)
    return c.dictionary, pmi_filter(c.matrix)


def detect(model):
    nk.engineering.setNumberOfThreads(1)
    nk.engineering.setSeed(PARAMS["seed"], False)
    return model.detect_communities(gamma=PARAMS["gamma"], par="none", inspect=False)


def dim_json(in_dim):
    return [[float(v), o] for v, o in in_dim.get_interpreters()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "sinr": sinr.__version__, "networkit": nk.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "python": platform.python_version(),
        "params": PARAMS,
    }

    # 1. extract_text on a small VRT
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

    # 2. Cooccurrence matrices (raw) and PMI filtering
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

    # 3. Graph built by load_from_cooc_pkl (after compaction of isolated nodes)
    model = build_sinr(pmi_mat, dictionary)
    g = model.get_cooc_graph()
    vocab = model.get_vocabulary()  # index -> word after compaction
    deg = np.array([g.weightedDegree(u) for u in range(g.upperNodeIdBound())])
    np.savez_compressed(OUT / "graph.npz", weighted_degree=deg,
                        n_nodes=g.numberOfNodes(), n_edges=g.numberOfEdges(), total_weight=g.totalEdgeWeight())
    (OUT / "graph_vocab.json").write_text(json.dumps(vocab))

    # 4. Partition (stored, re-injected by the tests)
    communities = detect(model)
    np.save(OUT / "partition.npy", np.asarray(communities.getVector(), dtype=np.int64))
    meta["n_communities"] = communities.numberOfSubsets()

    # 5. NR / NP
    model.extract_embeddings(communities)
    save_coo(OUT / "nr.npz", model.get_nr())
    save_coo(OUT / "np.npz", model.get_np())

    # 6. SINrVectors queries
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

    # 7. Post-processing of vectors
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

    # 8. Transfer of the communities of the big model to a small corpus (the matching bug #147 is captured here)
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

    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(json.dumps(meta, indent=2))
    print(f"Fixtures written in {OUT} ({total / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
