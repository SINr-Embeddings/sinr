"""Compute the outputs of every stage of SINr on a benchmark scale, to compare two versions of the code.

Usage (from the root of the version to evaluate, the cache of ``benchmarks/run.py`` must exist)::

    PYTHONHASHSEED=0 PYTHONPATH=. python <path>/compare_outputs.py dump --scale M --out outputs_new.pk \
        --cache /path/to/benchmarks/.cache
    python benchmarks/compare_outputs.py diff outputs_old.pk outputs_new.pk

The same inputs are used by both versions: cached tokens, PMI matrices and Louvain partition. Louvain is
also re-run (1 thread, fixed seed) to check that community detection is unchanged.
"""
import argparse
import gzip
import hashlib
import logging
import pickle
import random
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp

SEED = 42
N_SIMILAR, N_STEREO, N_PAIRS = 300, 200, 3000
SCALES = {"S": {"min_freq": 10, "window": 5, "gamma": 2, "sparsify_k": 50, "dim_nnz_min": 50},
          "M": {"min_freq": 20, "window": 5, "gamma": 10, "sparsify_k": 50, "dim_nnz_min": 50},
          "L": {"min_freq": 20, "window": 5, "gamma": 30, "sparsify_k": 50, "dim_nnz_min": 50}}


def csr(m):
    m = sp.csr_matrix(m, dtype=np.float64)
    m.sum_duplicates()
    m.eliminate_zeros()
    m.sort_indices()
    return m


def make_partition(vector):
    import networkit as nk
    p = nk.Partition(len(vector))
    p.setUpperBound(int(vector.max()) + 1)
    for u, c in enumerate(vector):
        p.addToSubset(int(c), u)
    return p


def dump(scale, cache, out, with_varnn):
    import networkit as nk
    import sinr
    import sinr.graph_embeddings as ge
    import sinr.text.evaluate as ev
    from sinr.text.cooccurrence import Cooccurrence
    from sinr.text.pmi import pmi_filter
    from sinr.text.preprocess import extract_text
    from sklearn.utils import Bunch

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    d, p, res = Path(cache) / scale, SCALES[scale], {"sinr": sinr.__version__}

    sents = extract_text(str(d / "sample.vrt"), min_freq=p["min_freq"])
    res["extract_text"] = hashlib.md5("\n".join(" ".join(s) for s in sents).encode()).hexdigest()
    with gzip.open(d / "tokens.txt.gz", "rt", encoding="utf-8") as f:
        tokens = [line.split() for line in f]
    c = Cooccurrence()
    c.fit(tokens, window=p["window"])
    res["cooc_dictionary"] = c.dictionary
    res["cooc"] = csr(c.matrix)
    with open(d / "cooc.pk", "rb") as f:
        res["pmi"] = csr(pmi_filter(pickle.load(f)[1]))

    model = ge.SINr.load_from_cooc_pkl(str(d / "cooc_pmi.pk"))
    res["graph_vocab"] = list(model.get_vocabulary())
    res["graph"] = csr(nk.algebraic.adjacencyMatrix(model.get_cooc_graph(), matrixType="sparse"))
    nk.setNumberOfThreads(1)
    nk.engineering.setSeed(SEED, False)
    res["louvain"] = np.asarray(model.detect_communities(gamma=p["gamma"], inspect=False, par="none").getVector())

    model.extract_embeddings(make_partition(np.load(d / "partition.npy")))
    res["nr"] = csr(model.get_nr())
    res["np"] = csr(model.get_np()) if model.get_np() is not None else None
    vec = ge.InterpretableWordsModelBuilder(model, "cmp", n_jobs=1, n_neighbors=21).build()
    words = random.Random(SEED).sample(list(vec.vocab), N_SIMILAR)
    res["most_similar"] = {}
    for w in words:
        r = vec.most_similar(w)
        r = r.get("neighbors", r.get("neighbors ")) if isinstance(r, dict) else r
        res["most_similar"][w] = [(o, float(s)) for o, s in r]
    res["stereotypes"] = {w: vec.get_obj_stereotypes_and_descriptors(w, topk_dim=5, topk_val=5)
                          for w in words[:N_STEREO]}
    rng = random.Random(SEED)
    voc = list(vec.vocab)
    X = np.array([[rng.choice(voc), rng.choice(voc)] for _ in range(N_PAIRS)], dtype=object)
    res["eval_similarity"] = float(ev.eval_similarity(vec, Bunch(X=X, y=np.array([rng.random() for _ in X])),
                                                      print_missing=False))
    random.seed(SEED)
    res["dist_ratio"] = float(ev.dist_ratio(vec))

    for name, op in [("sparsify", lambda v: v.sparsify(p["sparsify_k"])),
                     ("dim_filter", lambda v: v.remove_communities_dim_nnz(threshold_min=p["dim_nnz_min"]))]:
        v = ge.InterpretableWordsModelBuilder(model, name, n_jobs=1, n_neighbors=21).build()
        op(v)
        res[name] = csr(v.vectors)

    small = ge.SINr.load_from_cooc_pkl(str(d / "cooc_small_pmi.pk"))
    t = vec.transfert_sinr(small, n_neighbors=21, n_jobs=1)
    res["transfer_vocab"] = list(t.vocab)
    res["transfer"] = csr(t.vectors)
    if with_varnn:
        res["varnn"] = float(ev.scores_varnn(vec, t, k=25))
    with open(out, "wb") as f:
        pickle.dump(res, f)


def describe_sparse(a, b):
    if a.shape != b.shape:
        return f"shapes differ {a.shape} / {b.shape}"
    diff = abs(a - b)
    pattern = (a != 0).astype(int) - (b != 0).astype(int)
    pattern.eliminate_zeros()
    if diff.nnz == 0:
        return f"identical ({a.nnz} non-zeros)"
    rows = np.unique(diff.tocoo().row)
    return (f"{diff.nnz} entries differ ({100 * diff.nnz / max(a.nnz, 1):.3f} %) in {rows.size} rows, "
            f"{pattern.nnz} in the sparsity pattern, max abs diff {diff.max():.3g}")


def a_is_none(a, b):
    return a is None and b is None


def diff(old_path, new_path):
    with open(old_path, "rb") as f:
        old = pickle.load(f)
    with open(new_path, "rb") as f:
        new = pickle.load(f)
    print(f"| Output | {old['sinr']} vs {new['sinr']} |\n|---|---|")
    for key in old:
        if key == "sinr" or key not in new or a_is_none(old[key], new[key]):
            continue
        a, b = old[key], new[key]
        if sp.issparse(a):
            msg = describe_sparse(a, b)
        elif isinstance(a, np.ndarray):
            msg = "identical" if np.array_equal(a, b) else f"{(a != b).sum()} / {a.size} values differ"
        elif isinstance(a, float):
            msg = "identical" if a == b else f"{a:.6f} -> {b:.6f} (diff {b - a:+.2e})"
        elif key == "most_similar":
            same = sum(a[w] == b[w] for w in a)
            same_set = sum({o for o, _ in a[w]} == {o for o, _ in b[w]} for w in a)
            maxd = max(abs(sa - sb) for w in a for (_, sa), (_, sb) in zip(a[w], b[w]))
            msg = (f"{same}/{len(a)} identical lists, {same_set}/{len(a)} identical neighbour sets, "
                   f"max similarity diff {maxd:.2e}")
        elif key == "stereotypes":
            same = sum(a[w] == b[w] for w in a)
            msg = f"{same}/{len(a)} identical"
        else:
            msg = "identical" if a == b else "differ"
        print(f"| {key} | {msg} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--scale", default="M", choices=SCALES)
    d.add_argument("--cache", default=str(Path(__file__).parent / ".cache"))
    d.add_argument("--out", required=True)
    d.add_argument("--varnn", action="store_true")
    c = sub.add_parser("diff")
    c.add_argument("old")
    c.add_argument("new")
    args = ap.parse_args()
    if args.cmd == "dump":
        dump(args.scale, args.cache, args.out, args.varnn)
    else:
        diff(args.old, args.new)
