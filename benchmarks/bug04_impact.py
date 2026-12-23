"""Impact of the v1.4.2 matching of communities (#147) on the transfer and diachrony notebooks.

Usage (from the repository root)::

    PYTHONPATH=. python benchmarks/bug04_impact.py

Compares, on the same models, the transfer computed with the v1.4.2 matching (re-implemented below)
and with the fixed one. Uses the data of ``notebooks/`` (TransfertExample, DiachronyExample).
"""
import logging
import warnings

import networkit as nk
import numpy as np
from scipy.stats import spearmanr

import sinr.graph_embeddings as ge

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
NB = "notebooks/"
BIG = NB + "oanc_extracted_min_freq20_max_freq5900_prct_sampling1_matrix.pkl"
SMALL = NB + "oanc_extracted_min_freq50_max_freq3000_prct_sampling08_matrix.pkl"


def matching_v142(self, sinr_vector):
    """get_matching_communities of v1.4.2 (with the bug #147)."""
    src = self.get_communities_as_labels_sets()
    tgt = sinr_vector.get_communities_as_labels_sets()
    l = [-1] * len(src)
    for i, a in enumerate(src):
        for j, b in enumerate(tgt):
            if a & b:
                l[i] = j
    t = [-1] * len(tgt)
    for idx, val in enumerate(l):
        t[val] = idx
    return l, t


FIXED = ge.SINrVectors.get_matching_communities


def transfer(big, small_path, buggy):
    ge.SINrVectors.get_matching_communities = matching_v142 if buggy else FIXED
    try:
        return big.transfert_sinr(ge.SINr.load_from_cooc_pkl(small_path), n_neighbors=11, n_jobs=1)
    finally:
        ge.SINrVectors.get_matching_communities = FIXED


def compare(name, big, small_path):
    old, new = transfer(big, small_path, True), transfer(big, small_path, False)
    assert list(old.vocab) == list(new.vocab)
    diff = (old.vectors - new.vectors).tocsc()
    cols = np.flatnonzero(np.diff(diff.indptr))
    rows = np.unique(diff.indices)
    moved = abs(old.vectors - new.vectors).sum() / 2
    print(f"\n## {name}")
    print(f"- big model: {big.vectors.shape[0]} words, {big.vectors.shape[1]} dimensions; "
          f"transferred: {new.vectors.shape[0]} words")
    print(f"- dimensions that differ: {cols.tolist()}")
    print(f"- words whose vector differs: {rows.size} ({100 * rows.size / new.vectors.shape[0]:.2f} %)")
    print(f"- NR mass on the wrong dimension: {moved:.2f} (total {new.vectors.sum():.0f}, "
          f"{100 * moved / new.vectors.sum():.3f} %)")
    return old, new


def change_norms(m1, m2):
    shared = sorted(set(m1.vocab) & set(m2.vocab))
    i1 = {w: i for i, w in enumerate(m1.vocab)}
    i2 = {w: i for i, w in enumerate(m2.vocab)}
    d = m2.vectors[[i2[w] for w in shared]] - m1.vectors[[i1[w] for w in shared]]
    return shared, np.sqrt(np.asarray(d.multiply(d).sum(axis=1)).ravel())


def main():
    nk.engineering.setSeed(0, False)
    print("# Impact of the matching bug (#147)")

    # TransfertExample.ipynb: model on the OANC sample (gamma 80), transferred to the small sample
    sinr = ge.SINr.load_from_cooc_pkl(BIG)
    sinr.detect_communities(gamma=80, inspect=False)
    sinr.extract_embeddings()
    model = ge.InterpretableWordsModelBuilder(sinr, "modele", n_jobs=1, n_neighbors=11).build()
    compare("TransfertExample (OANC gamma 80 -> small OANC sample)", model, SMALL)

    # DiachronyExample.ipynb: BNC reference model, two OANC samples transferred, change norms
    bnc = ge.SINrVectors(NB + "sinrvec_bnc")
    bnc.load()
    o1, n1 = compare("DiachronyExample, period 1 (BNC -> OANC min_freq 20)", bnc, BIG)
    o2, n2 = compare("DiachronyExample, period 2 (BNC -> OANC min_freq 50)", bnc, SMALL)
    words, old_norms = change_norms(o1, o2)
    _, new_norms = change_norms(n1, n2)
    changed = np.abs(old_norms - new_norms) > 1e-12
    top_old = set(np.array(words)[np.argsort(-old_norms)[:100]])
    top_new = set(np.array(words)[np.argsort(-new_norms)[:100]])
    print("\n## Diachrony (change norms between the two periods, shared vocabulary)")
    print(f"- shared words: {len(words)}; norm changed for {changed.sum()} words "
          f"({100 * changed.mean():.2f} %), max absolute difference {np.abs(old_norms - new_norms).max():.4f}")
    print(f"- Spearman correlation old/new norms: {spearmanr(old_norms, new_norms).correlation:.6f}")
    print(f"- top-100 most changed words: {len(top_old & top_new)} in common")
    if changed.any():
        idx = np.argsort(-np.abs(old_norms - new_norms))[:10]
        print("- most affected words: " + ", ".join(f"{words[i]} ({old_norms[i]:.3f} -> {new_norms[i]:.3f})"
                                                     for i in idx if changed[i]))


if __name__ == "__main__":
    main()
