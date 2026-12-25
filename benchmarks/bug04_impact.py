"""Impact of the v1.4.2 matching of communities (#147) on the transfer and diachrony notebooks.

Usage (from the repository root)::

    PYTHONPATH=. python benchmarks/bug04_impact.py

Compares, on the same models, the transfer computed with the v1.4.2 matching (re-implemented below)
and with the fixed one. Uses the data of ``notebooks/`` (TransfertExample, DiachronyExample).

How the transfer works, and where the bug acts:

1. ``transfert_sinr`` copies the communities of the big model onto the graph of the small corpus
   (``_transfert_communities_labels``) and extracts the small model's embeddings: each dimension of the
   small model is a community of the small graph.
2. ``get_matching_communities`` pairs each community of the small model with a community of the big one.
3. ``_get_vectors_using_self_space`` moves every value of the small model to the dimension of the big
   model given by that pairing.

So a wrong pairing moves values to the wrong dimension of the big model. The steps before it do not
change, so the vocabulary and the rows of the transferred matrix are the same with both matchings,
and only the column of some values differs.

The script prints a Markdown report: the dimensions and words affected, and the share of the NR mass
moved. For DiachronyExample, it also checks whether the ranking of the words that changed most between
the two periods depends on the matching.
"""
import logging
import warnings

import networkit as nk
import numpy as np
from scipy.stats import spearmanr

import sinr.graph_embeddings as ge

# The transfer logs every step and networkit/scipy emit warnings: keep only the report on stdout.
logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

# Co-occurrence matrices shipped with the notebooks. Going by their file names, BIG has the larger vocabulary
# (min_freq 20, all the sentences) and SMALL the reduced one (min_freq 50, 80 % of the sentences).
NB = "notebooks/"
BIG = NB + "oanc_extracted_min_freq20_max_freq5900_prct_sampling1_matrix.pkl"
SMALL = NB + "oanc_extracted_min_freq50_max_freq3000_prct_sampling08_matrix.pkl"


def matching_v142(self, sinr_vector):
    """get_matching_communities of v1.4.2 (with the bug #147), kept verbatim apart from the names.

    It has two defects:

    - a source community is paired with the *last* target community it shares a word with, not the one
      it shares the most words with;
    - a source community with no counterpart has ``l[i] == -1``, so the second loop writes ``t[-1] = i``:
      the last target community is paired with it, overwriting its correct pairing.
    """
    src = self.get_communities_as_labels_sets()
    tgt = sinr_vector.get_communities_as_labels_sets()
    # l[i]: target community paired with source community i (last overlapping one), -1 if none
    l = [-1] * len(src)
    for i, a in enumerate(src):
        for j, b in enumerate(tgt):
            if a & b:
                l[i] = j
    # t[j]: inverse pairing. When l[idx] == -1, this assigns the last target community (bug).
    t = [-1] * len(tgt)
    for idx, val in enumerate(l):
        t[val] = idx
    return l, t


FIXED = ge.SINrVectors.get_matching_communities


def transfer(big, small_path, buggy):
    """Transfer the small corpus into the space of `big`, with the v1.4.2 matching if `buggy`.

    The matching is swapped by patching the class method, so the rest of the transfer is the code of this
    branch in both cases. The small SINr object is reloaded each time because the transfer modifies it.
    """
    ge.SINrVectors.get_matching_communities = matching_v142 if buggy else FIXED
    try:
        return big.transfert_sinr(ge.SINr.load_from_cooc_pkl(small_path), n_neighbors=11, n_jobs=1)
    finally:
        ge.SINrVectors.get_matching_communities = FIXED


def compare(name, big, small_path):
    """Print how much the transferred vectors differ between the two matchings and return both models."""
    old, new = transfer(big, small_path, True), transfer(big, small_path, False)
    # Only the matching differs, so the two models have the same words in the same order (see the docstring
    # of the module): comparing the matrices row by row compares the same words.
    assert list(old.vocab) == list(new.vocab)
    diff = (old.vectors - new.vectors).tocsc()
    # In CSC format, column j holds diff.indptr[j + 1] - diff.indptr[j] values: the dimensions that differ
    # are the non-empty columns.
    cols = np.flatnonzero(np.diff(diff.indptr))
    # The words whose vector differs are the rows that hold a non-zero value.
    rows = np.unique(diff.indices)
    # A value put on the wrong dimension appears twice in |old - new|: on the dimension it was moved to and on
    # the one it should be on. Dividing by 2 gives the mass that was moved.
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
    """Norm of the change of each word between two models projected into the same space.

    This is the measure of semantic change of DiachronyExample: for each word in both vocabularies,
    the Euclidean norm of (vector in m2 - vector in m1). Returns the sorted shared words and their norms.
    """
    shared = sorted(set(m1.vocab) & set(m2.vocab))
    # The two models do not have the same vocabulary: map each shared word to its row in each model.
    i1 = {w: i for i, w in enumerate(m1.vocab)}
    i2 = {w: i for i, w in enumerate(m2.vocab)}
    d = m2.vectors[[i2[w] for w in shared]] - m1.vectors[[i1[w] for w in shared]]
    # Row-wise Euclidean norm of a sparse matrix: sqrt of the sum of the squared values of each row
    return shared, np.sqrt(np.asarray(d.multiply(d).sum(axis=1)).ravel())


def main():
    # Fixed seed so that Louvain finds the same communities at each run
    nk.engineering.setSeed(0, False)
    print("# Impact of the matching bug (#147)")

    # TransfertExample.ipynb: model on the OANC sample (gamma 80), transferred to the small sample
    sinr = ge.SINr.load_from_cooc_pkl(BIG)
    sinr.detect_communities(gamma=80, inspect=False)
    sinr.extract_embeddings()
    model = ge.InterpretableWordsModelBuilder(sinr, "modele", n_jobs=1, n_neighbors=11).build()
    compare("TransfertExample (OANC gamma 80 -> small OANC sample)", model, SMALL)

    # DiachronyExample.ipynb: BNC reference model, two OANC samples transferred, change norms.
    # Each OANC sample stands for one period; both are projected into the BNC space so they can be compared.
    bnc = ge.SINrVectors(NB + "sinrvec_bnc")
    bnc.load()
    o1, n1 = compare("DiachronyExample, period 1 (BNC -> OANC min_freq 20)", bnc, BIG)
    o2, n2 = compare("DiachronyExample, period 2 (BNC -> OANC min_freq 50)", bnc, SMALL)
    # Change norms between the two periods, computed with the v1.4.2 matching (old) and the fixed one (new).
    # Both calls sort the same shared vocabulary, so `words` is valid for both arrays of norms.
    words, old_norms = change_norms(o1, o2)
    _, new_norms = change_norms(n1, n2)
    # Words whose change norm differs beyond floating-point noise
    changed = np.abs(old_norms - new_norms) > 1e-12
    # The notebook reads the words that changed most: compare the 100 largest norms with both matchings
    top_old = set(np.array(words)[np.argsort(-old_norms)[:100]])
    top_new = set(np.array(words)[np.argsort(-new_norms)[:100]])
    print("\n## Diachrony (change norms between the two periods, shared vocabulary)")
    print(f"- shared words: {len(words)}; norm changed for {changed.sum()} words "
          f"({100 * changed.mean():.2f} %), max absolute difference {np.abs(old_norms - new_norms).max():.4f}")
    # Rank correlation: does the matching change the order of the words by amount of change?
    print(f"- Spearman correlation old/new norms: {spearmanr(old_norms, new_norms).correlation:.6f}")
    print(f"- top-100 most changed words: {len(top_old & top_new)} in common")
    if changed.any():
        # The 10 words whose change norm differs most between the two matchings
        idx = np.argsort(-np.abs(old_norms - new_norms))[:10]
        print("- most affected words: " + ", ".join(f"{words[i]} ({old_norms[i]:.3f} -> {new_norms[i]:.3f})"
                                                     for i in idx if changed[i]))


if __name__ == "__main__":
    main()
