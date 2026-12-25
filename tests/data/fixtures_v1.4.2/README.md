# Regression fixtures (SINr v1.4.2)

This folder holds **fixtures**: outputs of SINr v1.4.2, computed once and then frozen.
`tests/test_regression.py` recomputes each stage of the pipeline with the current code and compares
the result with these files. A difference means that the behaviour of SINr has changed since v1.4.2.

These files are data, not pytest fixtures. The pytest fixtures (`corpora`, `sinr_model`, `vectors`,
`queries`, `transfer`) are functions in `tests/test_regression.py` that load these files.

## How they are produced

Every file of this folder is written by [`tests/make_fixtures.py`](../../make_fixtures.py). The script
runs SINr v1.4.2 on the OANC sample of `tests/data` (see [`../README.md`](../README.md)), in eight
numbered steps. The same numbers appear as comments in `main()` and in the table below.

The corpora are built by `corpus_sentences()` from `oanc_sample_tokens.txt.gz`:

- the *full* corpus keeps the words seen at least `min_freq=5` times (4,075 words);
- the *small* corpus is the first half of the sentences, with `small_min_freq=8`. It is used only by
  the transfer step (step 8).

`meta.json` records the library versions and every parameter. These parameters are the `PARAMS`
dictionary of `make_fixtures.py`; `tests/test_regression.py` imports it, so that both scripts always use
the same values.

## Content

All the sparse matrices are stored in COO form by `save_coo()` (`np.savez_compressed` with the keys
`row`, `col`, `data` and `shape`). The tests read them back with `load_csr()`.

| Step of `make_fixtures.py` | File | SINr function | Content | Test |
|---|---|---|---|---|
| 1. `extract_text` | `extract_text.json.gz` | `extract_text` | Sentences extracted from `oanc_sample.vrt.gz` with three settings: `default_minfreq2`, `no_lemma_lemma_pos`, `stopwords_kept` | `test_extract_text` |
| 2. Co-occurrence and PMI | `cooc_dictionary.json` | `Cooccurrence` | word → index dictionary of the full corpus (4,075 words) | `test_cooccurrence` |
| 2. Co-occurrence and PMI | `cooc_w2.npz`, `cooc_w5.npz` | `Cooccurrence.fit` | Raw co-occurrence matrices, windows 2 and 5 (4,075 × 4,075, upper triangular, no diagonal) | `test_cooccurrence` |
| 2. Co-occurrence and PMI | `cooc_w5_pmi.npz` | `pmi_filter` | Window-5 matrix after PMI filtering; every later step starts from it | `test_pmi_filter` |
| 3. Graph | `graph.npz` | `SINr.load_from_cooc_pkl` | Graph summary: number of nodes (4,074, isolated nodes removed), number of edges, total weight, weighted degree of each node | `test_graph` |
| 3. Graph | `graph_vocab.json` | `get_vocabulary` | Vocabulary of the graph (node index → word) | `test_graph` |
| 4. Partition | `partition.npy` | `detect_communities` | Louvain partition (`gamma=2`, seed 42, one thread): community of each node. Not tested; re-injected by the `sinr_model` fixture | – |
| 5. NR / NP | `nr.npz`, `np.npz` | `extract_embeddings` | Node Recall and Node Predominance matrices (4,074 words × 304 communities) | `test_nr`, `test_np` |
| 6. Queries | `queries.json.gz` | `SINrVectors` methods | Answers to queries for 20 words and 10 dimensions: neighbours and distances, `most_similar`, stereotypes and descriptors of words and of dimensions, top-5 dimensions, community of each word | `test_most_similar`, `test_topk_dims_and_membership`, `test_obj_stereotypes_descriptors`, `test_dim_stereotypes_descriptors` |
| 7. Post-processing | `sparsify_k10.npz` | `sparsify(10)` | Vectors that keep only their 10 largest values | `test_sparsify` |
| 7. Post-processing | `binarize.npz` | `binarize()` | Binarized vectors | `test_binarize` |
| 7. Post-processing | `dim_filter.npz`, `dim_filter_membership.npy` | `remove_communities_dim_nnz(threshold_min=5)` | Vectors and community memberships after the filtering of dimensions | `test_remove_communities_dim_nnz` |
| 8. Transfer | `transfer_vectors.npz` | `transfert_sinr` | Small-corpus vectors (1,546 words) projected on the 304 dimensions of the full model | `test_transfer_vectors_regression` |
| 8. Transfer | `transfer.json` | `get_matching_communities` | Vocabulary, memberships and partition of the small model; `src_to_tgt` and `tgt_to_src` matchings; number of unmatched source communities | `test_transfer_partition_and_matching`, `test_transfer_vocab_and_membership` |
| End of `main()` | `meta.json` | – | Versions (SINr, Python, numpy, scipy, scikit-learn, networkit), `PARAMS`, number of communities (304) | – |

## What the comparison tolerates

The comparison is exact wherever v1.4.2 is deterministic. It tolerates three things:

- **Louvain**: the partition depends on the networkit version. The tests therefore do not run Louvain again.
  They re-inject `partition.npy`, and everything downstream is compared against it.
- **Ties in top-k selections**: numpy 2.x breaks ties differently in `argpartition`. Top-k selections
  (dimensions, stereotypes, descriptors, `sparsify`) are compared up to ties. Their values must be equal,
  but items tied at the boundary of the top-k may differ.
- **Community ids of the transfer**: in v1.4.2 they depend on the order of Python sets, which varies from
  one process to another. They are compared up to a relabelling.

## Known bug frozen here

The fixtures reproduce v1.4.2 with its bugs. `transfer_vectors.npz` contains the error of
`get_matching_communities` (#147): two dimensions of the transferred vectors are wrong.
`test_transfer_vectors_regression` excludes these two columns. `test_transfer_matching_is_consistent`
checks the expected result without using the fixtures; it is marked as a strict `xfail` until #147 is fixed.

## Regenerating

Do not regenerate these files to make a failing test pass: they are the reference. Regenerate them only
when a change of behaviour is intended, and explain the change in the PR. Use the reference environment
recorded in `meta.json`, with SINr v1.4.2 compiled with Cython, and run from the repository root:

```bash
PYTHONPATH=. python tests/make_fixtures.py
```

A new reference version should go into a new folder (`fixtures_vX.Y.Z`), with `FIX` updated in
`tests/test_regression.py` and `OUT` in `tests/make_fixtures.py`.
