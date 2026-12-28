# History

## 1.5.0 (unreleased)

SINr becomes a pure Python package: no compiler is needed anymore, and `pip install sinr` works on Linux, macOS and
Windows with Python 3.10 to 3.13.

### Upgrading from 1.4.x

- **Python 3.10 or later** and **networkit 11.0 or later** are required (Python 3.9 and networkit 9 are no longer
  supported).
- **`SINr.extract_embeddings` no longer computes NP by default** (`compute_np=False`): `get_np()`, `with_np()` and
  `OnlyGraphModelBuilder` compute it on first use, from NR and the weighted degrees (same values up to rounding,
  2.5e-15 at most). Pass `compute_np=True` to compute it with NR as before; read NP with `get_np()`, not the `np`
  attribute, which stays `None` until then (#175).
- **On macOS before 26**, install with `pip install --only-binary networkit sinr`: networkit 11.2.2 and later have
  macOS wheels for macOS 26 only, and fail to build from source without `libomp`.
- **The optional features have their own extras.** `pip install sinr` installs the core (graph, co-occurrence,
  PMI, embeddings, interpretability). Add the extras you need:

  | Extra | For | Installs |
  |---|---|---|
  | `text` | `sinr.text.preprocess` | spaCy (the language model is still downloaded with `python -m spacy download`) |
  | `eval` | classification and dataset helpers of `sinr.text.evaluate` | pandas, xgboost |
  | `viz` | `sinr.viz`, plots of `sinr.text.evaluate` and `sinr.text.diachrony` | matplotlib |
  | `all` | everything above | |

  Using a feature without its extra raises an `ImportError` that names the extra to install, e.g.
  `pip install "sinr[text]"`.
- **The community transfer gives different results** where 1.4.x was wrong (#147, see Fixed below):
  `transfert_sinr` and the embeddings trained from transferred communities may change. On a sample of OANC,
  0.022 % of the values of the transferred model change; apart from ties (next item), all other outputs are
  identical to 1.4.2.
- **Ties are broken by index in every top-k selection** (#161): `sparsify`, `get_topk_dims`, stereotypes,
  descriptors, DistRatio and the analogy helpers keep, between equal values, the dimension or word of lowest index.
  1.4.x chose among equal values in an order that depended on the numpy version, so that these outputs differed
  between numpy 1.x and 2.x; they are now the same with any version. The selected values do not change, but the
  selected dimensions or words may: ties are frequent, e.g. on a sample of OANC, `get_topk_dims(word, 5)` returns
  other dimensions, with the same values, for 59 % of the words.
- **Nearest neighbors are computed by a product of normalized vectors** instead of scikit-learn's
  `NearestNeighbors` (#163). `most_similar` gives the same neighbors and similarities; between equal similarities,
  neighbors are ordered by index, and the queried object itself is excluded (before, the first neighbor was dropped,
  which could be another object with the same vector). VarNN uses the same neighbors: on a sample of OANC, the
  mean score changes by 2.5e-06, from neighbors with a similarity of 0. `most_similar` takes an optional `topn`.
- **Saved models are about half as large**: `save()` no longer stores a `NearestNeighbors` object with a copy of
  the vectors (#163). A model saved by 1.5.0 and loaded with 1.4.x needs `model.set_vectors(model.vectors)` there
  before `most_similar`. Models saved by 1.4.x load as before. `SINrVectors.neighbors` is deprecated.
- A word missing from the vocabulary raises `WordNotInVocabularyError`, which is both a `KeyError` and the
  `ValueError` raised before; `word in model` tells whether a word is in the vocabulary (#163).
- joblib is no longer a dependency.
- `fetch_SimLex` raises `ValueError` on an unknown dataset name (it failed later with an unrelated error).
- `clf_fit` creates a new `xgboost.XGBClassifier` at each call when no classifier is given (the default was created
  once, at import time).

### Fixed

- `SINr.run()` passed the graph as the `gamma` parameter of Louvain: it now detects communities with the given
  `gamma` and returns the model (#146).
- Community transfer (`get_matching_communities`, `transfert_sinr`): the matching between the communities of two
  models iterated over unordered sets, so that a community could be projected on a wrong one, and the numbering of
  the transferred communities depended on the run. It now uses a contingency table and is deterministic (#147).
- With networkit 11.1 or later, the graph built from a co-occurrence matrix missed nodes, which broke the pipeline
  with `ValueError: matmul: dimension mismatch` (#149).
- On Windows, corpora, evaluation datasets and word2vec files were read with the system encoding instead of UTF-8,
  so that `extract_text` failed on UTF-8 corpora (#160).
- `remove_communities_dim_nnz` now filters the NP matrix too, which stayed with all its dimensions and was no longer
  aligned with the vectors (#165).
- `SINr.add_edges_from_sentences` dropped every word with a non-ASCII character (`été`, `société`), and added
  weights at another scale than the co-occurrence matrix: 1 per co-occurrence with an OOV word instead of 2. It now
  keeps accented words, accepts tokenized sentences (lists of words, as `extract_text` returns them) or a
  `tokenizer`, and adds the weights `sinr.text.cooccurrence` would give; it logs instead of printing (#177).
- `SINr.extract_embeddings` passed `n_jobs` as the `compute_np` argument of the NFM computation, so that NFM (NP and
  NR side by side) could not be computed and `with_embeddings_nfm()` always raised `NoEmbeddingExtractedException`.
  `extract_embeddings(merge=True)` computes it, and `get_nfm()` computes it on first use (#175).
- `SINrVectors.get_value_dim_per_word` returned `True` instead of the value of the word on the dimension; it is now
  a deprecated alias of `get_value_obj_dim`, which reads the value without densifying the row (#173).
- `SINr._transfert_communities_labels` no longer has a `refine` parameter: `refine=True` called a method that does
  not exist and raised `AttributeError` (#171).
- Bugs found by static analysis (#155): an error that was never raised in `fetch_SimLex`, a comparison with NaN that
  was always true in `dim_nnz_thresholds`, mutable default arguments in `vectorizer`, `clf_score` and
  `extract_text`, an invalid escape sequence in `fetch_analogy`.

### Performance

Measured on a sample of OANC, compared with 1.4.2 (see `benchmarks/README.md`):

- `extract_text`: 14 s and 261 MB instead of 68 s and 3.5 GB for a 733 MB VRT file, as the corpus is read line by
  line and each distinct word is stored once (#167).
- Co-occurrence matrix: 1.6 to 2.1 times faster, in NumPy instead of Cython (#148).
- Installation in a new virtual environment: 8 s and 345 MB for the core instead of 40 s and 1.5 GB, with no
  compilation (#150).
- `import sinr.graph_embeddings`: 0.72 s instead of 1.19 s, as optional dependencies are imported on first use.
- VarNN (`scores_varnn`, `varnn_across_models`): 40 s instead of 14 min, as neighbors are computed by blocks of
  words (#163).
- Interpretability and post-processing (#165): stereotypes and descriptors 63 times faster, DistRatio 12 times
  (3 s instead of 37 s), `sparsify` 22 times (0.7 s instead of 16 s, it was quadratic in the vocabulary),
  `remove_communities_dim_nnz` 0.03 s instead of 12 s, without densifying the matrix (383 MB peak before).
- `most_similar`: 1.8 ms instead of 40 ms per query; `eval_similarity` and the analogy helpers: 4 times faster, with
  a dictionary of the vocabulary instead of `list.index` (#163).

### Development

- Packaging with `pyproject.toml` (PEP 621, hatchling); `requirements.txt`, `build.py` and the Cython module are
  removed (#148, #150).
- Releases are published by GitHub Actions with PyPI trusted publishing (#150).
- Non-regression tests against the outputs of 1.4.2, and a benchmark suite to compare two versions (#145).
- CI on Linux, macOS and Windows, with the minimal versions of the dependencies, and linters (ruff, codespell) with
  pre-commit (#156).

## Earlier versions

See the [GitHub releases](https://github.com/SINr-Embeddings/sinr/releases) for 1.4.2 and earlier versions.

## 0.1.0 (2022-02-08)

- First release on PyPI.
