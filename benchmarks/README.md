# Benchmarks

Time and extra memory of each stage of the SINr pipeline, to measure the effect of the performance
work (e.g. #148) against the v1.4.2 reference.

## Running

```bash
# first run for a scale: builds the cached inputs from a local VRT corpus (benchmarks/.cache, not versioned)
PYTHONPATH=. python benchmarks/run.py --scale M --vrt /path/to/OANC_raw.vrt --label my-branch
# later runs reuse the cache (identical inputs for every version measured)
PYTHONPATH=. python benchmarks/run.py --scale S --label my-branch --repeat 3
PYTHONPATH=. python benchmarks/run.py --scale M --label my-branch --stages most_similar,sparsify
# comparison table
python benchmarks/report.py --scale M --baseline v1.4.2 --labels v1.4.2,my-branch
```

- **Scales**: `S` = OANC, 1 sentence out of 20 (quick check, about 2 min); `M` = full OANC;
  `L` = BNC, 1 sentence out of 8. Parameters in `SCALES` (`run.py`).
- Each stage runs in a separate subprocess with a timeout. The reported time is the best of
  `--repeat` runs; it excludes imports and the loading of inputs.
- **Memory** = peak RSS during the stage minus RSS once its inputs are loaded (`VmHWM`, Linux),
  i.e. the extra memory needed by the stage, C/C++ allocations included.
- Workloads: `most_similar` = 1,000 random words; `stereotypes` = `get_obj_stereotypes_and_descriptors`
  on 200 words; `eval_similarity` = 3,000 random pairs (no download); `dist_ratio` with a fixed seed;
  `transfer` = communities of the full model transferred to the first half of the corpus;
  `varnn` = `scores_varnn` between the full model and the transferred one.

## Reference: v1.4.2

Machine: 8 CPUs, 15 GB RAM (Linux). Time / extra memory.

**Scale S** — OANC : 44,770 sentences, 164,661 tokens, vocabulary 3,780, 187,866 edges (PMI), 195 communities (window 5, min_freq 10, gamma 2).

| Stage | v1.4.2 |
|---|---|
| extract_text | 3.2 s / 158 Mo |
| cooccurrence | 53 ms / 6 Mo |
| pmi_filter | 52 ms / 41 Mo |
| graph | 69 ms / 18 Mo |
| louvain | 18 ms / 0 Mo |
| nfm | 432 ms / 27 Mo |
| build_vectors | 1 ms / 1 Mo |
| most_similar | 12.9 s / 10 Mo |
| stereotypes | 2.0 s / 0 Mo |
| eval_similarity | 357 ms / 1 Mo |
| sparsify | 250 ms / 3 Mo |
| dim_filter | 128 ms / 11 Mo |
| dist_ratio | 531 ms / 1 Mo |
| transfer | 422 ms / 26 Mo |
| varnn | 59.0 s / 16 Mo |

*Environment (v1.4.2): Python 3.11.18, numpy 1.26.4, scipy 1.14.1, scikit-learn 1.5.2, networkit 11.0.1, 8 CPUs; 2026-12-23 12:35.*

**Scale M** — OANC : 960,001 sentences, 4,087,026 tokens, vocabulary 17,365, 2,632,460 edges (PMI), 1,445 communities (window 5, min_freq 20, gamma 10).

| Stage | v1.4.2 |
|---|---|
| extract_text | 76.3 s / 3495 Mo |
| cooccurrence | 1.8 s / 110 Mo |
| pmi_filter | 662 ms / 636 Mo |
| graph | 934 ms / 238 Mo |
| louvain | 177 ms / 1 Mo |
| nfm | 6.5 s / 392 Mo |
| build_vectors | 8 ms / 0 Mo |
| most_similar | 36.9 s / 158 Mo |
| stereotypes | 26.1 s / 0 Mo |
| eval_similarity | 959 ms / 3 Mo |
| sparsify | 15.7 s / 5 Mo |
| dim_filter | 13.1 s / 383 Mo |
| dist_ratio | 36.7 s / 1 Mo |
| transfer | 6.8 s / 555 Mo |
| varnn | 13.7 min / 21 Mo |

*Environment (v1.4.2): Python 3.11.18, numpy 1.26.4, scipy 1.14.1, scikit-learn 1.5.2, networkit 11.0.1, 8 CPUs; 2026-12-23 12:40.*

**Scale L** — BNC : 523,201 sentences, 4,147,126 tokens, vocabulary 16,275, 3,800,867 edges (PMI), 3,435 communities (window 5, min_freq 20, gamma 30).

| Stage | v1.4.2 |
|---|---|
| extract_text | 66.7 s / 2276 Mo |
| cooccurrence | 3.0 s / 177 Mo |
| pmi_filter | 979 ms / 959 Mo |
| graph | 1.3 s / 339 Mo |
| louvain | 329 ms / 1 Mo |
| nfm | 9.1 s / 562 Mo |
| build_vectors | 17 ms / 47 Mo |
| most_similar | 67.5 s / 285 Mo |
| stereotypes | 43.0 s / 0 Mo |
| eval_similarity | 962 ms / 96 Mo |
| sparsify | 14.2 s / 6 Mo |
| dim_filter | 50.0 s / 853 Mo |
| dist_ratio | 2.5 min / 1 Mo |
| transfer | 12.4 s / 1149 Mo |
| varnn | 26.3 min / 27 Mo |

*Environment (v1.4.2): Python 3.11.18, numpy 1.26.4, scipy 1.14.1, scikit-learn 1.5.2, networkit 11.0.1, 8 CPUs; 2026-12-23 13:01.*

## Reading

- **Training is fast**: cooccurrence (Cython), graph construction, Louvain and NFM take 15 s in total
  on 4M tokens. The removal of Cython (#148) must simply not be slower.
- **Using the model is slow**: neighbors (37 to 67 ms per `most_similar`), interpretation
  (`stereotypes`: 0.2 s per word on L), `dist_ratio` (2.5 min) and above all **VarNN (14 to 26 min)**,
  which is the basis of diachrony: the first targets of the performance work (vocabulary index,
  column access, k-NN by sparse matrix product, vectorized VarNN).
- **Memory is dominated by `extract_text`** (3.5 GB for a 733 MB VRT, read entirely): it prevents a
  larger scale on this machine (streaming the VRT would fix it). Then come the transfer (1.1 GB, deep copy of the model) and
  the filtering of dimensions (853 MB, densification).

## Comparing two versions

`ab.py` runs the stages of two versions in turn (the order alternates between rounds), so that both
run under the same machine load; `compare_outputs.py` computes the outputs of every stage with each
version and compares them element by element.

```bash
python benchmarks/ab.py --old ../sinr-v1.4.2 --new . --scale M --rounds 2 --out ab_M.json
PYTHONHASHSEED=0 PYTHONPATH=../sinr-v1.4.2 python benchmarks/compare_outputs.py dump --scale M --out old.pk
PYTHONHASHSEED=0 PYTHONPATH=. python benchmarks/compare_outputs.py dump --scale M --out new.pk
python benchmarks/compare_outputs.py diff old.pk new.pk
```

### 1.5.0-dev against v1.4.2 (same environment: Python 3.11, numpy 1.26, networkit 11.0.1)

`results/ab_v1.4.2_vs_v1.5.0-dev_{S,M,L}.json`. The machine was loaded by another job during the
measures: absolute times are higher than in the tables above, but both versions ran under the same
load. Differences within about ±10 % on stages whose code did not change are noise.

| Stage | M: v1.4.2 → 1.5.0-dev | L: v1.4.2 → 1.5.0-dev |
|---|---|---|
| cooccurrence | 2.16 s → 1.32 s (×1.64) | 3.53 s → 1.69 s (×2.09) |
| transfer | 7.29 s → 7.08 s (×1.03) | 12.0 s → 10.5 s (×1.15) |
| other stages | ×0.92 to ×1.25 (noise) | ×0.95 to ×1.21 (noise) |
| total (without VarNN) | 4.3 min → 4.1 min | 6.0 min → 6.0 min |

Outputs on S and M are bit-for-bit identical (co-occurrence, PMI, graph, Louvain, NR/NP,
most_similar, stereotypes, evaluations, sparsify, dimension filter, VarNN on S), except the
transferred vectors on M: 492 values (0.022 %) differ because of the fix of #147. With the latest
dependencies (numpy 2.5, networkit 11.3), sparsify and stereotypes only differ by items tied at the
boundary of a top-k (numpy 2.x breaks ties differently in argpartition).

### Word lookups, nearest neighbors and VarNN (#163)

`results/ab_lot2_M.json` (2 rounds) and `results/ab_lot2_varnn_M.json` (1 round): the branch of #163
against the one of #162, scale M, Python 3.11, numpy 1.26, idle machine. Best round of each version.

| Stage | Before | After | Speed-up | Peak memory |
|---|---|---|---|---|
| varnn | 837.8 s | 40.0 s | ×21 | 21 MB → 231 MB |
| most_similar (1,000 queries) | 39.9 s | 1.8 s | ×22 | 168 MB → 54 MB |
| eval_similarity | 0.95 s | 0.23 s | ×4.2 | 15 MB → 40 MB |
| stereotypes, sparsify, dim_filter, dist_ratio | | | ×1.0 | unchanged |

Outputs of `compare_outputs.py dump --varnn` are identical, except the VarNN score (0.548910 →
0.548913): neighbors with a similarity of 0 are now taken by increasing index. A saved model of
scale M (NR) takes 51.8 MB instead of 103.3 MB.

### Sparsify, dimension filter and reading of dimensions (#165)

`results/ab_lot2b_M.json`: the branch of #165 against the one of #163, scale M, 2 rounds, idle machine.

| Stage | Before | After | Speed-up | Peak memory |
|---|---|---|---|---|
| stereotypes | 25.3 s | 0.40 s | ×63 | 0.4 MB → 14 MB |
| sparsify | 15.8 s | 0.71 s | ×22 | 4.5 MB → 130 MB |
| dim_filter (threshold of the benchmark, no dimension removed) | 12.4 s | 0.08 s | ×159 | 383 MB → 103 MB |
| dist_ratio | 37.3 s | 3.07 s | ×12 | 0.5 MB → 15 MB |

With `remove_communities_dim_nnz(threshold_max=2000)`, which keeps 772 of 1,445 dimensions: 12.0 s → 0.03 s,
with identical vectors, communities and membership. All outputs of `compare_outputs.py dump` are identical.

### Reading the corpus line by line (#167)

`results/ab_extract_M.json` and `ab_extract_L.json`: the branch of #167 against the one of #165, 2 rounds, idle
machine.

| Scale | Before | After | Peak memory |
|---|---|---|---|
| M (OANC, 733 MB VRT) | 68.1 s | 14.2 s | 3,496 MB → 261 MB |
| L (BNC sample) | 61.6 s | 12.7 s | 2,276 MB → 195 MB |

The remaining memory is the output (the documents). The output is identical to the previous version with the default
options and with `with_lemma_pos`, exceptions, `lemmatize=False`, `en="tagging"` and `stop_words=True` on M, and
for 288 combinations of options on the test sample.
