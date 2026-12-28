# Test data

| File | Content | Produced by |
|---|---|---|
| `oanc_sample.vrt.gz` | 2,000 sentences in VRT format (spaCy annotations, 10 columns) | `make_sample.py` |
| `oanc_sample_tokens.txt.gz` | 24,613 tokenized sentences (114k tokens, lemmas, default `extract_text` filters, `min_freq=1`), one sentence per line | `make_sample.py` |
| `fixtures_v1.4.2/` | Reference outputs of SINr v1.4.2, frozen (see `meta.json` for versions and parameters) | `../make_fixtures.py` |

**Source**: one sentence out of 40 of the preprocessed Open American National Corpus (OANC) VRT
used by the SINr team (`OANC_raw.vrt`, 1.73M sentences). The OANC is distributed without
licensing restrictions (https://anc.org/data/oanc/).

**Reference environment** for the fixtures: Python 3.11, numpy 1.26.4, scipy 1.14.1,
scikit-learn 1.5.2, networkit 11.0.1, SINr v1.4.2 compiled with Cython 0.29.37.

Do not regenerate the fixtures unless a change of behaviour is intended; document it in the PR.
