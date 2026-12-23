## Development/Editable install for SINr

SINr is pure Python: no compiler, conda or poetry is needed.

```bash
git clone https://github.com/SINr-Embeddings/sinr.git
cd sinr
python -m venv .venv && source .venv/bin/activate   # or a conda environment with Python >= 3.10
pip install -e ".[all,dev]"                         # editable install, all extras and test tools
python -m spacy download en_core_web_sm             # only for sinr.text.preprocess and its tests
pytest
```

Extras: `text` (spaCy), `eval` (pandas, xgboost), `viz` (matplotlib), `docs` (Sphinx), `dev` (pytest, ruff, build), `all` (text + eval + viz).

To build the documentation: `pip install -e ".[all,docs]"`, then `cd docs && sphinx-build -b html source _build/html`.

To build the package: `python -m build` produces `dist/sinr-X.Y.Z-py3-none-any.whl` and the sdist.
The version is read from `sinr/__init__.py`.

(optional) In a notebook, use `autoreload`:

```python
%load_ext autoreload
%autoreload 2
```
