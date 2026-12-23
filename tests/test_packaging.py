"""Optional dependencies (#150): sinr imports without its extras, and says which extra is missing."""
import subprocess
import sys
from pathlib import Path

import pytest

from sinr._optional import LazyModule, require

ROOT = Path(__file__).resolve().parents[1]


def test_require_names_the_extra():
    with pytest.raises(ImportError, match=r"pip install 'sinr\[eval\]'"):
        require("sinr_missing_module", "eval")


def test_lazy_module_imports_on_first_use():
    lazy = LazyModule("json", "eval")
    assert lazy.dumps([1]) == "[1]"
    with pytest.raises(ImportError, match=r"sinr\[viz\]"):
        LazyModule("sinr_missing_module", "viz").plot


def test_core_import_does_not_load_optional_dependencies():
    code = ("import sys, sinr.graph_embeddings, sinr.text.cooccurrence, sinr.text.pmi, sinr.text.preprocess, "
            "sinr.text.evaluate, sinr.text.diachrony, sinr.viz; "
            "print(','.join(m for m in ('spacy', 'xgboost') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
