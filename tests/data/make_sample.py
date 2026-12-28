"""Build the small test corpus used by the regression tests from a full OANC VRT file.

This script is NOT run by the test suite. It documents how ``tests/data/oanc_sample.vrt.gz``
and ``tests/data/oanc_sample_tokens.txt.gz`` were produced, so that they can be rebuilt.

Usage::

    python tests/data/make_sample.py /path/to/OANC_raw.vrt

Sampling: one sentence (``<s>...</s>`` block) every ``STEP`` sentences over the whole file,
so that the sample covers the various documents of the OANC rather than a single one.
The VRT sample kept in the repository is the first ``N_VRT`` sampled sentences (used to test
``extract_text``); the tokenized sample is ``extract_text`` applied to all sampled sentences.
"""
import gzip
import sys
from pathlib import Path

STEP = 40
N_VRT = 2000
HERE = Path(__file__).parent
HEADER = '<text id="oanc-sample" filename="OANC_raw.txt" register="news" language="en">\n'


def sample_sentences(vrt_path, step):
    """Yield every ``step``-th sentence block (list of lines, including <s> and </s>)."""
    block, idx = None, 0
    with open(vrt_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("<s>"):
                block = [line]
            elif line.startswith("</s>"):
                if block is not None:
                    block.append(line)
                    if idx % step == 0:
                        yield block
                    idx += 1
                block = None
            elif block is not None:
                block.append(line)


def main(vrt_path):
    full_sample = HERE / "_oanc_sample_full.vrt"  # temporary, not versioned
    n = 0
    with open(full_sample, "w", encoding="utf-8") as full, \
            gzip.open(HERE / "oanc_sample.vrt.gz", "wt", encoding="utf-8") as small:
        full.write(HEADER)
        small.write(HEADER)
        for block in sample_sentences(vrt_path, STEP):
            full.writelines(block)
            if n < N_VRT:
                small.writelines(block)
            n += 1
    print(f"{n} sentences sampled")

    from sinr.text.preprocess import extract_text
    sentences = extract_text(str(full_sample), min_freq=1)
    with gzip.open(HERE / "oanc_sample_tokens.txt.gz", "wt", encoding="utf-8") as out:
        for s in sentences:
            out.write(" ".join(s) + "\n")
    print(f"{len(sentences)} tokenized sentences, {sum(map(len, sentences))} tokens")
    full_sample.unlink()


if __name__ == "__main__":
    main(sys.argv[1])
