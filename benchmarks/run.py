"""Benchmarks of the SINr pipeline: time and peak memory per stage.

Usage (from the repository root)::

    PYTHONPATH=. python benchmarks/run.py --vrt /path/to/OANC_raw.vrt --scale S --label v1.4.2
    PYTHONPATH=. python benchmarks/run.py --scale M --label my-branch --stages cooccurrence,graph

Each stage runs in its own subprocess, with a timeout, on inputs cached in ``benchmarks/.cache/<scale>``
(not versioned). Inputs are produced once by the ``prepare`` step, and reused as-is, so that two
versions of the code are measured on exactly the same data. Results are written to
``benchmarks/results/<label>_<scale>.json``.

Memory: ``peak_mb`` is the peak RSS during the stage minus the RSS once its inputs are loaded (Linux:
VmHWM reset through /proc/self/clear_refs), so it accounts for C/C++ allocations (networkit, Cython),
unlike tracemalloc. It is the extra memory the stage needs on top of its inputs.
"""
import argparse
import gzip
import json
import os
import pickle
import platform
import random
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
SCALES = {
    # corpus: VRT expected with --vrt; step: one sentence out of `step`; min_freq: threshold on lemmas
    "S": dict(corpus="OANC", step=20, min_freq=10, window=5, gamma=2, sparsify_k=50, dim_nnz_min=20),
    "M": dict(corpus="OANC", step=1, min_freq=20, window=5, gamma=10, sparsify_k=50, dim_nnz_min=50),
    "L": dict(corpus="BNC", step=8, min_freq=20, window=5, gamma=30, sparsify_k=50, dim_nnz_min=50),
}
N_MOST_SIMILAR = 1000
N_SIM_PAIRS = 3000
N_STEREOTYPES = 200
SEED = 0
STAGES = ["extract_text", "cooccurrence", "pmi_filter", "graph", "louvain", "nfm", "build_vectors",
          "most_similar", "stereotypes", "eval_similarity", "sparsify", "dim_filter", "dist_ratio",
          "transfer", "varnn"]


def cache_dir(scale):
    d = ROOT / ".cache" / scale
    d.mkdir(parents=True, exist_ok=True)
    return d


def _proc_status_mb(field):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) / 1024  # kB
    except OSError:
        pass
    return None


def reset_peak_rss():
    """Reset the peak RSS (VmHWM) of the process (Linux >= 4.0); no-op elsewhere."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def current_rss_mb():
    rss = _proc_status_mb("VmRSS")
    return rss if rss is not None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def peak_rss_mb():
    # ru_maxrss is NOT used on Linux: it survives execve, so a subprocess would inherit its parent's peak.
    hwm = _proc_status_mb("VmHWM")
    return hwm if hwm is not None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ------------------------------------------------------------------ preparation (cached inputs)
def prepare(scale, vrt):
    """Build the cached inputs of every stage, with the code currently installed."""
    from tests.data.make_sample import HEADER, sample_sentences
    from sinr.text.preprocess import extract_text
    from sinr.text.cooccurrence import Cooccurrence
    from sinr.text.pmi import pmi_filter
    import sinr.graph_embeddings as ge
    import networkit as nk

    p, d = SCALES[scale], cache_dir(scale)
    if not (d / "sample.vrt").exists():
        with open(d / "sample.vrt", "w", encoding="utf-8") as f:
            f.write(HEADER)
            for block in sample_sentences(vrt, p["step"]):
                f.writelines(block)
    if not (d / "tokens.txt.gz").exists():
        sents = extract_text(str(d / "sample.vrt"), min_freq=p["min_freq"])
        with gzip.open(d / "tokens.txt.gz", "wt", encoding="utf-8") as f:
            f.writelines(" ".join(s) + "\n" for s in sents if len(s) > 1)
    sents = load_tokens(scale)
    if not (d / "cooc.pk").exists():
        c = Cooccurrence(); c.fit(sents, window=p["window"])
        with open(d / "cooc.pk", "wb") as f:
            pickle.dump((c.dictionary, c.matrix), f)
        with open(d / "cooc_pmi.pk", "wb") as f:
            pickle.dump((c.dictionary, pmi_filter(c.matrix)), f)
        half = sents[: len(sents) // 2]
        c2 = Cooccurrence(); c2.fit(half, window=p["window"])
        with open(d / "cooc_small_pmi.pk", "wb") as f:
            pickle.dump((c2.dictionary, pmi_filter(c2.matrix)), f)
    if not (d / "partition.npy").exists():
        m = ge.SINr.load_from_cooc_pkl(str(d / "cooc_pmi.pk"))
        nk.engineering.setSeed(SEED, False)
        com = m.detect_communities(gamma=p["gamma"], inspect=False)
        np.save(d / "partition.npy", np.asarray(com.getVector(), dtype=np.int64))
    info = describe(scale)
    (d / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def load_tokens(scale):
    with gzip.open(cache_dir(scale) / "tokens.txt.gz", "rt", encoding="utf-8") as f:
        return [line.split() for line in f]


def describe(scale):
    d = cache_dir(scale)
    sents = load_tokens(scale)
    with open(d / "cooc_pmi.pk", "rb") as f:
        dic, pmi = pickle.load(f)
    part = np.load(d / "partition.npy")
    return {"vrt_mb": round((d / "sample.vrt").stat().st_size / 1e6, 1), "sentences": len(sents),
            "tokens": sum(map(len, sents)), "vocabulary": len(dic), "pmi_edges": int(pmi.nnz),
            "graph_nodes": int(part.size), "communities": int(part.max() + 1), **SCALES[scale]}


# ------------------------------------------------------------------ helpers for stages
def make_partition(vector):
    import networkit as nk
    p = nk.Partition(len(vector))
    p.setUpperBound(int(vector.max()) + 1)
    for u, c in enumerate(vector):
        p.addToSubset(int(c), u)
    return p


def sinr_model(scale, with_embeddings=True):
    import sinr.graph_embeddings as ge
    m = ge.SINr.load_from_cooc_pkl(str(cache_dir(scale) / "cooc_pmi.pk"))
    if with_embeddings:
        m.extract_embeddings(make_partition(np.load(cache_dir(scale) / "partition.npy")))
    return m


def vectors(scale, model=None):
    import sinr.graph_embeddings as ge
    model = model or sinr_model(scale)
    return ge.InterpretableWordsModelBuilder(model, "bench", n_jobs=-1, n_neighbors=21).build()


def query_words(vec, n):
    rng = random.Random(SEED)
    return rng.sample(list(vec.vocab), min(n, len(vec.vocab)))


# ------------------------------------------------------------------ stages
# Each stage returns (setup, run): setup() loads the inputs (not measured) and returns a state,
# run(state) is the measured part.
def stage_extract_text(scale):
    from sinr.text.preprocess import extract_text
    p = SCALES[scale]
    return (lambda: None), (lambda _: extract_text(str(cache_dir(scale) / "sample.vrt"), min_freq=p["min_freq"]))


def stage_cooccurrence(scale):
    from sinr.text.cooccurrence import Cooccurrence
    def run(sents):
        c = Cooccurrence(); c.fit(sents, window=SCALES[scale]["window"])
    return (lambda: load_tokens(scale)), run


def stage_pmi_filter(scale):
    from sinr.text.pmi import pmi_filter
    def setup():
        with open(cache_dir(scale) / "cooc.pk", "rb") as f:
            return pickle.load(f)[1]
    return setup, pmi_filter


def stage_graph(scale):
    import sinr.graph_embeddings as ge
    return (lambda: None), (lambda _: ge.SINr.load_from_cooc_pkl(str(cache_dir(scale) / "cooc_pmi.pk")))


def stage_louvain(scale):
    import networkit as nk
    def run(m):
        nk.engineering.setSeed(SEED, False)
        m.detect_communities(gamma=SCALES[scale]["gamma"], inspect=False)
    return (lambda: sinr_model(scale, with_embeddings=False)), run


def stage_nfm(scale):
    def setup():
        return sinr_model(scale, with_embeddings=False), make_partition(np.load(cache_dir(scale) / "partition.npy"))
    return setup, (lambda s: s[0].extract_embeddings(s[1]))


def stage_build_vectors(scale):
    return (lambda: sinr_model(scale)), (lambda m: vectors(scale, m))


def stage_most_similar(scale):
    def setup():
        v = vectors(scale)
        return v, query_words(v, N_MOST_SIMILAR)
    return setup, (lambda s: [s[0].most_similar(w) for w in s[1]])


def stage_stereotypes(scale):
    def setup():
        v = vectors(scale)
        return v, query_words(v, N_STEREOTYPES)
    return setup, (lambda s: [s[0].get_obj_stereotypes_and_descriptors(w, topk_dim=5, topk_val=5) for w in s[1]])


def stage_eval_similarity(scale):
    from sklearn.utils import Bunch
    import sinr.text.evaluate as ev
    def setup():
        v = vectors(scale)
        rng = random.Random(SEED)
        voc = list(v.vocab)
        X = np.array([[rng.choice(voc), rng.choice(voc)] for _ in range(N_SIM_PAIRS)], dtype=object)
        return v, Bunch(X=X, y=np.array([rng.random() for _ in range(N_SIM_PAIRS)]))
    return setup, (lambda s: ev.eval_similarity(s[0], s[1], print_missing=False))


def stage_sparsify(scale):
    return (lambda: vectors(scale)), (lambda v: v.sparsify(SCALES[scale]["sparsify_k"]))


def stage_dim_filter(scale):
    return (lambda: vectors(scale)), (lambda v: v.remove_communities_dim_nnz(threshold_min=SCALES[scale]["dim_nnz_min"]))


def stage_dist_ratio(scale):
    import sinr.text.evaluate as ev
    def run(v):
        random.seed(SEED)
        ev.dist_ratio(v)
    return (lambda: vectors(scale)), run


def stage_transfer(scale):
    import sinr.graph_embeddings as ge
    def setup():
        return vectors(scale), ge.SINr.load_from_cooc_pkl(str(cache_dir(scale) / "cooc_small_pmi.pk"))
    return setup, (lambda s: s[0].transfert_sinr(s[1], n_neighbors=21))


def stage_varnn(scale):
    import sinr.graph_embeddings as ge
    import sinr.text.evaluate as ev
    def setup():
        big = vectors(scale)
        small = ge.SINr.load_from_cooc_pkl(str(cache_dir(scale) / "cooc_small_pmi.pk"))
        return big, big.transfert_sinr(small, n_neighbors=21)
    return setup, (lambda s: ev.scores_varnn(s[0], s[1], k=25))


def run_stage(name, scale):
    """Executed in a subprocess: prints one JSON line with the measures."""
    import logging
    logging.disable(logging.CRITICAL)
    setup, run = globals()[f"stage_{name}"](scale)
    state = setup()
    reset_peak_rss()
    rss_before = current_rss_mb()
    t0 = time.perf_counter()
    run(state)
    elapsed = time.perf_counter() - t0
    print("@@RESULT@@" + json.dumps({"stage": name, "seconds": round(elapsed, 3),
                                     "peak_mb": round(max(0.0, peak_rss_mb() - rss_before), 1),
                                     "rss_before_mb": round(rss_before, 1)}))


def versions():
    out = {"python": platform.python_version(), "machine": platform.processor() or platform.machine(),
           "cpus": os.cpu_count()}
    for mod in ["sinr", "numpy", "scipy", "sklearn", "networkit"]:
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            out[mod] = f"unavailable ({e.__class__.__name__})"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=SCALES, default="S")
    ap.add_argument("--vrt", help="full VRT file (only needed to build the cache)")
    ap.add_argument("--label", default="current")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per stage")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--_stage", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._stage:
        run_stage(args._stage, args.scale)
        return
    if not (cache_dir(args.scale) / "partition.npy").exists():
        if not args.vrt:
            sys.exit("No cached inputs for this scale: pass --vrt to build them.")
        prepare(args.scale, args.vrt)

    results = {"label": args.label, "scale": args.scale, "data": describe(args.scale), "versions": versions(),
               "date": time.strftime("%Y-%m-%d %H:%M"), "stages": {}}
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT.parent), os.environ.get("PYTHONPATH", "")]))
    for name in args.stages.split(","):
        runs = []
        for _ in range(args.repeat):
            try:
                proc = subprocess.run([sys.executable, __file__, "--scale", args.scale, "--_stage", name],
                                      capture_output=True, text=True, timeout=args.timeout, env=env)
                line = [l for l in proc.stdout.splitlines() if l.startswith("@@RESULT@@")]
                if proc.returncode != 0 or not line:
                    runs.append({"error": (proc.stderr.strip().splitlines() or ["?"])[-1][:300]})
                else:
                    runs.append(json.loads(line[0][len("@@RESULT@@"):]))
            except subprocess.TimeoutExpired:
                runs.append({"error": f"timeout > {args.timeout}s"})
        ok = [r for r in runs if "seconds" in r]
        res = ({"seconds": min(r["seconds"] for r in ok), "peak_mb": max(r["peak_mb"] for r in ok), "runs": len(ok)}
               if ok else runs[0])
        results["stages"][name] = res
        print(f"{name:16s} {res}", flush=True)

    out = ROOT / "results" / f"{args.label}_{args.scale}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
