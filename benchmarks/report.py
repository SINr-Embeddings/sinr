"""Markdown table of benchmark results, optionally compared with a baseline.

Usage::

    python benchmarks/report.py --scale M                           # all labels found for scale M
    python benchmarks/report.py --scale M --baseline v1.4.2 --labels my-branch
"""
import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def load(label, scale):
    return json.loads((RESULTS / f"{label}_{scale}.json").read_text())


def fmt_time(s):
    if s is None:
        return "—"
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.1f} s" if s < 120 else f"{s / 60:.1f} min"


def cell(stage_res):
    if "error" in stage_res:
        return stage_res["error"], None
    return f"{fmt_time(stage_res['seconds'])} / {stage_res['peak_mb']:.0f} Mo", stage_res["seconds"]


def table(scale, labels, baseline=None):
    runs = {lab: load(lab, scale) for lab in labels}
    first = next(iter(runs.values()))
    d = first["data"]
    lines = [f"**Scale {scale}** — {d.get('corpus', '')} : {d['sentences']:,} sentences, {d['tokens']:,} tokens, "
             f"vocabulary {d['vocabulary']:,}, {d['pmi_edges']:,} edges (PMI), {d['communities']:,} communities "
             f"(window {d['window']}, min_freq {d['min_freq']}, gamma {d['gamma']}).", ""]
    header = "| Stage | " + " | ".join(labels) + (" | speed-up |" if baseline and len(labels) > 1 else " |")
    lines += [header, "|" + "---|" * (header.count("|") - 1)]
    for stage in first["stages"]:
        cells, times = [], {}
        for lab in labels:
            c, t = cell(runs[lab]["stages"].get(stage, {"error": "—"}))
            cells.append(c)
            times[lab] = t
        row = f"| {stage} | " + " | ".join(cells)
        if baseline and len(labels) > 1:
            others = [times[lab] for lab in labels if lab != baseline]
            b = times.get(baseline)
            row += " | " + (f"×{b / others[-1]:.1f}" if b and others and others[-1] else "—")
        lines.append(row + " |")
    v = first["versions"]
    lines += ["", f"*Environment ({first['label']}): Python {v['python']}, numpy {v['numpy']}, scipy {v['scipy']}, "
              f"scikit-learn {v['sklearn']}, networkit {v['networkit']}, {v['cpus']} CPUs; {first['date']}.*"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="M")
    ap.add_argument("--labels", default=None, help="comma separated; default: all")
    ap.add_argument("--baseline", default=None)
    args = ap.parse_args()
    if args.labels:
        labels = args.labels.split(",")
    else:
        labels = sorted(p.stem.rsplit("_", 1)[0] for p in RESULTS.glob(f"*_{args.scale}.json"))
    if args.baseline and args.baseline not in labels:
        labels.insert(0, args.baseline)
    print(table(args.scale, labels, args.baseline))


if __name__ == "__main__":
    main()
