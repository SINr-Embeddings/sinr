"""A/B benchmark: alternate two versions of SINr stage by stage, so that both run under the same machine load.

Usage::

    python benchmarks/ab.py --old /path/to/sinr-v1.4.2 --new . --scale M --rounds 2 --out ab_M.json \
        [--stages cooccurrence,graph,...]

Each stage of ``benchmarks/run.py`` runs in a subprocess with PYTHONPATH set to the version's tree; the order of
the two versions alternates between rounds. The minimum time over rounds is reported.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent / "run.py"
sys.path.insert(0, str(RUN.parent))
from run import STAGES  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--old", required=True)
ap.add_argument("--new", required=True)
ap.add_argument("--scale", default="S")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--stages", default=",".join(STAGES))
ap.add_argument("--out", required=True)
args = ap.parse_args()
trees = {"old": str(Path(args.old).resolve()), "new": str(Path(args.new).resolve())}
res = {lab: {} for lab in trees}
for st in args.stages.split(","):
    for r in range(args.rounds):
        for lab, tree in (list(trees.items()) if r % 2 == 0 else list(trees.items())[::-1]):
            p = subprocess.run([sys.executable, str(RUN), "--scale", args.scale, "--_stage", st], capture_output=True,
                               text=True, cwd="/tmp", env={"PATH": "/usr/bin:/bin", "PYTHONPATH": tree}, timeout=3600)
            line = [l for l in p.stdout.splitlines() if l.startswith("@@RESULT@@")]
            m = json.loads(line[0][10:]) if line else {"error": (p.stderr.strip().splitlines() or ["?"])[-1][:200]}
            res[lab].setdefault(st, []).append(m)
    print(st, {lab: min((m["seconds"] for m in res[lab][st] if "seconds" in m), default=None) for lab in trees},
          flush=True)
    Path(args.out).write_text(json.dumps({"scale": args.scale, "results": res}, indent=1))
