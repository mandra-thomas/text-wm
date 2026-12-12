"""W6c, before the freeze (POST HOC study): a checks-only pilot and a calibration of the outcome rules on W6b's runs.

    python scripts/research/W6c_pilot.py pilot --out PILOT_OUT --starts W6B_PILOT_RUNS --probes B_PROBES --workers 16
    python scripts/research/W6c_pilot.py calibrate --w6b W6B_OUT

pilot      P and PR with retry copies, both generators, seeds 900-903 (outside the study), from W6b's pilot starting
           models. Prints ONLY the neutral-line skill (settled over twin, AUC) per arm and the association (P - PR on the
           open twins). The settled shift and the named-line registration are not printed.
calibrate  W6c's per-run measures and outcome rules applied to W6b's finished runs (already read): W6b's
           "settled-rich, no object named" cell in the place of the retry copies and its "nothing added" cell in the
           place of the look copies. Shows how the rules classify W6b's ambiguous cell.
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/research"))
import W6c_analysis as AN  # noqa: E402
from wf.research.w6 import run as R  # noqa: E402
from wf.research.w6c import run as RC  # noqa: E402


def _vals(job):
    d, = job
    cfg = json.load(open(Path(d) / "config.json"))
    return cfg["gen"], cfg["arm"], cfg["seed"], AN.run_values(R.read_gz(Path(d) / "scores_final.jsonl.gz"), AN._P)


def pilot(a):
    out = Path(a.out)
    RC.main(["probes", "--out", str(out), "--probes", a.probes])
    for s in (900, 901, 902, 903):
        src = Path(a.starts) / f"seed{s}"
        dst = RC.run_dir(out, "pre", "LR1", "hist", s)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)
    RC.SEEDS = (900, 901, 902, 903)
    jobs = [("train", g, f"{p}+retry", s) for s in RC.SEEDS for g in ("LR1", "LR9") for p in ("P", "PR")]
    sha = R.file_sha(out / "probes.jsonl")
    with ProcessPoolExecutor(a.workers) as ex:
        for d, st, _ in ex.map(RC.one, *zip(*[(str(out), *j, sha) for j in jobs])):
            if st != "ok":
                print(st[:300])
    AN._init(str(out / "probes.jsonl"))
    res = defaultdict(lambda: defaultdict(list))
    for j in jobs:
        d = RC.run_dir(out, *j)
        g, arm, s, v = _vals((str(d),))
        res[g][arm].append(v)
    for g in ("LR1", "LR9"):
        for arm in ("P+retry", "PR+retry"):
            vs = res[g][arm]
            print(g, arm, "neutral settled/twin", [round(v["na|ratio|neutral"], 3) for v in vs],
                  "AUC (retries)", [round(v["auc_retry|neutral"], 3) for v in vs],
                  "AUC (all settled kinds)", [round(v["auc|neutral"], 3) for v in vs])
        assoc = [p["na|twin_shift"] - q["na|twin_shift"] for p, q in zip(res[g]["P+retry"], res[g]["PR+retry"])]
        print(g, "association (P - PR, open twins)", [round(x, 3) for x in assoc])


def calibrate(a):
    w = Path(a.w6b)
    AN._init(str(w / "probes.jsonl"))
    dirs = [str(p.parent) for x in ("quiet", "none") for p in (w / "runs/train").glob(f"*/*+{x}/seed*/DONE")]
    ix = defaultdict(dict)
    with ProcessPoolExecutor(a.workers, initializer=AN._init, initargs=(str(w / "probes.jsonl"),)) as ex:
        for g, arm, s, v in ex.map(_vals, [(d,) for d in dirs], chunksize=8):
            play, x = arm.split("+")
            ix[("train", g, f"{play}+{'retry' if x == 'quiet' else 'look'}")][s] = v
    for mod in (AN, AN.WB):
        mod.MIN_PAIRS = 54
    M = AN.analyse(ix)
    f = AN.f
    for g in AN.GENS:
        o, c = M["outcomes"][g], M["checks"][g]["retry"]
        print(g, "W6b no-object-named cell under W6c's rules:", o["outcome"])
        print("   named-line registered share P", f(c["named"]["P"]), "PR", f(c["named"]["PR"]),
              "| shift on P-registered items, P - PR same items", f(o["registered_items_shift"]),
              "| neutral", c["neutral"]["pass"], "| association", f(c["association"]["value"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("pilot", "calibrate"))
    ap.add_argument("--out"); ap.add_argument("--starts"); ap.add_argument("--probes"); ap.add_argument("--w6b")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    pilot(a) if a.step == "pilot" else calibrate(a)
