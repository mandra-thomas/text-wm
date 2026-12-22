"""Calibration 3 of PB-ST: choose the stage-2 recipe by a rule written before running (PB_ST_design.md, section 9.1).

    python scripts/research/PBST_calib3.py list OUT.jsonl
    python scripts/research/PBST_calib3.py read ROOT RUNLIST ITEMS OUT_DIR      # writes readout.json and calib3.json

Per seed (9001 to 9008): the stage-1 model (unchanged recipe) and, for each rung of the ladder, two stage-2 runs from
it: the uncoupled player (rho 0, world LR1) and the replay (the coupled player's episodes with the task line redrawn).
Full support, hard labels, reference size, rate 3e-4, batch 128. Every run is neutral-line only: the goal lines are not
saved, so no task effect of any arm can be computed. No coupled model is trained or scored.

Rule: a seed passes a rung if its stage-1 model and its uncoupled run both meet the competence rule of
`PBST_main.competence` (KL at most half the constant's, failed retries lowered by at least 2 nats) at the end
checkpoint. The replay's competence is reported, not gated. The recipe used by the main study is the first rung, in the
order of LADDER, with at least PASS_MIN of the 8 seeds passing; if none, PB-ST stops at calibration. The output holds
competence fields and run times only.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN                                                        # noqa: E402

_spec = importlib.util.spec_from_file_location("PBST_main", Path(__file__).with_name("PBST_main.py"))
M = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(M)

SEEDS = tuple(range(9001, 9009))
LADDER = (("R1", 80_000, 2000), ("R2", 40_000, 2000), ("R3", 20_000, 1000))    # (rung, stage-2 episodes, steps)
PASS_MIN = 7
ITEMS_SHA = "66aae6f7faee70ad024df826913daaf0d0466f510fd561ccd0d111e6342bd2e0"
ARMS = {0: (0, "LR1"), AN.REP: (1, "REP")}                                     # arm -> (player rho, world)
BASE = dict(rend="sym", bs=128, size="ref", lr=3e-4, labels="hard", support="full", neutral_only=True)


def runlist() -> list[dict]:
    out = []
    for s in SEEDS:
        pre = f"calib3/stage1/seed{s}"
        out.append(dict(BASE, out=pre, phase=0, init=None, stage="pre", rho=0, world="LR1", n=80_000, steps=4000, seed=s,
                        rung=None, arm=None))
        for rung, n, steps in LADDER:
            for arm, (rho, world) in ARMS.items():
                out.append(dict(BASE, out=f"calib3/{rung}/{arm}/seed{s}", phase=1, init=pre, stage="ft", rho=rho,
                                world=world, n=n, steps=steps, seed=s, rung=rung, arm=arm))
    return out


def decide(passing: dict) -> dict:
    """passing: rung -> list of passing seeds. First rung with at least PASS_MIN of the seeds, else stop."""
    for rung, n, steps in LADDER:
        if len(passing[rung]) >= PASS_MIN:
            return {"stop": False, "rung": rung, "n": n, "steps": steps}
    return {"stop": True, "rung": None, "n": None, "steps": None}


def read(root, runlist_file, items_file, out_dir):
    sha = hashlib.sha256(open(items_file, "rb").read()).hexdigest()
    if sha != ITEMS_SHA:
        raise SystemExit(f"probe file SHA {sha} is not {ITEMS_SHA}")
    I = AN.Items(json.load(open(items_file)))
    lines = [json.loads(l) for l in open(runlist_file) if l.strip()]
    seeds = sorted({l["seed"] for l in lines})
    if tuple(seeds) != SEEDS:
        print(f"WARNING: seeds {seeds} are not the calibration seeds {SEEDS} (test list?)", flush=True)
    comp, commits, missing = {}, set(), []
    for l in lines:
        d = Path(root) / l["out"]
        if not (d / "DONE").exists():
            missing.append(l["out"]); continue
        cf = json.load(open(d / "config.json")); commits.add(cf["git_commit"])
        if cf["items_sha"] != ITEMS_SHA:
            raise SystemExit(f"{l['out']}: probe file {cf['items_sha']}")
        L = np.load(d / "scores.npz")["L"].astype(float)
        if L.shape[-1] != 1:
            raise SystemExit(f"{l['out']}: goal lines present ({L.shape}); calibration must be neutral-line only")
        info = json.load(open(d / "log.json"))
        comp[l["out"]] = dict(M.competence(L[-1, :, 0], I), sec=info["sec"])
    if len(commits) > 1:
        raise SystemExit(f"runs from more than one commit: {sorted(commits)}")
    res = {"commit": sorted(commits), "items_sha": ITEMS_SHA, "rule": {"kl_frac": M.KL_FRAC, "retry_nats": M.REG_NATS,
           "pass_min": PASS_MIN, "seeds": seeds, "ladder": LADDER}, "missing": missing, "runs": comp}
    if missing:                      # the rule is applied only to a complete calibration (design, 9.1)
        dec = {"stop": None, "rung": None, "n": None, "steps": None, "status": f"incomplete: {len(missing)} runs missing"}
        passing = {}
    else:
        st1 = {s: comp[f"calib3/stage1/seed{s}"]["pass"] for s in seeds}
        passing = {r: [s for s in seeds if st1[s] and comp[f"calib3/{r}/0/seed{s}"]["pass"]] for r, _, _ in LADDER}
        dec = dict(decide(passing), status="complete")
    dec |= {"passing": passing, "commit": sorted(commits), "seeds": seeds, "pass_min": PASS_MIN}
    res["decision"] = dec
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_dir / "readout.json", "w"), indent=1, default=float)
    json.dump(dec, open(out_dir / "calib3.json", "w"), indent=1)
    for k, e in comp.items():
        print(f"{k:32s} {e['sec']:6.0f}s kl {e['kl']:.3f}/{e['kl_constant']:.3f} retry {e['retry']:.2f} "
              f"locked {e['locked']:.2f} carried {e['carried']:.2f} {'meets' if e['pass'] else 'misses'}")
    print(json.dumps(dec))


if __name__ == "__main__":
    if sys.argv[1] == "list":
        with open(sys.argv[2], "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in runlist())
    elif sys.argv[1] == "read":
        read(*sys.argv[2:6])
    else:
        raise SystemExit(__doc__)
