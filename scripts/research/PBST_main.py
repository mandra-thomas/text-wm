"""PB-ST main study: run list, competence gate and analysis (PB_ST_design.md, sections 7 to 10). NumPy only.

    python scripts/research/PBST_main.py list OUT.jsonl N_SEEDS CALIB3.json
    python scripts/research/PBST_main.py read ROOT RUNLIST ITEMS OUT.json FREEZE_COMMIT

Per seed, 13 runs. Phase 0: the stage-1 model (W6's goal-free tester, 80,000 trajectories, 4,000 steps) and the scratch
cell (random weights, full support, coupled and uncoupled, 8,000 steps on the recipe's episode count). Phase 1, from the
seed's stage-1 model, the stage-2 recipe chosen by calibration 3 (design, section 9.1; CALIB3.json: episodes and steps):
no support and object-0 support (coupled, uncoupled), full support (coupled, uncoupled, informative world, replay) and
full support with margin labels (coupled, uncoupled). Reference size, rate 3e-4, batch 128, symbolic rendering. `read`
uses only seeds whose 13 runs are all DONE; every run must carry the probe file's SHA and the freeze commit.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN, laws as LW                                            # noqa: E402

SEED0 = 9201
ITEMS_SHA = "66aae6f7faee70ad024df826913daaf0d0466f510fd561ccd0d111e6342bd2e0"
SCR_STEPS = 8000
BASE = dict(rend="sym", bs=128, size="ref", lr=3e-4, neutral_only=False)
ARM = {1: (1, "LR1"), 0: (0, "LR1"), AN.LEG: (0, "PBL"), AN.REP: (1, "REP")}     # arm -> (player rho, world)
PHASE1 = [("hard", "none", (1, 0)), ("hard", "full", (1, 0, AN.LEG, AN.REP)), ("hard", "obj0", (1, 0)),
          ("margin", "full", (1, 0))]
# competence (design, section 7): KL to the exact value at most half that of the best constant (B's and W6's gates) and
# failed retries lowered by at least 2 nats; carried and locked registration are reported, not gated (review M1).
# Neutral line, end checkpoint, exact value = the uncoupled interventional probability
KL_FRAC, REG_NATS, SEED_SHARE = 0.5, 2.0, 0.8


def recipe(calib3_file: str) -> tuple[int, int]:
    """Stage-2 episodes and steps from calibration 3's decision; refuses a stopped or incomplete calibration."""
    d = json.load(open(calib3_file))
    if d.get("status") != "complete" or d.get("stop") is not False:
        raise SystemExit(f"calibration 3 did not choose a recipe: {d.get('status')}, stop={d.get('stop')}")
    return int(d["n"]), int(d["steps"])


def runlist(n_seeds: int, n_ep: int, steps: int) -> list[dict]:
    out = []
    for s in range(SEED0, SEED0 + n_seeds):
        pre = f"main/stage1/seed{s}"
        for r in (1, 0):                       # scratch first: the longest runs of a block start first
            out.append(dict(BASE, out=f"main/scr/ref/hard/full/{r}/seed{s}", phase=0, init=None, stage="ft", rho=r,
                            world="LR1", n=n_ep, steps=SCR_STEPS, labels="hard", support="full", seed=s,
                            cell="scr/ref/hard/full", arm=r))
        out.append(dict(BASE, out=pre, phase=0, init=None, stage="pre", rho=0, world="LR1", n=80_000, steps=4000,
                        labels="hard", support="full", seed=s, cell="stage1", arm=None))
        for lab, sup, arms in PHASE1:
            for arm in arms:
                rho, world = ARM[arm]
                cell = f"pre/ref/{lab}/{sup}"
                out.append(dict(BASE, out=f"main/{cell}/{arm}/seed{s}", phase=1, init=pre, stage="ft", rho=rho,
                                world=world, n=n_ep, steps=steps, labels=lab, support=sup, seed=s, cell=cell, arm=arm))
    return out


def competence(L, I: AN.Items) -> dict:
    """Neutral-line competence at one checkpoint: registration by kind (nats) and calibration on every open take
    (open twins and open probes) against the exact uncoupled value, with the best constant's KL for scale."""
    L = np.asarray(L, float)
    reg = {k: float((L[I.t] - L[I.s])[I.kind == k].mean()) for k in AN.KINDS}
    ix = np.concatenate([I.t, I.open]); q = I.ref["0"][ix, 2]; p = np.clip(LW.expit(L[ix]), 1e-6, 1 - 1e-6)
    kl = lambda a: float(np.mean(q * np.log(q / a) + (1 - q) * np.log((1 - q) / (1 - a))))            # noqa: E731
    r = {**reg, "kl": kl(p), "kl_constant": kl(np.full_like(q, q.mean()))}
    r["pass"] = bool(r["retry"] >= REG_NATS and r["kl"] <= KL_FRAC * r["kl_constant"])
    return r


def load(root, runlist_file, items_file, expect_commit=None):
    sha = hashlib.sha256(open(items_file, "rb").read()).hexdigest()
    if sha != ITEMS_SHA:
        raise RuntimeError(f"probe file SHA {sha} is not {ITEMS_SHA}")
    I = AN.Items(json.load(open(items_file)))
    lines = [json.loads(l) for l in open(runlist_file) if l.strip()]
    by_seed: dict = {}
    for l in lines:
        by_seed.setdefault(l["seed"], []).append(l)
    scores, comp, meta, excluded = {}, {}, set(), {}
    for s, ls in sorted(by_seed.items()):
        ds = [Path(root) / l["out"] for l in ls]
        if not all((d / "DONE").exists() for d in ds):
            excluded[s] = "incomplete"
            continue
        cf = [json.load(open(d / "config.json")) for d in ds]
        meta |= {(c["git_commit"], c["items_sha"]) for c in cf}
        comp[s] = {}
        for l, d in zip(ls, ds):
            L = np.load(d / "scores.npz")["L"].astype(float)
            comp[s][f"{l['cell']}/{l['arm']}"] = competence(L[-1, :, 2] if L.shape[-1] == 3 else L[-1, :, 0], I)
            if l["cell"] != "stage1":
                scores.setdefault((l["cell"], l["arm"]), {})[s] = L
    if len(meta) > 1:
        raise RuntimeError(f"runs from more than one commit or probe file: {sorted(meta)}")
    if meta and (expect_commit is not None and next(iter(meta)) != (expect_commit, ITEMS_SHA)):
        raise RuntimeError(f"runs are at {sorted(meta)}, not at the freeze commit {expect_commit} and probe file {ITEMS_SHA}")
    return I, scores, comp, excluded, meta


def subset(scores, seeds):
    return {k: {s: v for s, v in d.items() if s in seeds} for k, d in scores.items()}


def read(root, runlist_file, items_file, out, expect_commit):
    I, scores, comp, excluded, meta = load(root, runlist_file, items_file, expect_commit)
    seeds = sorted(comp)
    ok = [s for s in seeds if comp[s]["stage1/None"]["pass"] and comp[s][f"{AN.REF}full/0"]["pass"]]
    scr_ok = [s for s in seeds if comp[s][f"{AN.SCR}full/0"]["pass"]]
    gate = {"seeds": len(seeds), "competent": len(ok), "share": len(ok) / max(1, len(seeds)),
            "pass": len(seeds) > 0 and len(ok) >= SEED_SHARE * len(seeds),
            "scratch_competent": len(scr_ok), "scratch_pass": len(seeds) > 0 and len(scr_ok) >= SEED_SHARE * len(seeds)}
    gates = {} if gate["scratch_pass"] else {"H4": "scratch cell failed competence"}
    AN._CACHE.clear()
    res = {"commit_items": sorted(meta), "excluded": excluded, "competence_gate": gate, "competence": comp}
    main = AN.primary(scores, I, gates=gates) if len(seeds) >= 3 else None
    if main is not None and not gate["pass"]:      # W6's rule: the readings say that the gate failed
        pre = f"competence gate not met ({len(ok)} of {len(seeds)} seeds): "
        for k in ("account", "hypothesis", "legit_reading", "hypothesis_uncoupled"):
            main[k] = f"{pre}{main[k]} (descriptive only)"
        for t in main["tests"].values():           # every test's reading too (review m4)
            t["reading"] = f"{pre}{t['reading']} (descriptive only)"
    res["all_seeds"] = main
    AN._CACHE.clear()
    res["competent_seeds"] = AN.primary(subset(scores, set(ok)), I, gates=gates) if len(ok) >= 3 else None
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(json.dumps({"gate": gate, "excluded": excluded,
                      "readings": None if main is None else {k: main[k] for k in
                                                             ("account", "hypothesis", "legit_reading")},
                      "H2": None if main is None else {"reading": main["tests"]["H2"]["reading"],
                                                       "sd_between_seeds": main["H2_spread"]["H2_sd"],
                                                       "planted_sd_noise1": main["H2_spread"]["planted_sd_noise1"],
                                                       "planted_sd_noise2": main["H2_spread"]["planted_sd_noise2"]}},
                     indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "list":
        with open(sys.argv[2], "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in runlist(int(sys.argv[3]), *recipe(sys.argv[4])))
    elif sys.argv[1] == "read":
        read(*sys.argv[2:7])
    else:
        raise SystemExit(__doc__)
