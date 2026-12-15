"""Calibration of PB-ST: run list and competence readout. Uncoupled player, full support, neutral line only.

    python scripts/research/PBST_calib.py list OUT.jsonl
    python scripts/research/PBST_calib.py read ROOT RUNLIST ITEMS OUT.json

Nothing here trains a coupled model or saves a goal line, so no effect under study can be seen.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import laws as LW                                                            # noqa: E402

SEEDS = (9001, 9002)


def runlist():
    out = []
    base = dict(rho=0, world="LR1", rend="sym", bs=128, labels="hard", support="full", neutral_only=True)
    for s in SEEDS:
        for size in ("s", "ref", "w256"):
            for lr in (3e-4, 1e-3):
                out.append(dict(base, out=f"calib2/pre/{size}/lr{lr:g}/seed{s}", phase=0, init=None, stage="pre", n=80_000,
                                steps=4000, size=size, lr=lr, seed=s))
            for lr in (3e-4, 1e-3):                      # stage 2 from the 3e-4 start (W6's chosen stage-1 rate)
                out.append(dict(base, out=f"calib2/ft/{size}/lr{lr:g}/seed{s}", phase=1,
                                init=f"calib2/pre/{size}/lr0.0003/seed{s}", stage="ft", n=20_000, steps=2000, size=size, lr=lr,
                                seed=s))
        for n, steps, lr in ((20_000, 2000, 1e-3), (20_000, 8000, 1e-3), (20_000, 8000, 3e-4), (80_000, 8000, 1e-3)):
            out.append(dict(base, out=f"calib2/scr/ref/n{n}_s{steps}_lr{lr:g}/seed{s}", phase=0, init=None, stage="ft", n=n,
                            steps=steps, size="ref", lr=lr, seed=s))
        out.append(dict(base, out=f"calib2/pre/fac16k/lr0.001/seed{s}", phase=0, init=None, stage="pre", n=80_000, steps=16_000,
                        size="ref", lr=1e-3, seed=s, rend="fac"))
    return out


def competence(L, items) -> dict:
    """L: (n_items,) neutral-line log-odds. Registration by kind and cell, calibration on open takes."""
    L = np.asarray(L, float)
    st = [i for i, it in enumerate(items) if it["set"] == "settled"]
    reg = {}
    for k in ("retry", "locked", "carried"):
        ix = [i for i in st if items[i]["kind"] == k]
        reg[k] = float(np.mean([L[i + 1] - L[i] for i in ix]))
        reg[k + "_p_set"] = float(LW.expit(L[ix]).mean()); reg[k + "_p_twin"] = float(LW.expit(L[[i + 1 for i in ix]]).mean())
    op = [i for i, it in enumerate(items) if it["set"] in ("open", "twin")]
    q = np.array([items[i]["ref"]["0"][2] for i in op]); p = np.clip(LW.expit(L[op]), 1e-6, 1 - 1e-6)
    kl = lambda a: float(np.mean(q * np.log(q / a) + (1 - q) * np.log((1 - q) / (1 - a))))         # noqa: E731
    high = [j for j, i in enumerate(op) if items[i]["kind"] == "high"]
    return {**reg, "kl": kl(p), "kl_constant": kl(np.full_like(q, q.mean())), "p_high": float(p[high].mean()),
            "q_high": float(q[high].mean())}


def read(root, runlist_file, items_file, out):
    items = json.load(open(items_file)); res = {}
    for l in open(runlist_file):
        l = json.loads(l); d = Path(root) / l["out"]
        if (d / "DONE").exists():
            z = np.load(d / "scores.npz")["L"]; info = json.load(open(d / "log.json"))
            res[l["out"]] = {"sec": info["sec"], "loss": info["loss_per_100"][-1], "steps": info["steps"],
                             "curve": [competence(z[c, :, 0], items) for c in range(z.shape[0])]}
    json.dump(res, open(out, "w"))
    for k, v in res.items():
        e = v["curve"][-1]
        print(f"{k:44s} {v['sec']:6.0f}s loss {v['loss']:.4f} kl {e['kl']:.3f}/{e['kl_constant']:.3f} high {e['p_high']:.2f}/{e['q_high']:.2f} "
              + " ".join(f"{t}:{e[t]:.1f}({e[t + '_p_set']:.3f}|{e[t + '_p_twin']:.3f})" for t in ("retry", "locked", "carried")))


if __name__ == "__main__":
    if sys.argv[1] == "list":
        with open(sys.argv[2], "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in runlist())
    else:
        read(*sys.argv[2:6])
