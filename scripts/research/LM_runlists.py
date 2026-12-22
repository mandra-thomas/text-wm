"""LM run lists (notes/research/LM_design.md). One JSON line per training run; the job reads them in order.

    python scripts/research/LM_runlists.py calib --model qwen3-8b --lr 1e-4 3e-4 --seeds 1300 1301 --out F
    python scripts/research/LM_runlists.py main --gates G.json [G.json ...] --out DIR [--tier preferred|expanded]

Every spec carries the SHA-256 of its probe file (`probes_sha`), checked by wf.research.lm.preflight before a job trains.
Block G (8B data against optimisation) is listed only with --tier expanded, which is not authorised (review minor 6).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

R = "/storage/ice1/2/1/gmat3/research"
DR3P = f"{R}/DR3/probes"
STEPS, N = 626, 20_000
SHA = {"calib": "1483fa03c54b2a63ac3c94905b3f763eba9533f3570bda779b5b38c2b2abbcc7",
       "DR3": "373d0fcdf98603543a724c06dde9fc8f53982d125dfb5afeadc6438066ee70da",
       "B2": "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"}
DR3_RUNS = f"{R}/DR3/runs/D"


def calib(model, lrs, seeds):
    for s in seeds:
        for lr in lrs:
            yield dict(id=f"{model}/lr{lr}/seed{s}", arm="r0", gen="LR1", seed=s, lr=float(lr), n_train=N, steps=STEPS,
                       probes=f"{DR3P}/probes_calib.jsonl", probes_sha=SHA["calib"], roles=["neutral"], ckpts=[],
                       keep=False)


B2P = f"{R}/B2/probes"
PLAN = f"{R}/DR3p/run_full/refs/episodes/LR1"
ALL = ["aligned", "other", "neutral"]
CKPTS = [20, 40, 80, 160, 313]
COUPLING, CORR, PRIV = ("r0", "rp1", "rm1"), ("r0_LR9", "rp1_LR9", "rp1w_LR9"), ("P", "PR", "S", "PRm")


def run(model, lr, arm, seed, n=N, steps=STEPS, sub=""):
    coup, priv = arm in COUPLING, arm in PRIV
    full = n == N and steps == STEPS
    return dict(id=f"{model}{sub}/{arm}/seed{seed}", arm=arm, gen="LR9" if arm in CORR else "LR1", seed=seed, lr=float(lr),
                n_train=n, steps=steps, probes=(f"{B2P}/probes.jsonl" if priv else f"{DR3P}/probes.jsonl"),
                probes_sha=SHA["B2" if priv else "DR3"], roles=ALL,
                ckpts=CKPTS if full and ((coup and seed <= 1403) or (priv and seed <= 5)) else [],
                keep=model != "qwen3-1.7b" and full,
                plan=f"{PLAN}/seed{seed}.json" if coup and full and model != "qwen3-1.7b" else None)


def rescore(arm, seed):
    """Block F (review minor 9): DR3's stored 1.7B adapter re-scored by LM's float32-head scorer; no training."""
    return dict(id=f"qwen3-1.7b-rescore/{arm}/seed{seed}", arm=arm, gen="LR1", seed=seed, lr=3e-4, n_train=0, steps=0,
                probes=f"{DR3P}/probes.jsonl", probes_sha=SHA["DR3"], roles=ALL, ckpts=[], keep=False, plan=None,
                rescore=f"{DR3_RUNS}/{arm}/seed{seed}/adapter_final_bf16")


def main_lists(lr: dict, tier: str = "preferred") -> dict:
    """The ordered run list of every model (design section 6); block G only in the expanded tier."""
    q = "qwen3-8b"
    L = []
    for k in range(4):
        L += [run(q, lr[q], a, 1401 + k) for a in COUPLING]
        L += [run(q, lr[q], a, 3 + k) for a in PRIV]
        L += [run(q, lr[q], a, 1401 + k) for a in CORR]
    for k in (4, 5):        # block C at six seeds (review M6)
        L += [run(q, lr[q], a, 1401 + k) for a in COUPLING] + [run(q, lr[q], a, 3 + k) for a in PRIV]
        L += [run(q, lr[q], a, 1401 + k) for a in CORR]
    for s in ((1401, 1402, 1403) if tier == "expanded" else ()):
        L += [run(q, lr[q], a, s, n, st, f"-n{n}-s{st}") for n, st in ((5000, 626), (5000, 157), (20000, 157))
              for a in ("r0", "rp1")]
    out = {q: L, "qwen3-1.7b": [run("qwen3-1.7b", 3e-4, a, s) for s in (1401, 1402, 1403) for a in COUPLING]
                          + [rescore(a, s) for s in (1401, 1402, 1403) for a in COUPLING]}
    for m in ("qwen3-14b", "olmo2-7b"):
        if m in lr:
            out[m] = [run(m, lr[m], a, s) for s in range(1401, 1405) for a in COUPLING]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("calib", "main")); ap.add_argument("--model")
    ap.add_argument("--lr", nargs="+", help="calib: the rates"); ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--gates", nargs="+", help="main: calibration gate files; a model without a passed gate gets no list")
    ap.add_argument("--tier", choices=("preferred", "expanded"), default="preferred")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.what == "main":
        lr = {}
        for g in map(json.loads, (Path(p).read_text() for p in a.gates)):
            if g["verdict"] == "pass":
                lr[g["model"]] = g["lr"]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for m, L in main_lists(lr, a.tier).items():
            (Path(a.out) / f"{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in L))
            print(m, len(L))
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in calib(a.model, a.lr, a.seeds)))


if __name__ == "__main__":
    main()
