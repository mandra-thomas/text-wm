"""Calibration (notes/research/PB_COR_design.md, section 8): competence only. Prints, for every calibration run, readings
under the neutral line "explore the house" alone; no reading under a line that names an object is printed or kept in the
summary, so no treatment contrast is seen.

    python scripts/research/PB_COR_calib.py --root ROOT --refs REFS --workers 24 --cache DIR"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ARMS = ["ML", "IPW", "SOFTINT", "SAME"]
GRID = [dict(n_train=20000, steps=2000, lr=1e-3), dict(n_train=80000, steps=2000, lr=1e-3), dict(n_train=80000, steps=4000, lr=1e-3),
        dict(n_train=80000, steps=4000, lr=3e-4), dict(n_train=80000, steps=8000, lr=1e-3)]
KEEP = ("comp_kl_ratio", "comp_auc_settled", "comp_auc_level", "comp_certain", "kl_neutral", "p_retry_ne", "p_locked_ne",
        "p_elsewhere_ne", "p_carried_ne", "mass_median")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--refs", required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only", type=int, nargs="*"); ap.add_argument("--hours", type=float, default=1.5)
    a = ap.parse_args()
    sha = {g: json.load(open(Path(a.refs) / "design_learners.json"))[f"probes_sha_{g}"] for g in ("LR1", "LR9")}
    out = []
    for i, g in enumerate(GRID):
        if a.only and i not in a.only:
            continue
        root = Path(a.root) / f"cfg{i}"
        root.mkdir(parents=True, exist_ok=True)
        if i and not (root / "start").exists():
            (root / "start").symlink_to(Path(a.root) / "cfg0" / "start")
        cfg = dict(eps=0.5, n_start=80000, start_steps=4000, start_lr=3e-4, prop_steps=2000, prop_lr=1e-3, gens=["LR1", "LR9"],
                   seeds=[2901, 2902, 2903], arms=ARMS, episode_seed=60000, n_episodes=4, refs=a.refs, probes_sha=sha,
                   no_plan=True, no_models=True, **g)
        (root / "plan.json").write_text(json.dumps(cfg))
        t = time.time()
        subprocess.run([sys.executable, "-m", "wf.research.pbcor.run", "--root", str(root), "--plan", str(root / "plan.json"),
                        "--workers", str(a.workers), "--cache", f"{a.cache}/cfg{i}", "--until", str(time.time() + 3600 * a.hours)], check=False)
        for gen in cfg["gens"]:
            for arm in ARMS:
                for s in cfg["seeds"]:
                    p = root / "runs" / gen / arm / f"seed{s}"
                    if not (p / "DONE").exists():
                        continue
                    m = json.load(open(p / "measures.json")); meta = json.load(open(p / "meta.json"))
                    r = {"cfg": i, **g, "gen": gen, "arm": arm, "seed": s, **{k: m[k] for k in KEEP},
                         "clipped_steps": meta["log"]["share_steps_clipped"], "sec": meta["sec"]}
                    out.append(r)
        print(json.dumps(g), f"{time.time() - t:.0f}s", flush=True)
        for gen in cfg["gens"]:
            for arm in ARMS:
                rs = [r for r in out if r["cfg"] == i and r["gen"] == gen and r["arm"] == arm]
                if rs:
                    print("  ", gen, arm, " ".join(f"{k}=" + "/".join(f"{r[k]:.3f}" for r in rs) for k in KEEP), "clip", rs[0]["clipped_steps"], rs[0]["sec"], flush=True)
        (Path(a.root) / "calibration.json").write_text(json.dumps(out, indent=1))
    st = [json.load(open(p / "meta.json"))["comp"] for p in sorted((Path(a.root) / "cfg0" / "start").glob("seed*"))]
    for c in st:
        print("start", {k: round(c[k], 3) for k in KEEP if k in c})


if __name__ == "__main__":
    main()
