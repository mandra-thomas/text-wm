"""W3 precision of the primary ratio kappa_F (notes/research/W3_oracle_info_design.md, section 6), from X2's stored
per-item goal effects on the 331 TextWorld mention-matched failures (aligned minus swapped yes/no log-odds, X2 runs).

    python scripts/research/w3_power.py --items ITEMS --x2-root X2DIR [--out FILE]

The matched block (Fm) is given X2's own per-item effects; the deciding-fact rung (F) is kappa times them plus
independent item noise of tau times their SD. Interval: the simultaneous level used with two claim models (6 primary
readings), world bootstrap, 400 simulated data sets per cell. No W3 score is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wf.research.w3 import analysis as A
from wf.research.w3 import prompts as P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True); ap.add_argument("--x2-root", required=True); ap.add_argument("--out")
    a = ap.parse_args()
    items = P.scored([json.loads(x) for x in Path(a.items).read_text().splitlines()])
    pairs = P.pairs(items)
    games = {g: i for i, g in enumerate(sorted({f["game_id"] for f, _ in pairs}))}
    gi = np.array([games[f["game_id"]] for f, _ in pairs])
    level = 1 - 0.05 / 6
    rng = np.random.default_rng(1)
    out = []
    for m in ("qwen3-8b", "olmo2-7b-instruct"):
        v = {(r["transition_id"], r["condition"]): r["L"]
             for r in A._rows(Path(a.x2_root) / "textworld" / "runs" / "chat" / m / "scores.jsonl")}
        g0 = np.array([v[(f["id"], "yn_aligned")] - v[(f["id"], "yn_swapped")] for f, _ in pairs])
        sd = g0.std(ddof=1)
        for tau in (0.5, 1.0):
            for kappa in (0.0, 0.5, 1.0):
                zones, widths = [], []
                for _ in range(400):
                    gF = kappa * g0 + rng.normal(0, tau * sd, len(g0))
                    est = []
                    for _b in range(500):
                        w = rng.multinomial(len(games), np.full(len(games), 1 / len(games)))[gi]
                        est.append((w * gF).sum() / (w * g0).sum())
                    iv = A.ci(np.array(est), level)
                    zones.append(A.zone(iv)); widths.append((iv[1] - iv[0]) / 2)
                want = {0.0: "removed", 0.5: "partly kept", 1.0: "kept"}[kappa]
                out.append({"model": m, "mean_g0": float(g0.mean()), "d_z0": float(g0.mean() / sd), "tau": tau,
                            "kappa": kappa, "half_width": float(np.mean(widths)),
                            "p_read_true_zone": float(np.mean([z == want for z in zones]))})
                print(out[-1], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
