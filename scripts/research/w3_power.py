"""W3 precision of the primary reading of kappa_F (W3_oracle_info_design.md, section 6), revised after the method review
(finding 9): the control block may itself shrink the effect (beta) and lower every answer (shift), both blocks carry
independent item noise, and the label needs the log-odds and probability scales to agree.

    python scripts/research/w3_power.py --items ITEMS --x2-root X2DIR --out FILE

Built from X2's stored raw-history log-odds a (aligned) and s (swapped) of the 331 failures. With mid = (a + s) / 2 and
g = a - s, the control block has mid + shift and effect beta * g + noise; the deciding-value block has the same mid and
effect kappa * beta * g + noise; noise SD = tau * SD(beta * g). World bootstrap (4,000), 200 data sets per cell.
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
    ap.add_argument("--items", required=True); ap.add_argument("--x2-root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = P.scored([json.loads(x) for x in Path(a.items).read_text().splitlines()])
    pairs = P.pairs(items)
    games = {g: i for i, g in enumerate(sorted({f["game_id"] for f, _ in pairs}))}
    gi = np.array([games[f["game_id"]] for f, _ in pairs])
    rng = np.random.default_rng(1)
    W = rng.multinomial(len(games), np.full(len(games), 1 / len(games)), size=4000)[:, gi].astype(np.float32)
    n = W.sum(1)
    boot = lambda x: (W @ x.astype(np.float32)) / n
    out = []
    for m, shifts in (("qwen3-8b", (0.0, -10.0)), ("olmo2-7b-instruct", (0.0, -1.0))):
        v, _, _ = A.load_l0(Path(a.x2_root), m, {t["id"]: t["item_hash"] for t in items})
        al, sw = (np.array([v[(f["id"], "L0", "pred", ln)] for f, _ in pairs]) for ln in ("aligned", "swapped"))
        g, mid = al - sw, (al + sw) / 2
        for shift in shifts:
            for beta in (0.3, 1.0):
                for kappa, want in ((0.0, "removed"), (0.5, "partly kept"), (1.0, "kept")):
                    tau, labels, hw = 0.5, [], []
                    for _ in range(200):
                        q = {}
                        for c, k in (("Fm", beta), ("F", beta * kappa)):
                            e = k * g + rng.normal(0, tau * beta * g.std(ddof=1), len(g))
                            q[c] = (boot(e), boot(A._sig(mid + shift + e / 2) - A._sig(mid + shift - e / 2)))
                        lv = lambda x: {"ci_primary": A.ci(x, A.PRIMARY_LEVEL)}
                        Q = {"E_Fm": lv(q["Fm"][0]), "PS_Fm": lv(q["Fm"][1]), "kappa_F": lv(q["F"][0] / q["Fm"][0]),
                             "kappap_F": lv(q["F"][1] / q["Fm"][1])}
                        labels.append(A.share_reading(Q, "kappa_F", "Fm", "ci_primary"))
                        hw.append([np.ptp(Q[k]["ci_primary"]) / 2 for k in ("kappa_F", "kappap_F")])
                    other = [z for z in labels if z in A.ZONE_NAMES and z != want]
                    out.append({"model": m, "shift": shift, "beta": beta, "kappa": kappa, "tau": tau,
                                "half_width_nats": round(float(np.median([h[0] for h in hw])), 3),
                                "half_width_prob": round(float(np.median([h[1] for h in hw])), 3),
                                "p_true_label": float(np.mean([z == want for z in labels])),
                                "p_other_label": len(other) / len(labels)})
                    print(out[-1], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
