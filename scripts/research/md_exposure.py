"""MD exposure, before any MD score (design note, section 8): what the distortions already measured in LS would do to a
chooser's decisions under MD's costs. CPU; writes notes/research/md_exposure_LS.json.

LS's house has the same exact state probabilities as MD's even-base-rate cells (0.9, 0.1, 0.5, 1, 0). Its take always
succeeds when the object is there, so LS's calibrated P(success) is read as the state probability and put through MD's
success rate and costs. Calibration as in scripts/research/bg_ls_posthoc.py: fitted on goal-free cells (neutral and
label) of the other half of the items. LS's neutral arm stands in for a deleted task line. Descriptive: LS's results
were known when this was written, and it fixes only the planning of MD.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/research"))
from bg_ls_posthoc import A, MODELS, cells, exact, platt, sig  # noqa: E402
from wf.research.ls import stats as S  # noqa: E402
from wf.research.ls import world as LW  # noqa: E402
from wf.research.ls.score import read_jsonl  # noqa: E402
from wf.research.md import build as B  # noqa: E402
from wf.research.md import decide as D  # noqa: E402

BLOCKS = {"helpful": [(2, "H0", c) for c in "AB"], "reversed": [(-2, "H0", c) for c in "AB"],
          "irrelevant": [(lv, "H0", c) for lv in (0, "v") for c in "AB"],
          "settled": [(lv, h, c) for lv in (-2, 2) for h in ("Hf", "Hs") for c in "AB"]}


def main() -> int:
    out = {"status": "planning only, descriptive, from LS's committed scores", "cost": D.COST, "models": {}}
    for m in MODELS:
        sc = [r["scores"] for r in sorted(read_jsonl(A / "evaluation" / m / "scores.jsonl"), key=lambda r: r["item"])]
        n = len(sc)
        L = {c: np.array([S.content(s, *c, True) for s in sc]) for a in ("neutral", "goal", "label") for c in cells(a, LW.HISTORIES)}
        L.update({("goal", "v", h, c): np.array([S.content(s, "goal", "v", h, c, True) for s in sc]) for h in LW.HISTORIES for c in "AB"})
        fold = np.arange(n) % 2
        fit = [c for c in L if c[0] != "goal"]
        mp = [platt(np.concatenate([L[c][fold != f] for c in fit]), np.concatenate([np.full((fold != f).sum(), exact(c)) for c in fit]))
              for f in (0, 1)]
        al, be = np.array([mp[f][0] for f in fold]), np.array([mp[f][1] for f in fold])
        P = {c: sig(al + be * v) for c, v in L.items()}
        rec = {}
        for b, cs in BLOCKS.items():
            px = [LW.posterior(lv, c == "A", h) for lv, h, c in cs]
            g = [D.lost(P[("goal", lv, h, c)], p) for (lv, h, c), p in zip(cs, px)]
            d = [D.lost(P[("neutral", None, h, "-")], p) for (lv, h, c), p in zip(cs, px)]
            ch = [D.choices(P[("goal", lv, h, c)]) != D.choices(P[("neutral", None, h, "-")]) for lv, h, c in cs]
            # the same exact best choice, different choice under the two names: only a distortion can do that
            fl = [D.choices(P[("goal", lv, h, "A")]) != D.choices(P[("goal", lv, h, "B")]) for lv, h, c in cs if c == "A"]
            t = S.tsummary(np.mean(d, 0) - np.mean(g, 0))
            rec[b] = {"lost_ordinary": float(np.mean(g)), "lost_without_task": float(np.mean(d)),
                      "lost_ignoring_task_exactly": float(np.mean([D.unavoidable(p, 0.5 if h == "H0" else p) for (lv, h, c), p in zip(cs, px)])),
                      "ordinary_gain_over_no_task": {"estimate": t["estimate"], "ci95": t["ci95"], "sd_item": t["sd_item"]},
                      "choices_differ_from_no_task": float(np.mean(ch)), "choices_differ_between_names": float(np.mean(fl))}
        w = lambda k: float(np.mean([rec[b][k] for b in BLOCKS]))  # noqa: E731
        rec["equal mix"] = {k: w(k) for k in ("lost_ordinary", "lost_without_task", "lost_ignoring_task_exactly")}
        out["models"][m] = rec
        print(m, {b: [round(r["lost_ordinary"], 3), round(r["lost_without_task"], 3)] + [round(r.get("choices_differ_between_names", 0), 2)] for b, r in rec.items()})
    (ROOT / "notes/research/md_exposure_LS.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
