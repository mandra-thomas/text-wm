"""RR descriptive checks (notes/research/RR_retry_registration.md, section 4; post hoc, no reading).

    python scripts/research/RR_checks.py --archive ARCHIVE/research_2026-12 --out notes/research/RR_out/RR_checks.json

1. Pipeline check: the all-item P - PR retry contrast in LR1, LR9 and their mean per platform, beside each study's
   published value.
2. DR3: the per-item settled effect beyond r0 by the retry's history length, and the exact twin excess by history
   length (what the negative pattern slope goes with).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location("RR", Path(__file__).with_name("RR_retry_registration.py"))
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)
M = R.M


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    out = {"pipeline": {}, "dr3_by_length": {}}
    for gen in ("LR1", "LR9"):
        probes = M.load_probes(a.archive / "B2" / "probes" / "probes.jsonl", gen)
        prs = R.items(probes)
        for plat, (sub, seeds) in R.PRIV.items():
            base = a.archive / sub.replace("/LR1", f"/{gen}")
            vals = []
            for s in sorted(int(p.parent.name[4:]) for p in (base / "P").glob("seed*/scores_final.jsonl")):
                if seeds is not None and s not in seeds:
                    continue
                fp, fr = base / "P" / f"seed{s}" / "scores_final.jsonl", base / "PR" / f"seed{s}" / "scores_final.jsonl"
                if fp.exists() and fr.exists():
                    rp, rr = R.item_rows(R.read_scores(fp), prs), R.item_rows(R.read_scores(fr), prs)
                    vals.append(float(np.mean([rp[k][1] - rr[k][1] for k in rp if k in rr])))
            out["pipeline"].setdefault(plat, {})[gen] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None}
    for plat in out["pipeline"]:
        g = out["pipeline"][plat]
        if g["LR1"]["mean"] is not None and g["LR9"]["mean"] is not None:
            g["mean_of_worlds"] = 0.5 * (g["LR1"]["mean"] + g["LR9"]["mean"])
    root = a.archive / "DR3"
    probes = M.load_probes(root / "probes" / "probes.jsonl", "LR1")
    refs = json.loads((root / "probes" / "DR3_refs.json").read_text())
    comp = json.loads((root / "analysis" / "DR3_metrics.json").read_text())["per_run_competence"]
    prs = R.items(probes)
    for arm in ("rp1", "rph"):
        by = {}
        xl = {}
        for s in R.DR3_SEEDS:
            if not (comp.get(f"{arm}|{s}", {}).get("competent") and comp.get(f"r0|{s}", {}).get("competent")):
                continue
            ra = R.item_rows(R.read_scores(root / "runs" / "D" / arm / f"seed{s}" / "scores_final.jsonl"), prs)
            r0 = R.item_rows(R.read_scores(root / "runs" / "D" / "r0" / f"seed{s}" / "scores_final.jsonl"), prs)
            per = {}
            for (sp, t) in prs:
                L = probes[sp]["hist_len"]
                per.setdefault(L, []).append(ra[(sp, t)][1] - r0[(sp, t)][1])
                xl.setdefault(L, set()).add(round(R.twin_excess(probes, t, refs[t][arm]["aligned"], refs[t][arm]["other"]), 6))
            for L, v in per.items():
                by.setdefault(L, []).append(float(np.mean(v)))
        out["dr3_by_length"][arm] = {str(L): {"n_items": sum(1 for sp, _ in prs if probes[sp]["hist_len"] == L),
                                              "settled_effect_beyond_r0_mean_over_seeds": float(np.mean(v)),
                                              "twin_exact_excess_mean": float(np.mean(sorted(xl[L])))}
                                     for L, v in sorted(by.items())}
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
