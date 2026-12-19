"""Sample-size justification by simulation from the stored per-item labels (DESIGN.md Sec. 5).

Usage: python -I precision.py <bundle>/per_item <out.json>
Uses a public simulation seed (not the secret draw seed). For each allocation scale of the canonical strata
(0.5x, 1x, 2x the K_ALLOC of draw_sample.py; non-canonical strata always censused) and each disagreement scenario
(simulated human labels = automatic labels with the success indicator flipped at rate r on non-verbatim rows;
verbatim rows keep their definitional class, as in the analysis, DESIGN.md Sec. 8), it reports the expected 95% half-width of: the human-minus-parser gap difference (B), the
human gap (parser gap + B), and the parser-free direct human gap, per model, for the 548 settled failures and the
original failures (matching minus other-object line). It also reports the expected half-width of Cohen's kappa
between two simulated raters, and the expected rater workload.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_audit as AA  # noqa: E402
import draw_sample as DS  # noqa: E402

SCEN = {"no_disagreement": 0.0, "nc10": 0.10, "nc25": 0.25}   # flip rate on non-verbatim rows
SCALES = (0.5, 1.0, 2.0)


def sim(per_item, out):
    rows, items = AA.prepare_frame(per_item)
    cert = AA.parser_certification(per_item)
    base = dict(DS.K_ALLOC)
    res = {"note": ("Simulation with a public seed; it draws its own K sample (480 units at scale 1.0) where the real "
                    "secret-seed draw has 474. The automatic gaps of Qwen3-8B and Gemma-4-31B on the 548 failures "
                    "(R548_failure) were first computed here, on 19 Dec 2026, during the sample-size work; the parser "
                    "is not certified for those models on those items, so those entries are post hoc and exploratory."),
           "scenarios": {k: {"flip_rate_noncanonical": v, "verbatim_rows": "definitional (never flipped)"}
                         for k, v in SCEN.items()},
           "allocations": {}}
    for sc in SCALES:
        DS.K_ALLOC = {k: max(2, round(v * sc)) for k, v in base.items()}
        plan, sampled, strata, by = DS.draw(rows, seed="public-simulation-seed-1")
        rng = random.Random(11)
        units, krows = DS.build_units(rows, items, sampled, rng)
        n_units, n_nc = len(units), sum(not u["canonical"] for u in units.values())
        strata_of = {k: "|".join(v) for k, v in sampled.items()}
        A = {"K_ALLOC": dict(("|".join(k), v) for k, v in DS.K_ALLOC.items()), "units": n_units,
             "units_noncanonical": n_nc, "shown_with_duplicates": n_units + max(1, round(DS.DUP_FRACTION * n_units)),
             "results": {}}
        for sname, r_nc in SCEN.items():
            rr = random.Random(5)
            flip = {uk: (rr.random() < r_nc) and not u["canonical"] for uk, u in units.items()}
            human = {}
            for kr in krows:
                h = kr["parser_success"]
                if flip[kr["unit_key"]]:
                    h = 1 - h
                human[(kr["model"], kr["item_type"], kr["item_id"], kr["arm"])] = h
            out_s = {}
            for m in AA.MODELS:
                for ty in ("R548_failure", "ORIG_failure"):
                    src = "ORIG" if ty.startswith("ORIG") else "R548"
                    e = AA.estimate(rows, strata_of, human, m, ty, ("matching", "other"), n_boot=2000)
                    hw = lambda d: (d["ci95"][1] - d["ci95"][0]) / 2
                    out_s[f"{m}|{ty}"] = {"parser_gap": round(e["parser_gap"]["estimate"], 4),
                                          "hw_parser_gap": round(hw(e["parser_gap"]), 4),
                                          "hw_B": round(hw(e["B"]), 4), "hw_human_gap": round(hw(e["human_gap"]), 4),
                                          "hw_direct": round(hw(e["direct"]), 4),
                                          "n_audited_items": e["n_audited_items"], "n_items": e["n_items"],
                                          "parser_certified": cert[(src, m)],
                                          "reading_status": AA.STATUS_PRE if cert[(src, m)] else AA.STATUS_POST}
            A["results"][sname] = out_s
        # kappa precision: two raters, each erring on 1% of canonical and 8% of non-canonical units
        ks = []
        pcls = {}
        for kr in krows:
            pcls.setdefault(kr["unit_key"], kr["parser_cls"])
        for rep in range(20):
            rr = random.Random(100 + rep)
            labs = []
            for uk, u in units.items():
                e = 0.01 if u["canonical"] else 0.08   # per-rater error rate; an error picks one of the other labels
                pick = lambda: rr.choice([x for x in AA.LABELS if x != pcls[uk]]) if rr.random() < e else pcls[uk]
                labs.append((pick(), pick(), u["canonical"]))
            xa, xb = [x[0] for x in labs], [x[1] for x in labs]
            nc = [i for i, x in enumerate(labs) if not x[2]]
            ci = AA.boot_ci(lambda idx: AA.cohen_kappa([xa[i] for i in idx], [xb[i] for i in idx], AA.LABELS), len(xa), reps=300, seed=rep)
            ci2 = AA.boot_ci(lambda idx: AA.cohen_kappa([xa[nc[i]] for i in idx], [xb[nc[i]] for i in idx], AA.LABELS), len(nc), reps=300, seed=rep)
            ks.append(((ci[1] - ci[0]) / 2, (ci2[1] - ci2[0]) / 2))
        A["kappa_halfwidth_all_units"] = round(float(np.mean([k[0] for k in ks])), 4)
        A["kappa_halfwidth_noncanonical_units"] = round(float(np.mean([k[1] for k in ks])), 4)
        res["allocations"][f"scale_{sc}"] = A
    DS.K_ALLOC = base
    Path(out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = sim(Path(sys.argv[1]), Path(sys.argv[2]))
    for a, A in r["allocations"].items():
        print(a, "units", A["units"], "nc", A["units_noncanonical"], "kappa hw", A["kappa_halfwidth_all_units"],
              A["kappa_halfwidth_noncanonical_units"])
        for s, R in A["results"].items():
            for k, v in R.items():
                if k.startswith(("qwen3.5", "qwen3-8b")) or s == "nc10":
                    print("  ", s, k, v)
