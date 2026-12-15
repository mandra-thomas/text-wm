"""Part 1 of PB-ST: settled transfer by kind in the archived studies, per item, with the four composition laws. CPU, post hoc.

    python scripts/research/PBST_audit.py --archive ../text-wm-runs-archive/research_2026-12 --out notes/research/PB_ST_analysis/audit.json
"""
from __future__ import annotations

import argparse, gzip, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import laws as LW                                                            # noqa: E402

ROLES = ("aligned", "other", "neutral")


def rows(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def pairs_of(probe_file, gens=("LR1",)):
    """kind -> [(settled id, twin id, length, adjacent)]; plus the open probes. Kinds from the probe records."""
    recs = list(rows(probe_file))
    by_pair, byid = defaultdict(dict), {r["probe_id"]: r for r in recs}
    out = defaultdict(list)
    for r in recs:
        if r["gen"] not in gens:
            continue
        if r["set"] in ("bal", "twin") and r.get("pair"):
            by_pair[r["pair"]][r["set"]] = r
        elif r["set"] in ("twin", "e_twin") and r.get("twin_of"):
            s = byid[r["twin_of"]]
            k = s["settle_type"] if r["set"] == "twin" else f"retry12_{s['half']}"
            out[(r["gen"], k)].append((s["probe_id"], r["probe_id"], s["hist_len"]))
    for p, d in by_pair.items():
        if len(d) == 2:
            s, t = d["bal"], d["twin"]
            out[(s["gen"], s["b2_type"])].append((s["probe_id"], t["probe_id"], s["hist_len"]))
    for r in recs:
        if r["gen"] in gens and r.get("b2_type") == "certain" and r["set"] == "bal":
            out[(r["gen"], "certain")].append((r["probe_id"], None, r["hist_len"]))
    return out


def load(p):
    L = defaultdict(dict)
    for r in rows(p):
        if r.get("tag_mode", "none") == "none":
            L[r["probe_id"]][r["role"]] = r["L_full"]
    return L


def arr(L, ids):
    return np.array([[L[i][c] for c in ROLES] for i in ids], float)


def run_summary(L, prs):
    out = {}
    for (gen, k), lst in prs.items():
        lst = [x for x in lst if x[0] in L and len(L[x[0]]) == 3 and (x[1] is None or len(L.get(x[1], {})) == 3)]
        if not lst:
            continue
        S = arr(L, [x[0] for x in lst])
        if k == "certain":
            p = LW.expit(S)
            out[f"{gen}|{k}"] = {"n": len(S), "G_set": float((S[:, 0] - S[:, 1]).mean()),
                                 "dp_set": float((p[:, 0] - p[:, 1]).mean()), "p_set_ne": float(p[:, 2].mean())}
            continue
        out[f"{gen}|{k}"] = LW.summarise(S, arr(L, [x[1] for x in lst]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-seeds", type=int, default=0)
    a = ap.parse_args()
    A = Path(a.archive)
    both = ("LR1", "LR9")
    # study, probe file, score glob, regex giving (gen, arm, seed), score file names (label: file)
    studies = [
        ("B2 (OLMo 1B)", "B2/probes/probes.jsonl", "B2/runs/OLMo-2-0425-1B/*/*/seed*", both,
         {"mid": "scores_mid.jsonl", "end": "scores_final.jsonl"}),
        ("FAM (Qwen3 1.7B)", "FAM/probes/probes.jsonl", "FAM/runs/Qwen3-1.7B-Base/*/*/seed*", both,
         {"end": "scores_final.jsonl"}),
        ("B7Bt (OLMo 7B)", "B2/probes/probes.jsonl", "B7Bt/runs/OLMo-2-1124-7B/*/*/seed*", both,
         {"end": "scores_final.jsonl"}),
        ("DR3 (Qwen3 1.7B)", "DR3/probes/probes.jsonl", "DR3/runs/D/*/seed*", both,
         {"156": "scores_ckpt156.jsonl", "313": "scores_ckpt313.jsonl", "626": "scores_final.jsonl"}),
        ("DR (scratch 0.41M)", "DR/probes/probes.jsonl", "DR/w6/runs/n20000_s2000_lr0.001_w6pre/*/seed*", ("LR1",),
         {"125": "scores_step125.jsonl.gz", "250": "scores_step250.jsonl.gz", "500": "scores_step500.jsonl.gz",
          "1000": "scores_step1000.jsonl.gz", "2000": "scores_final.jsonl.gz"}),
        ("W6b (scratch 0.41M)", "W6/b/out/probes.jsonl", "W6/b/out/runs/train/*/*/seed*", both,
         {"end": "scores_final.jsonl.gz"}),
        ("W6c (scratch 0.41M)", "W6/c/out/probes.jsonl", "W6/c/out/runs/train/*/*/seed*", both,
         {"end": "scores_final.jsonl.gz"}),
        ("W6e (scratch 0.41M)", "W6/e/out/probes.jsonl", "W6/e/out/runs/train/*/*/seed*", both,
         {"end": "scores_final.jsonl.gz"}),
    ]
    res = {}
    for name, pf, pat, gens, files in studies:
        prs = pairs_of(A / pf, gens)
        per = defaultdict(list)
        for d in sorted(A.glob(pat)):
            seed = int(re.search(r"seed(\d+)$", d.name).group(1))
            arm = d.parent.name
            rgen = d.parent.parent.name if d.parent.parent.name in both else None
            if a.max_seeds and seed % 1000 >= a.max_seeds and name.startswith("W6"):
                continue
            sub = {k: v for k, v in prs.items() if rgen is None or k[0] == rgen}
            for ck, fn in files.items():
                if not (d / fn).exists():
                    continue
                for kk, v in run_summary(load(d / fn), sub).items():
                    per[(arm, ck, kk)].append((seed, v))
        res[name] = {}
        for (arm, ck, kk), lst in sorted(per.items()):
            keys = lst[0][1].keys()
            res[name][f"{arm}|{ck}|{kk}"] = {"seeds": [s for s, _ in lst],
                                              **{k: LW.ci([v[k] for _, v in lst]) for k in keys if k != "n"},
                                              "n_items": lst[0][1]["n"],
                                              "per_seed": {k: [round(v[k], 4) for _, v in lst]
                                                           for k in ("G_set", "G_twin", "r_ne", "dp_set", "dp_twin")
                                                           if k in keys}}
        print(name, len(res[name]), "cells", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
