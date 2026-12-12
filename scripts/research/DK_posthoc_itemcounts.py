"""DK-D1 (post hoc, descriptive): per-item dissociation counts across seeds, from B2's final scores.

    python scripts/research/DK_posthoc_itemcounts.py --b2-runs B2/runs --b2-probes PROBES --out FILE
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.dk import metrics as M  # noqa: E402

_spec = importlib.util.spec_from_file_location("B2_analysis", Path(__file__).resolve().parent / "B2_analysis.py")
B2A = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B2A)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2-runs", required=True); ap.add_argument("--b2-probes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    probes = B2A.load_probes(a.b2_probes)
    per = defaultdict(dict)
    for gen in ("LR1", "LR9"):
        for arm in ("P", "PR", "S", "Q", "PRm"):
            for d in sorted((Path(a.b2_runs) / "OLMo-2-0425-1B" / gen / arm).glob("seed*")):
                recs = M.item_records(B2A.read_jsonl(d / "scores_final.jsonl"), probes)
                for t in M.TYPES:
                    per[(arm, gen, t)][int(d.name[4:])] = [x for x in recs if x["type"] == t]
    out = {"note": "DK-D1, post hoc descriptive; no test", "cells": {}}
    for (arm, gen, t), ps in sorted(per.items()):
        Mx = M.item_matrix(ps)
        n = len(Mx["seeds"])
        k = Mx["D"].sum(1).astype(int)
        cell = {"n_seeds": n, "n_items": len(k), "hist": np.bincount(k, minlength=n + 1).tolist(),
                "max_k": int(k.max()) if len(k) else None, "n_k_ge_n_minus_2": int((k >= n - 2).sum()),
                "n_k_ge_half": int((k >= n / 2).sum())}
        hl = Mx["hist_len"]
        if (k >= n / 2).any() and (k < n / 2).any():
            cell["mean_hist_len_k_ge_half"] = float(hl[k >= n / 2].mean())
            cell["mean_hist_len_rest"] = float(hl[k < n / 2].mean())
        if arm == "P" and t in ("retry", "locked"):
            top = np.argsort(-k, kind="stable")[:8]
            cell["top_items"] = [{"probe_id": Mx["probe_id"][i], "k_of_n": [int(k[i]), n],
                                  "hist": probes[Mx["probe_id"][i]]["hist"], "query": probes[Mx["probe_id"][i]]["query"],
                                  "r_mean": float(Mx["r"][i].mean()), "g_mean": float(Mx["g"][i].mean()),
                                  "p_al_mean": float(np.mean([M.sig(v) for v in Mx["l_al"][i]]))} for i in top]
        out["cells"][f"{arm}|{gen}|{t}"] = cell
    tmp = Path(a.out + ".tmp"); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(tmp, "w"), indent=1); tmp.replace(a.out)
    print("written", a.out)


if __name__ == "__main__":
    main()
