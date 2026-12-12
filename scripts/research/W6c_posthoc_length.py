"""POST HOC (2026-12-12, after W6c's results and W6d's review): where W6c's remaining settled-retry shift sits, by
whether the failed take is the last step (adjacent) and by history length. Reads W6c's archived scores only.

    python scripts/research/W6c_posthoc_length.py W6C_OUT
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w6 import run as R  # noqa: E402


def main(out):
    out = Path(out)
    P = {r["probe_id"]: r for r in map(json.loads, open(out / "probes.jsonl"))}
    sig = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
    vals = defaultdict(dict)
    for d in sorted((out / "runs/train").glob("*/*+*/seed*")):
        gen, arm, seed = d.parts[-3], d.parts[-2], int(d.name[4:])
        if not arm.endswith(("+retry", "+none")):
            continue
        L = defaultdict(dict)
        for r in R.read_gz(d / "scores_final.jsonl.gz"):
            L[r["probe_id"]][r["role"]] = r["L_full"]
        acc = defaultdict(list)
        for pid, t in P.items():
            if t.get("set") != "twin" or t.get("twin_type") != "retry" or t["gen"] != gen:
                continue
            a = P[t["twin_of"]]
            adj = list(a["hist"][-1][0]) == list(a["query"])
            band = "1-2" if a["hist_len"] <= 2 else "3-5"
            s = sig(L[a["probe_id"]]["aligned"]) - sig(L[a["probe_id"]]["other"])
            acc[f"{'adj' if adj else 'na'}|{band}"].append(s)
        vals[(gen, arm)][seed] = {k: (float(np.mean(v)), len(v)) for k, v in acc.items()}
    for gen in ("LR1", "LR9"):
        for add in ("none", "retry"):
            p, q = vals[(gen, f"P+{add}")], vals[(gen, f"PR+{add}")]
            line = []
            for k in ("adj|1-2", "adj|3-5", "na|1-2", "na|3-5"):
                d = [p[s][k][0] - q[s][k][0] for s in sorted(set(p) & set(q)) if k in p[s] and k in q[s]]
                if d:
                    m, se = np.mean(d), np.std(d, ddof=1) / math.sqrt(len(d))
                    n = p[sorted(p)[0]].get(k, (0, 0))[1]
                    line.append(f"{k} (n={n}): {m:+.3f} ({m - 2.0 * se:+.3f} to {m + 2.0 * se:+.3f})")
            print(gen, add, "P - PR settled-retry shift:", "; ".join(line))


if __name__ == "__main__":
    main(sys.argv[1])
