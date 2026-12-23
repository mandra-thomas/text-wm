"""TJF null simulation (part 3): S null plants (no arm effect), the full family analysis of each presentation at B
resamples, rejection share per primary endpoint and family-wise. Expected under the null: about alpha/m or less per
endpoint after Holm (m = 4 event-cut, 2 full) and at most 0.05 family-wise. Per-seed checkpoint and resume.

    python scripts/tjf_null_sim.py --seeds 200 --B 2000 --out null_sim.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.planted import tjf_plant as P  # noqa: E402
from wf.research.tjf import analysis as A  # noqa: E402

GOOD = {"G0": {"single_tokens": True}, "G4": {"pass": True}, "G-NUM": {"pass": True}}
AGENTS = ["qwen3-8b", "llama3.1-8b"]


def one(seed: int, B: int, n_games: int) -> dict:
    tr, rows = P.make(seed=10_000 + seed, n_games=n_games)
    d = A.Data.from_rows(tr, rows)
    out = {}
    for pres in ("event", "full"):
        ctx = A.Ctx(model="null", pop="B", pres=pres, B=B, gates_file=dict(GOOD), admitted=AGENTS)
        r = A.analyse(d, ctx, secondary=False)
        out[pres] = {k: {"reading": e.get("reading"), "p_boot_holm": e.get("p_boot_holm"),
                         "p_flip_holm": e.get("p_flip_holm"), "estimate": e.get("estimate")}
                     for k, e in r["family"]["endpoints"].items()}
    return out


def summarise(per: dict) -> dict:
    s = {}
    for pres in ("event", "full"):
        eps = sorted({k for v in per.values() for k in v[pres]})
        n = len(per)
        rej = {k: sum(v[pres][k]["reading"] == "difference" for v in per.values()) / n for k in eps}
        fw = sum(any(v[pres][k]["reading"] == "difference" for k in eps) for v in per.values()) / n
        s[pres] = {"n_seeds": n, "rejection_share": rej, "familywise": fw, "holm_over": len(eps)}
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--n-games", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    st = json.loads(out.read_text()) if out.exists() else {"B": a.B, "n_games": a.n_games, "per_seed": {}}
    if (st["B"], st["n_games"]) != (a.B, a.n_games):
        raise SystemExit("existing output has other settings: refused")
    for s in range(a.seeds):
        if str(s) in st["per_seed"]:
            continue
        t0 = time.time()
        st["per_seed"][str(s)] = one(s, a.B, a.n_games)
        st["per_seed"][str(s)]["seconds"] = round(time.time() - t0, 1)
        st["summary"] = summarise({k: v for k, v in st["per_seed"].items()})
        tmp = out.with_name(out.name + ".tmp"); tmp.write_text(json.dumps(st, indent=1)); os.replace(tmp, out)
        print(s, st["per_seed"][str(s)]["seconds"], flush=True)
    print(json.dumps(st["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
