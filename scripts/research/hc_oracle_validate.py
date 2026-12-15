"""Validation of the ALFWorld full-information oracle against the engine's labels only (no model score).

    python scripts/research/hc_oracle_validate.py --archive ../text-wm-runs-archive --out notes/research/hc_analysis

Writes OUT/hc_oracle_validation.json: game matching (exact / approximate / unmatched), the oracle's feasibility
verdicts against the engine's ``failed`` labels with and without the receptacles inferred to share a spot (the
inference uses the same labels, so agreement with it is partly by construction), the cost-to-go after each working
candidate's real reply against the engine's ``won`` label, and the distribution of regrets.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.hc import alf_oracle as O  # noqa: E402
from wf.research.natcons import archive as NA  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    games = O.read_games(str(a.archive / "ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl"))
    recs = defaultdict(list)
    for r in O.iter_label_records(sorted(glob.glob(str(a.archive / NA.S1B_LABEL / "shard_*/labels.jsonl")))):
        recs[r["game_id"]].append(r)
    m = O.match_games(games, recs)
    feas = {"with_colocation": Counter(), "without_colocation": Counter()}
    won, reg = Counter(), Counter()
    for gid, rs in recs.items():
        G = m["games"].get(gid)
        if G is None:
            continue
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        co = G.coloc
        for r in rs:
            st = O.replay_history(G, r["history_text"], verb)
            for c in r["candidates"]:
                eng = not c["failed"]
                for name, cl in (("with_colocation", co), ("without_colocation", {})):
                    G.coloc = cl
                    pf = O.oracle_feasible(G, st, c["action"])
                    feas[name]["not_modelled" if pf is None else ("agree" if pf == eng else "disagree")] += 1
                G.coloc = co
                if eng:
                    s2 = O.state_after(G, st, c["action"], c["true_obs"], verb)
                    won[f"won={bool(c['won'])}|cost_after_0={O.cost_to_go(G, s2) == 0}"] += 1
                reg[str(O.action_regret(G, st, c["action"], c["true_obs"] or O.NOTHING, bool(c["won"]), verb)["regret"])] += 1
    out = {"games": len(recs), "matched": len(m["games"]),
           "approximate": sorted(g for g, d in m["diag"].items() if d.get("matched") and not d.get("exact")),
           "unmatched": sorted(g for g, d in m["diag"].items() if not d.get("matched")),
           "feasibility": {k: dict(v) for k, v in feas.items()}, "won_check": dict(won), "regret_counts": dict(reg)}
    (a.out / "hc_oracle_validation.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
