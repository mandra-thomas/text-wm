"""POST HOC (2026-12-15, descriptive): where the primary outcome P1 comes from, game by game.

Recomputes, with the frozen analysis's own functions (``wf.research.natcons.decision`` at 5203643), the per-game
aware-minus-blind count of settled-failing goal-object executions under propose-verify at the common threshold, and
lists every state at which the two prompts differ on that count (step, action, sign). Nothing here is a test; the
per-game sums reproduce the frozen ``primary`` totals.

    PYTHONPATH=. python3 scripts/research/natcons_p1_games_posthoc.py RUN_DIR OUT_JSON
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from wf.research.natcons import decision as D
from wf.research.natcons import states as S


def per_game(run_dir: Path, model: str, states: list[dict]) -> dict:
    sc = D.load_scores([run_dir / model], model)
    cal = D.common_thresholds(states, sc)
    games: dict[str, int] = defaultdict(int)
    rows = []
    for s in states:
        r = D.state_record(s, sc, D.thresholds_for(s, cal))
        a, b = r["pv@common|aware"], r["pv@common|blind"]
        d = a["sfg"] - b["sfg"]
        if d:
            games[r["game"]] += d
            rows.append({"game": r["game"], "t": s["t"], "sign": d, "action": a["action"] if d > 0 else b["action"]})
    return {"total": sum(games.values()), "games_nonzero": len(games), "per_game": dict(sorted(games.items())),
            "states": rows}


if __name__ == "__main__":  # pragma: no cover
    run_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    st = [s for s in S.load(S.STATES_FILE, (S.WITHLIST,)) if s["pop"] == S.WITHLIST]
    models = sorted(p.name for p in run_dir.iterdir() if p.is_dir())
    res = {"label": "POST HOC, descriptive: per-game P1 contributions (pv, common threshold), frozen code's functions",
           "models": {m: per_game(run_dir, m, st) for m in models}}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print({m: (v["total"], v["games_nonzero"]) for m, v in res["models"].items()})
