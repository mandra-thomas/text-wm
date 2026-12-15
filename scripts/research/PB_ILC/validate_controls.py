"""Run the planted cases through the same readings as the house.  python scripts/research/PB_ILC/validate_controls.py OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from wf.research.ilc import contrasts as C  # noqa: E402
from wf.research.ilc import planted as P  # noqa: E402

LEVEL, SEEDS = 0.9875, 1000
ok_all, out = True, {}
for name, case in P.CASES.items():
    L = np.array([P.simulate(case, "loop", s) for s in range(SEEDS)])
    fr, rec = (np.array([P.simulate(case, a, s) for s in range(SEEDS)]) for a in ("frozen", "recode"))
    r = C.separate(L[:, 0], L[:, 1], fr, rec, P.simulate(case, "population", 0), LEVEL)
    chk = {}
    for k, want in P.EXPECT[name].items():
        got = r[k]["reading"]
        chk[k] = got == want if want != "nonzero" else got in ("positive", "negative")
    ok_all &= all(chk.values())
    out[name] = {"readings": r, "expected": P.EXPECT[name], "ok": chk}
    print(name, {k: (round(v["mean"], 3), v["reading"]) if isinstance(v, dict) else round(v, 3) for k, v in r.items()}, chk)
print("ALL CASES READ AS PLANTED:", ok_all)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps({"level": LEVEL, "seeds": SEEDS, "all_ok": bool(ok_all), "cases": out}, indent=1,
                                            default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
