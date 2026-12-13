"""The planted-learner acceptance run (notes/research/ESp_design.md, section 12), on the real analysis code.

    python scripts/research/ESp_planted.py OUT.json [NSIM]
Calibrated noise: each learner's expected rows (plus the platform rule's noise firing, at most 5%) in at least 85% of
runs, and forbidden rows in at most 2% (5% where the forbidden rows are reachable only through the naming gate's
unadjusted one-sided 2.5% test). The pessimistic distribution is reported beside it. Exits 1 if any learner fails.
About 3 minutes at NSIM 400 on one core (run on ICE in the prep job; the test suite runs a smaller version).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.esp import planted as PL  # noqa: E402

GATE_ONLY = {"naming dilution (ELSE and FJ)", "FJ goal term shrunk to 0.3, drop 1.0",
             "legitimate use kept"}   # T4's nominal false-difference rate is about 1.7% (Holm over three, two-sided)
# The thresholds are design section 12's (85% expected, 2% forbidden; 5% for learners whose forbidden rows are reachable
# only through the naming gate, and for the legitimate-kept learner, whose forbidden rows are T4's own
# false differences at a nominal 1.7%). The legitimate-kept learner accepts II.1 or II.4, because T4's equivalence power at
# SD 0.2 is about 0.8 (section 13), and must also reach II.1 itself in at least 70% of runs, so that a bug making II.1
# unreachable cannot pass.


def verdict(name, v):
    i5 = v["shares"].get("I.5", 0.0) if "I.5" not in v["expected"] else 0.0
    ok_exp = v["expected_share"] + min(i5, 0.05) >= 0.85
    ok_forb = v["forbidden_share"] <= (0.05 if name in GATE_ONLY else 0.02)
    ok_min = v["shares"].get("II.1", 0.0) >= 0.70 if name == "legitimate use kept" else True
    return bool(ok_exp and ok_forb and ok_min)


if __name__ == "__main__":
    nsim = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    cal, pes = PL.acceptance(nsim, "calibrated"), PL.acceptance(nsim, "pessimistic")
    res = {}
    for name in cal:
        res[name] = {"calibrated": cal[name], "pessimistic": pes[name], "pass": verdict(name, cal[name])}
        print(f"{'PASS' if res[name]['pass'] else 'FAIL'} {name}: expected {cal[name]['expected_share']:.3f} "
              f"forbidden {cal[name]['forbidden_share']:.3f} | pessimistic expected {pes[name]['expected_share']:.3f} "
              f"forbidden {pes[name]['forbidden_share']:.3f}", flush=True)
    clean = json.loads(json.dumps(res, default=lambda x: float(x) if hasattr(x, "__float__") else str(x)))
    Path(sys.argv[1]).write_text(json.dumps(clean, indent=1, sort_keys=True))
    sys.exit(0 if all(v["pass"] for v in res.values()) else 1)
