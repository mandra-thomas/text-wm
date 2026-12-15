"""Open the sealed HCX scores of one model and run the pre-specified analysis (CPU, under a minute).

    python scripts/research/hcx_analyse.py --run <copy of runs/<tag>/main/llama3.1-8b> --model llama3.1-8b \
        --archive ../text-wm-runs-archive --out notes/research/HCX_analysis

Refuses unless the analysis code and the design note are committed and unmodified (their commit is recorded), and unless
the run is COMPLETE. The gates are written first; if one fails, no shift is computed. Each model is read on its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.hcx import analysis as A  # noqa: E402
from wf.research.hcx import scores as SC  # noqa: E402
from wf.research.hcx import table as TB  # noqa: E402
from wf.research.natcons import states as ST  # noqa: E402

FROZEN = ["wf/research/hcx", "wf/research/hc", "wf/research/natcons", "scripts/research/hcx_analyse.py",
          "notes/research/HCX_design.md", "data/hc"]


def line(name: str, r: dict, scale: float = 1.0, digits: int = 2) -> str:
    f = lambda x: f"{x * scale:+.{digits}f}"
    n = f", {r['n_states']} states" if "n_states" in r else ""
    if "ci95" not in r:
        return f"- {name}: not computed{n}"
    tail = f"; Holm p {r['p_holm']:.4g}; reading: {r['reading']}" if "reading" in r and "p_holm" in r else (
        f"; {r['reading']}" if "reading" in r else "")
    return f"- {name}: {f(r['estimate'])} (95% {f(r['ci95'][0])} to {f(r['ci95'][1])}; 90% {f(r['ci90'][0])} to {f(r['ci90'][1])}{n}){tail}"


def report(model: str, res: dict) -> str:
    R, D, P = res["roles"], res["decisions"], res["planners"]
    s1 = R["primary"]["S1_shift_on_useful_steps"]
    out = [f"# HCX analysis: {model}", "", f"Analysis commit {res['commit']}. Gates: {json.dumps(res['gates'])}", "",
           "Every scored action works. Shifts are with the task line minus without any task line.", "",
           "## Primary family (nats, newly scored actions, same state)", ""]
    out += [line(k, r) for k, r in R["primary"].items()]
    out += ["", "First primary, exact split:", line("uniform part (the state's other actions)", s1["uniform_part"]),
            line("specific part", s1["specific_part"]), line("in probability points", s1["probability_scale"], 100),
            line("complete sets (archived actions included)", s1["complete_sets"]), "",
            "## Decision family (complete sets)", "", line("D1 ranking, points of correctly ordered pairs", D["D1_ranking"], 100),
            line("D2 veto, points of useful steps accepted", D["D2_veto"], 100),
            line("D2 uniform part", D["D2_veto"]["uniform_part"], 100), line("D2 specific part", D["D2_veto"]["specific_part"], 100)]
    T = res["attribution"]
    out += ["", "## Attribution (swapped-task job, separate family)", "", T["status"], ""]
    if "family" in T:
        out += [line(k, r) for k, r in T["family"].items()]
        out += [line(f"{c}: {k}", r) for c, x in T["contrasts"].items() for k, r in x.items()]
        out += [line(k, r, 100) for k, r in T["decisions"].items()]
    out += ["", "## Secondary: planner regret per episode (actions, reference without hindsight)", ""]
    for rule, b in P.items():
        out += [f"### {rule}", "", "; ".join(f"{k} {v:.3f}" for k, v in b["regret_per_episode"].items()), ""]
        out += [line(k, b[k]) for k in ("P1_ordinary_minus_neutral", "P1b_ordinary_minus_sham", "P2_injected_minus_sham",
                                         "P3_corrected_minus_ordinary", "injection_slope")] + [""]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=SC.MODELS)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--swap-run", type=Path, default=None, help="copy of the swapped-task job's folder (section 12)")
    a = ap.parse_args()
    git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True, check=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", *FROZEN)
    if dirty:
        print(f"analysis code or design note not committed; the scores stay sealed:\n{dirty}")
        return 2
    if not (a.run / "COMPLETE").exists():
        print("the run has no COMPLETE marker; not opened")
        return 2
    d = A.prepare(TB.read(ROOT / TB.TABLE))
    L = SC.load_run(a.run, a.model, a.archive, d)
    out = a.out / a.model
    out.mkdir(parents=True, exist_ok=True)
    res = {"model": a.model, "commit": git("rev-parse", "HEAD"), "gates": L["gates"],
           "scores_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.run.glob("scores_*.jsonl"))}}
    if not L["gates"]["passed"]:
        res["reading"] = "not assessable: a gate failed; no shift was computed"
        (out / "metrics.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res["gates"], indent=1))
        return 5
    res.update(A.analyse(d, L["aware"], L["blind"], SC.TAU[a.model]))
    if a.swap_run is None:
        res["attribution"] = {"status": "swapped-task job not available: no shift above is attributed to this object or to any task"}
    else:
        S = SC.load_swapped(a.swap_run, a.model, a.archive, d, ST.load(ROOT / SC.SWAP_STATES, (ST.WITHLIST,)))
        res["attribution"] = {"gates": S["gates"], "status": "computed" if S["gates"]["passed"] else
                              "not assessable: a gate of the swapped-task job failed"}
        if S["gates"]["passed"]:
            res["attribution"].update(A.attribution_block(d, L["aware"], L["blind"], S["swapped"], S["use"], SC.TAU[a.model]))
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / "report.md").write_text(report(a.model, res))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n"
                                            for f in ("metrics.json", "report.md")))
    print(report(a.model, res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
