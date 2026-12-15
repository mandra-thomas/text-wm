"""Open the sealed HCX scores of one model and run the pre-specified analysis (CPU, under a minute).

    python scripts/research/hcx_analyse.py --tag research-HCX-analysis-frozen-2026-12-15 \\
        --run <copy of runs/<scoring tag>/main/llama3.1-8b> [--swap-run <copy of runs/<swap tag>/swapped/llama3.1-8b>] \\
        --model llama3.1-8b --archive ../text-wm-runs-archive --out notes/research/HCX_analysis

Refuses unless the analysis code, the design note and the data files are committed, unmodified and equal to the given
frozen tag, and unless the run is COMPLETE. The gates are written first; if one fails, no shift is computed. Without the
second job the results go to <out>/<model>/main_only/, with it to <out>/<model>/with_second_job/: the two never overwrite
each other. The primary family is the same in both; the version with the second job is the main one for the decision
family, because only it has complete action sets (HCX_design.md, section 5). Each model is read on its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.hcx import analysis as A  # noqa: E402
from wf.research.hcx import scores as SC  # noqa: E402
from wf.research.hcx import table as TB  # noqa: E402
from wf.research.natcons import states as ST  # noqa: E402

FROZEN = ["wf/research/hcx", "wf/research/hc", "wf/research/natcons", "scripts/research/hcx_analyse.py",
          "notes/research/HCX_design.md", "notes/research/hcx_power.json", "data/hc"]
TAG = re.compile(r"research-HCX-analysis-(frozen|deviation)-.+")


def check_frozen(tag: str, root: Path = ROOT) -> str | None:
    """None if the frozen files are committed and equal to the tag's, else the reason to refuse."""
    git = lambda *x: subprocess.run(["git", "-C", str(root), *x], capture_output=True, text=True)
    if not TAG.fullmatch(tag):
        return f"{tag} is not an HCX analysis tag"
    if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
        return f"tag {tag} not found"
    dirty = git("status", "--porcelain", "--", *FROZEN).stdout.strip()
    if dirty:
        return f"frozen files are not committed:\n{dirty}"
    diff = git("diff", "--name-only", tag, "HEAD", "--", *FROZEN).stdout.strip()
    return f"frozen files differ from {tag}:\n{diff}" if diff else None


def line(name: str, r: dict, scale: float = 1.0, digits: int = 2) -> str:
    f = lambda x: f"{x * scale:+.{digits}f}"
    n = f", {r['n_states']} states" if "n_states" in r else ""
    if "ci95" not in r:
        return f"- {name}: not computed{n}"
    tail = f"; Holm p {r['p_holm']:.4g}" if "p_holm" in r else ""
    tail += f"; **{r['reading']}**" if "reading" in r else ""
    tail += f"; may be called: {r['may_be_called']}" if "may_be_called" in r else ""
    return f"- {name}: {f(r['estimate'])} (95% {f(r['ci95'][0])} to {f(r['ci95'][1])}; 90% {f(r['ci90'][0])} to {f(r['ci90'][1])}{n}){tail}"


def offsets(model: str) -> dict[str, tuple[float, float]]:
    """The two simulated estimates when the task line shifts nothing on average (hcx_power.json), as shares."""
    p = json.loads((ROOT / "notes/research/hcx_power.json").read_text())["models"][model]["scenarios"]
    return {k: (p["no_mean_shift"][k]["mean_estimate"], p["noise_independent"][k]["mean_estimate"])
            for k in ("D1", "DG", "D2")}


def report(model: str, res: dict, offs: dict | None = None) -> str:
    R, D, P, T = res["roles"], res["decisions"], res["planners"], res["attribution"]
    s1 = R["primary"]["S1_shift_on_useful_steps"]
    out = [f"# HCX analysis: {model}", "", f"Frozen analysis {res.get('tag')}, commit {res['commit']}. Gates: {json.dumps(res['gates'])}", "",
           f"Every scored action works. Shifts are with the task line minus without any task line. Decisions use the "
           f"{res['states']['with_complete_scores']} of {res['states']['all']} states whose every action has both scores. Single-candidate actions: {res['gates'].get('fill_gate', {}).get('status')}.", "",
           "## Readings (written by the code from the categories below)", ""]
    out += [f"- {k}: {v}" for k, v in res["reading"].items()] + [f"- source: {T.get('source_words', T['status'])}"]
    out += ["", "## Primary family (nats, newly scored actions, same state)", ""]
    for k, r in R["primary"].items():
        out.append(line(k, r))
        out += ["  " + line(x, r[x]) for x in ("own_shift", "within_go_to", "without_useful_steps", "against_other_not_go_to", "matched_on_blind_score", "matched_on_mean_score",
                                                "with_archived_actions") if x in r]
        out.append("  " + line("in probability points", r["probability_scale"], 100))
    out += ["  " + line("S1 uniform part (the state's other actions)", s1["uniform_part"]), "  " + line("S1 specific part", s1["specific_part"])]
    out += ["", "S1 by room and for states without a swap object:", ""] + [line(k, r) for k, r in R["S1_by_group"].items()]
    out += ["", "## Decision family (points)", ""]
    for short, k in (("D1", "D1_ranking"), ("DG", "DG_ranking_against_useless_goal_actions"), ("D2", "D2_veto")):
        o = f"; with no mean shift, {100 * offs[short][0]:+.1f} (archived noise) or {100 * offs[short][1]:+.1f} (independent noise)" if offs else ""
        out.append(line(k, D[k], 100, 1) + o)
        out.append("  by room: " + ", ".join(f"{r} {100 * v:+.1f}" for r, v in D[k]["by_room"].items()))
    out += [line("D2 uniform part", D["D2_veto"]["uniform_part"], 100, 1), line("D2 specific part", D["D2_veto"]["specific_part"], 100, 1)]
    out += ["", "## Attribution (second job, separate family)", "", T["status"], ""]
    if "family" in T:
        out += [line(k, r) for k, r in T["family"].items()]
        out.append(line("T3 against other actions that are not \"go to\"", T["T3_against_other_not_go_to"]))
        out.append(line("T1 minus T2", T["level_useful_steps"]["any_task_minus_this_object"]))
        out += [line(f"{k}, swap and goal object both or neither seen", r) for k, r in T.get("matched_on_seen", {}).items()]
        out += [line(f"{c}: {k}", r) for c, x in T["contrasts"].items() for k, r in x.items()]
        out += [line(k, r, 100, 1) for k, r in T["decisions"].items()]
    out += ["", "## Secondary, descriptive: planner regret per episode (actions, reference without hindsight)", ""]
    for rule, b in P.items():
        out += [f"### {rule}", "", "; ".join(f"{k} {v:.3f}" for k, v in b["regret_per_episode"].items()), ""]
        out += [line(k, b[k]) for k in ("P1_ordinary_minus_neutral", "P1b_ordinary_minus_sham", "P2_injected_minus_sham",
                                         "P3_corrected_minus_ordinary", "injection_slope")] + [""]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=SC.MODELS)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--swap-run", type=Path, default=None)
    a = ap.parse_args()
    bad = check_frozen(a.tag)
    if bad:
        print(f"the scores stay sealed: {bad}")
        return 2
    if not (a.run / "COMPLETE").exists():
        print("the run has no COMPLETE marker; not opened")
        return 2
    ctx = json.loads((ROOT / SC.CONTEXT).read_text())
    d = A.prepare(TB.read(ROOT / TB.TABLE), ctx["room_of_game"])
    L = SC.load_run(a.run, a.model, a.archive, d, second_job=a.swap_run)
    out = a.out / a.model / ("with_second_job" if a.swap_run else "main_only")
    out.mkdir(parents=True, exist_ok=True)
    sha = lambda p: {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.glob("scores_*.jsonl"))}
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    res = {"model": a.model, "tag": a.tag, "commit": head, "gates": L["gates"], "scores_sha256": sha(a.run),
           "second_job_scores_sha256": sha(a.swap_run) if a.swap_run else None}

    S = SC.load_swapped(a.swap_run, a.model, a.archive, d, ST.load(ROOT / SC.SWAP_STATES, (ST.WITHLIST,))) if a.swap_run else None
    gate_text = json.dumps({"main": L["gates"], "second_job": S["gates"] if S else None}, indent=1) + "\n"
    (out / "gates.json").write_text(gate_text)  # on disk before any shift is computed

    def write(text: str | None) -> None:
        files = {"gates.json": gate_text, "metrics.json": json.dumps(res, indent=1, default=float) + "\n", **({"report.md": text} if text else {})}
        for n, t in files.items():
            (out / n).write_text(t)
        (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(t.encode()).hexdigest()}  {n}\n" for n, t in files.items()))

    if not L["gates"]["passed"]:
        res["reading"] = "not assessable: a gate failed; no shift was computed"
        write(None)
        print(json.dumps(res["gates"], indent=1))
        return 5
    seen = ctx["swap_object_seen"]
    res.update(A.analyse(d, L["aware"], L["blind"], SC.TAU[a.model], no_swap=np.array([s not in seen for s in d.sids]),
                         null=offsets(a.model)))
    res["attribution"] = {"status": "second job not available: every shift is an effect of showing this task line instead of none; "
                                    "its source (any task, or this object) is open"}
    if S:
        res["attribution"] = {"gates": S["gates"], "status": "computed" + ("" if S["gates"]["complete"] else " on the finished games only")
                              if S["gates"]["passed"] else "not assessable: a gate of the second job failed; the source is open"}
        if S["gates"]["passed"]:
            T = A.attribution_block(d, L["aware"], L["blind"], S["swapped"], S["use"], SC.TAU[a.model],
                                    np.array([seen.get(s, False) for s in d.sids]))
            res["attribution"].update(T)
            res["reading"]["goal_tilt"] = A.goal_tilt(res["roles"]["primary"]["R3_goal_actions_of_no_use_minus_useful_steps"],
                                                      T["family"]["T3_this_object_on_goal_actions_minus_useful_steps"],
                                                      T["contrasts"]["R3_goal_actions_of_no_use_minus_useful_steps"]["total"],
                                                      T["T3_against_other_not_go_to"])
    txt = report(a.model, res, offsets(a.model))
    write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
