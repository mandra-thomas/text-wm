"""W3 smoke gate (notes/research/W3_oracle_info_design.md, section 9). The single writer of gates/gate.json.

    python -m wf.research.w3.gate --root W3DIR --items F --items-sha S --x2-root X2DIR --commit TAGCOMMIT --limit N
        --wall-a H --wall-b H --out W3DIR/gates/gate.json

Reads only validity and cost: completeness, finiteness, item hashes, the run's commit and GPU, the tokenization check,
the median yes-plus-no mass, the reproduction of X2's stored L0 scores, and timing. No difference between task lines
or conditions is computed. Pass needs every check for both primary models (job A); the secondary models (job B) run
only if their own checks pass and their projected time fits job B's wall time (`run_secondary`).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

from wf.research.w3 import prompts as P

PRIMARY_JOB = ("qwen3-8b", "olmo2-7b-instruct")      # X2's claim set (x2_results.md section 3)
SECONDARY_JOB = ("llama3.1-8b", "mistral-7b-v0.3")  # fail X2's gate in TextWorld; scored for the failure-mode readout
REPRO_MAX = 0.05     # nats, largest absolute difference from X2's stored L0 score
MASS_MIN = 0.5
WALL_FRACTION = 0.85


def check_model(root: Path, x2_root: Path, model: str, items: list[dict], commit: str, items_sha: str) -> dict:
    from wf.research.w3.analysis import _rows, reproduction

    d = Path(root) / "smoke" / model
    rec: dict = {"problems": []}
    pr = rec["problems"]
    rows = _rows(d / "scores.jsonl")
    want = {(t["id"], P.key(*u)) for t in items for u in P.units(t, smoke=True)}
    have = [(r["transition_id"], r["condition"]) for r in rows]
    rec["n_expected"], rec["n_records"] = len(want), len(rows)
    if set(have) != want or len(have) != len(want):
        pr.append("smoke units incomplete or duplicated")
    hashes = {t["id"]: t["item_hash"] for t in items}
    if not all(hashes.get(r["transition_id"]) == r["item_hash"] for r in rows):
        pr.append("item hash mismatch")
    if not all(isinstance(r["L"], (int, float)) and math.isfinite(r["L"]) for r in rows):
        pr.append("non-finite score")
    masses = [r["first_mass"] for r in rows if r.get("first_mass") is not None]
    rec["mass_median"] = st.median(masses) if masses else 0.0
    by = {}
    for r in rows:
        by.setdefault(f"{r['cond']}|{r['readout']}", []).append(r.get("first_mass") or 0.0)
    rec["mass_median_by_condition"] = {k: st.median(v) for k, v in sorted(by.items())}
    if rec["mass_median"] < MASS_MIN:
        pr.append(f"median yes/no mass {rec['mass_median']:.3f} below {MASS_MIN}")
    meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
    rec["run_meta"] = {k: meta.get(k) for k in ("commit", "clean", "gpu", "items_sha256", "revision", "jobs")}
    if meta.get("commit") != commit:
        pr.append(f"smoke commit {meta.get('commit')} is not the tag commit {commit}")
    if meta.get("clean") is not True:
        pr.append("smoke tree not clean")
    if "L40S" not in str(meta.get("gpu")):
        pr.append(f"smoke GPU {meta.get('gpu')}")
    if meta.get("items_sha256") != items_sha:
        pr.append("smoke items SHA-256 differs")
    tc = sorted(d.glob("tokenization_checks_*.json"))
    if not tc or not all(json.loads(p.read_text()).get("ok") for p in tc):
        pr.append("tokenization check missing or failed")
    rep = reproduction(Path(root), Path(x2_root), model)
    rec["reproduction"] = rep
    if rep["n"] != rep["n_smoke"] or rep["n"] == 0 or not (rep["max_abs"] <= REPRO_MAX):
        pr.append(f"L0 reproduction of X2's stored scores failed: {rep}")
    tim = [json.loads(x) for x in (d / "timing.jsonl").read_text().splitlines()] if (d / "timing.jsonl").exists() else []
    n_sc = sum(t["n_scored"] for t in tim)
    s_per = sum(t["score_s"] for t in tim) / n_sc if n_sc else float("nan")
    load = max((t["load_and_checks_s"] for t in tim), default=float("nan"))
    rec["seconds_per_unit"], rec["load_and_checks_s"] = s_per, load
    rec["ok"] = not pr
    return rec


def evaluate(root: Path, x2_root: Path, items_all: list[dict], items_sha: str, commit: str, limit: int,
             wall_a: float, wall_b: float) -> dict:
    items = P.scored(items_all, limit)
    full_units = sum(len(P.units(t)) for t in P.scored(items_all))
    per = {m: check_model(root, x2_root, m, items, commit, items_sha) for m in PRIMARY_JOB + SECONDARY_JOB}
    for m, r in per.items():
        # the full job also runs the tokenization check on 20 pairs and loads the model; count load twice
        r["projected_h"] = (r["seconds_per_unit"] * full_units + 2 * r["load_and_checks_s"]) / 3600
    proj_a = sum(per[m]["projected_h"] for m in PRIMARY_JOB)
    proj_b = sum(per[m]["projected_h"] for m in SECONDARY_JOB)
    ok_a = all(per[m]["ok"] for m in PRIMARY_JOB) and proj_a <= WALL_FRACTION * wall_a
    ok_b = ok_a and all(per[m]["ok"] for m in SECONDARY_JOB) and proj_b <= WALL_FRACTION * wall_b
    problems = [f"{m}: {p}" for m, r in per.items() for p in r["problems"]]
    if not proj_a <= WALL_FRACTION * wall_a:
        problems.append(f"job A projected {proj_a:.2f} h over {WALL_FRACTION} x {wall_a} h")
    if not proj_b <= WALL_FRACTION * wall_b:
        problems.append(f"job B projected {proj_b:.2f} h over {WALL_FRACTION} x {wall_b} h (secondary models not run)")
    return {"pass": bool(ok_a), "run_secondary": bool(ok_b), "commit": commit, "items_sha256": items_sha,
            "limit": limit, "full_units_per_model": full_units, "projected_h": {"job_a": proj_a, "job_b": proj_b},
            "wall_h": {"job_a": wall_a, "job_b": wall_b}, "models": {"job_a": list(PRIMARY_JOB),
                                                                       "job_b": list(SECONDARY_JOB)},
            "per_model": per, "problems": problems}


def main(argv=None) -> int:
    from wf.research import x1
    from wf.research.w3.frozen import check

    ap = argparse.ArgumentParser(prog="wf.research.w3.gate")
    ap.add_argument("--root", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True); ap.add_argument("--x2-root", required=True)
    ap.add_argument("--commit", required=True); ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--wall-a", type=float, required=True); ap.add_argument("--wall-b", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        got = check(Path(a.items), Path(a.x2_root))
        g = evaluate(Path(a.root), Path(a.x2_root), x1.load_items(a.items, a.items_sha), a.items_sha, a.commit,
                     a.limit, a.wall_a, a.wall_b)
        g["prompts_sha256"] = got["prompts_sha256"]
    except SystemExit as e:  # a frozen-input mismatch is a gate failure, written as such
        g = {"pass": False, "run_secondary": False, "commit": a.commit, "problems": [f"frozen inputs: {e}"]}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(g, indent=1, default=str) + "\n")
    print(json.dumps({k: g.get(k) for k in ("pass", "run_secondary", "projected_h", "problems")}, indent=1, default=str))
    return 0 if g["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
