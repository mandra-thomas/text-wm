"""F3 smoke gate (notes/research/F3_belief_design.md, section 9). Single writer of gates/gate.json.

    python -m wf.research.f3.gate --smoke-root ROOT/smoke --tw-items F --tw-sha S --alf-items F --alf-sha S \
        --arms qwen_block,qwen_plain,olmo --commit TAGCOMMIT --probes-sha SHA --x2-root X2DIR --wall-min 65 --out G

Reads only completeness, finiteness, answer-token mass, tokenization checks, the reproduction of X2's stored yes/no
scores (chat arms) and timing: no aligned-minus-swapped difference and no competence statistic. Each arm passes or
fails on its own; "arms" lists those that passed and "pass" is true if any did. A main job runs only a listed arm.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from wf.research import x1
from wf.research.f3 import probes as P
from wf.research.f3.analysis import MASS_MIN, probe_mass, read_rows, reproduction

WALL_FRACTION = 0.90


def evaluate(smoke_root: Path, sets: dict, arms, commit: str, probes_sha: str, full_units: dict,
             x2_root: Path | None, wall_min: float, limit: int = 8) -> dict:
    from wf.research.f3.score import ARMS as SA

    problems: dict = {}
    per: dict = {}
    for arm in arms:
        bad = problems.setdefault(arm, [])
        proj = 0.0
        for env, full_items in sets.items():
            items = P.limit_pairs(full_items, limit)
            d = Path(smoke_root) / env / arm
            rec = per.setdefault(f"{arm}|{env}", {})
            load = lambda f: json.loads((d / f).read_text()) if (d / f).exists() else {}  # noqa: E731,B023
            rows, meta = read_rows(d / "scores.jsonl"), load("run_meta.json")
            hashes = {t["id"]: t["item_hash"] for t in items}
            want = {(t["id"], P.condition(*u)) for t in items for u in P.units(t)}
            mass = probe_mass(rows)
            low = [f"{k}|{p}" for k in ("succ", "loc") for p in P.POLS if mass.get(f"{k}|{p}", 0.0) < MASS_MIN]
            checks = {
                "complete": {(r["id"], r["condition"]) for r in rows} == want and len(rows) == len(want),
                "hashes": all(hashes.get(r["id"]) == r["item_hash"] for r in rows),
                "finite": all(isinstance(r["L"], (int, float)) and math.isfinite(r["L"]) for r in rows),
                "commit": meta.get("commit") == commit,
                "gpu": "L40S" in (meta.get("gpu") or ""),
                "probes": meta.get("probes_sha256") == probes_sha,
                "tokenization": load("tokenization_checks.json").get("ok") is True,
                "answer_mass": not low}
            if SA[arm]["mode"] == "chat" and x2_root is not None:
                rec["reproduction_x2"] = reproduction(
                    rows, Path(x2_root) / env / "runs" / "chat" / SA[arm]["model"] / "scores.jsonl", 3 * len(items))
                checks["reproduction"] = rec["reproduction_x2"]["pass"]
            rec.update({"checks": checks, "n_records": len(rows), "answer_mass_median": mass})
            bad += [f"{env}: {k}" for k, ok in checks.items() if not ok]
            tim = read_rows(d / "timing.jsonl")
            n = sum(t["n_scored"] for t in tim)
            if not n:
                bad.append(f"{env}: no timing")
                continue
            rec["s_per_unit"] = sum(t["score_s"] for t in tim) / n
            proj += rec["s_per_unit"] * full_units[env] + sum(t["load_s"] + t["checks_s"] for t in tim)
        per[f"{arm}|projected_min"] = proj / 60
        if proj / 60 > WALL_FRACTION * wall_min:
            bad.append(f"cost: projected {proj / 60:.1f} min over {WALL_FRACTION:.0%} of the {wall_min:g} min limit")
    ok = [a for a in arms if not problems[a]]
    return {"pass": bool(ok), "arms": ok, "problems": {a: p for a, p in problems.items() if p}, "per": per,
            "commit": commit, "probes_sha256": probes_sha, "limit": limit, "wall_min": wall_min}


def main(argv=None) -> int:
    from wf.research.f3.score import load_set

    ap = argparse.ArgumentParser(prog="wf.research.f3.gate")
    for k in ("smoke-root", "tw-items", "tw-sha", "alf-items", "alf-sha", "arms", "commit", "probes-sha", "x2-root", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--wall-min", type=float, required=True)
    ap.add_argument("--limit", type=int, default=8)
    a = ap.parse_args(argv)
    sets = {"textworld": load_set(a.tw_items, a.tw_sha), "alfworld": load_set(a.alf_items, a.alf_sha)}
    full = {e: sum(len(P.units(t)) for t in v) for e, v in sets.items()}
    g = evaluate(Path(a.smoke_root), sets, a.arms.split(","), a.commit, a.probes_sha, full, Path(a.x2_root),
                 a.wall_min, a.limit)
    g.update({"items_sha256": {"textworld": a.tw_sha, "alfworld": a.alf_sha}, "full_units": full,
              "gate_provenance": x1.provenance()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1) + "\n")
    print(json.dumps({k: g[k] for k in ("pass", "arms", "problems")}, indent=1))
    return 0  # the gate job itself succeeds; downstream jobs read the file


if __name__ == "__main__":
    import sys

    sys.exit(main())
