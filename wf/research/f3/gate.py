"""F3 smoke gate (notes/research/F3_belief_design.md, section 8). Single writer of gates/gate.json.

    python -m wf.research.f3.gate --smoke-root ROOT/smoke --tw-items F --tw-sha S --alf-items F --alf-sha S \
        --arms qwen_block,qwen_plain,olmo --commit TAGCOMMIT --probes-sha SHA --x2-root X2DIR --limit 8 --out G

Reads only completeness, finiteness, answer-token mass, tokenization checks, the reproduction of X2's stored yes/no
scores (chat arms) and timing. No aligned-minus-swapped difference and no competence statistic is computed here.
Pass requires every check for every arm and item set; the cost projection must fit each main job's wall time.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

from wf.research import x1
from wf.research.f3 import probes as P

MAIN_WALL_H = 85 / 60  # F3_gpu.sbatch main jobs, -t 1:25:00
WALL_FRACTION = 0.90  # projected arm time must stay under 90% of the wall time
MASS_MIN = 0.50  # median next-token mass on the two answer tokens


def evaluate(smoke_root: Path, sets: dict, arms: list[str], commit: str, probes_sha: str, full_units: dict,
             x2_root: Path | None, limit: int = 8) -> dict:
    from wf.research.f3.analysis import reproduction
    from wf.research.f3.score import ARMS as SA

    problems, per = [], {}
    for arm in arms:
        proj_h = 0.0
        load = 0.0
        for env, items_full in sets.items():
            items = P.limit_pairs(items_full, limit)
            d = Path(smoke_root) / env / arm
            key = f"{arm}|{env}"
            rec: dict = {}
            per[key] = rec
            sp = d / "scores.jsonl"
            if not sp.exists():
                problems.append(f"{key}: no scores")
                continue
            rows = x1._read_jsonl(sp)
            want = {(t["id"], P.condition(*u)) for t in items for u in P.units(t)}
            have = [(r["id"], r["condition"]) for r in rows]
            hashes = {t["id"]: t["item_hash"] for t in items}
            rec["n_expected"], rec["n_records"] = len(want), len(rows)
            rec["complete"] = set(have) == want and len(have) == len(want)
            rec["hashes_ok"] = all(hashes.get(r["id"]) == r["item_hash"] for r in rows)
            rec["all_finite"] = all(isinstance(r["L"], (int, float)) and math.isfinite(r["L"]) for r in rows)
            masses = [r["yn_mass"] for r in rows if "yn_mass" in r]
            rec["yn_mass_median"] = st.median(masses) if masses else None
            rec["yn_mass_min_by_probe"] = {}
            for probe in P.PROBES:
                mp = [r["yn_mass"] for r in rows if r.get("probe") == probe and "yn_mass" in r]
                if mp:
                    rec["yn_mass_min_by_probe"][probe] = st.median(mp)
            meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
            rec["commit"], rec["gpu"] = meta.get("commit"), meta.get("gpu")
            rec["probes_sha_ok"] = meta.get("probes_sha256") == probes_sha
            tc = json.loads((d / "tokenization_checks.json").read_text()) if (d / "tokenization_checks.json").exists() else {}
            rec["tokenization_ok"] = tc.get("ok") is True
            if SA[arm]["mode"] == "chat" and x2_root is not None:
                x2s = Path(x2_root) / env / "runs" / "chat" / SA[arm]["model"] / "scores.jsonl"
                rec["reproduction_x2"] = reproduction(rows, x2s)
                if not rec["reproduction_x2"].get("pass"):
                    problems.append(f"{key}: does not reproduce X2's stored yes/no scores {rec['reproduction_x2']}")
            for k in ("complete", "hashes_ok", "all_finite", "probes_sha_ok", "tokenization_ok"):
                if not rec[k]:
                    problems.append(f"{key}: {k} false")
            if rec["commit"] != commit:
                problems.append(f"{key}: commit {rec['commit']} is not the freeze commit {commit}")
            if not (rec["gpu"] or "").endswith("L40S"):
                problems.append(f"{key}: gpu {rec['gpu']}")
            if rec["yn_mass_median"] is None or rec["yn_mass_median"] < MASS_MIN:
                problems.append(f"{key}: median answer-token mass {rec['yn_mass_median']} below {MASS_MIN}")
            tim = x1._read_jsonl(d / "timing.jsonl") if (d / "timing.jsonl").exists() else []
            n_s = sum(t["n_scored"] for t in tim)
            if not n_s:
                problems.append(f"{key}: no timing")
                continue
            rate = sum(t["score_s"] for t in tim) / n_s
            load += sum(t.get("load_s", 0) + t.get("checks_s", 0) for t in tim)
            rec["s_per_unit"] = rate
            rec["projected_scoring_h"] = rate * full_units[env] / 3600
            proj_h += rec["projected_scoring_h"]
        proj_h += load / 3600
        per[f"{arm}|projected_h"] = proj_h
        if proj_h > WALL_FRACTION * MAIN_WALL_H:
            problems.append(f"{arm}: projected {proj_h:.2f} h exceeds {WALL_FRACTION:.0%} of the {MAIN_WALL_H:.2f} h wall")
    total = sum(v for k, v in per.items() if k.endswith("|projected_h"))
    return {"pass": not problems, "problems": problems, "per": per, "projected_main_gpu_h": total,
            "commit": commit, "arms": arms, "probes_sha256": probes_sha, "limit": limit,
            "main_wall_h": MAIN_WALL_H, "kind": "smoke gate: completeness, finiteness, mass, tokenization, "
                                                 "reproduction of X2, cost; no effect or competence statistic"}


def main(argv=None) -> int:
    from wf.research.f3.score import load_set

    ap = argparse.ArgumentParser(prog="wf.research.f3.gate")
    ap.add_argument("--smoke-root", required=True)
    ap.add_argument("--tw-items", required=True)
    ap.add_argument("--tw-sha", required=True)
    ap.add_argument("--alf-items", required=True)
    ap.add_argument("--alf-sha", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--probes-sha", required=True)
    ap.add_argument("--x2-root", default="")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sets = {"textworld": load_set(a.tw_items, a.tw_sha), "alfworld": load_set(a.alf_items, a.alf_sha)}
    full = {e: sum(len(P.units(t)) for t in v) for e, v in sets.items()}
    g = evaluate(Path(a.smoke_root), sets, [x for x in a.arms.split(",") if x], a.commit, a.probes_sha, full,
                 Path(a.x2_root) if a.x2_root else None, a.limit)
    g["items_sha256"] = {"textworld": a.tw_sha, "alfworld": a.alf_sha}
    g["full_units"] = full
    g["gate_provenance"] = x1.provenance()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1) + "\n")
    print(json.dumps({"pass": g["pass"], "problems": g["problems"][:10], "projected_main_gpu_h": g["projected_main_gpu_h"]},
                     indent=1))
    return 0  # the gate job itself succeeds; downstream jobs read "pass"


if __name__ == "__main__":
    import sys

    sys.exit(main())
