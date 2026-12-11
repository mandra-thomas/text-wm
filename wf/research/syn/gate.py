"""The machine-checked gate after the competence pilot (notes/research/synthetic_tsys_design.md, section 8).

    python -m wf.research.syn.gate --root R --items F --items-sha S --main-items F2 --models a:b:c:d
        --tag-commit C --out R/gates/gate.json

Writes gate.json with "pass": true only if every check holds:
  infrastructure: every model's pilot run is complete (every planned score present and finite), its tokenization
      checks passed, its recorded commit equals the freeze tag's commit, and its items SHA-256 equals frozen.json's;
  science (the viability rule, fixed before any score): at least two core models pass the per-cell competence gate in
      all four familiar and arbitrary cells at D0 and D2 (neutral line, yes/no readout);
The gate also records the release cost of the main run at both sizes (main, minimal) from the pilot's measured
rate. The main run is not chained: the coordinator releases it from the unallocated pool if the gate passes and compute
remains (design section 8). A failed scientific gate is final for this pipeline: no automatic retry or bypass. The gate also writes a readable
pilot report (pilot_report.md) beside gate.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from wf.research.syn import analysis as A
from wf.research.syn import prompts as P
from wf.research.syn import score as S

SAFETY = 1.25           # a main job's -t = SAFETY x the projected hours, rounded up to 5 minutes, plus 10 minutes
STARTUP_MIN = 10


def projection(root: Path, models: list[str], pilot_items: list[dict], versions: dict[str, list[dict]]) -> dict:
    """The release cost of each main-run size (design section 8): per model, the pilot's measured seconds per forward
    pass times the size's passes, plus the pilot's model-load time, plus its tokenization-check time scaled by the
    number of prompts; each job's time limit is 1.25 times that, rounded up to 5 minutes, plus 10 minutes; the reservation is the sum of the limits."""
    import math

    rate = {}
    for k in models:
        tl = A.S_read(root / "competence" / k / "timing.jsonl")
        passes = sum(r["n_passes"] for r in tl)
        if not tl or not passes:
            rate[k] = None
            continue
        rate[k] = (sum(r["score_s"] for r in tl) / passes, max(r["load_s"] for r in tl),
                   sum(r["checks_s"] for r in tl) / max(1, sum(r["n_scored"] for r in tl)))   # seconds per prompt
    out = {}
    for v, its in versions.items():
        n_main = sum(P.passes(t, v) for t in its)
        n_prompts = len(S.plan(its, v))
        per = {}
        for k in models:
            if rate[k] is None:
                per[k] = {"ok": False, "reason": "no timing record"}
                continue
            sec, load, checks = rate[k]
            hours = (n_main * sec + load + checks * n_prompts) / 3600
            minutes = 5 * math.ceil(SAFETY * hours * 60 / 5) + STARTUP_MIN
            per[k] = {"seconds_per_pass": sec, "pilot_load_s": load, "checks_s_per_prompt": checks, "passes": n_main,
                      "projected_hours": hours, "time_limit_minutes": minutes, "ok": True}
        ok = all(x["ok"] for x in per.values())
        out[v] = {"per_model": per, "passes_per_model": n_main, "ok": ok,
                  "projected_gpu_hours": sum(x.get("projected_hours", 0) for x in per.values()) if ok else None,
                  "reservation_gpu_hours": sum(x["time_limit_minutes"] for x in per.values()) / 60 if ok else None}
    return out


def pilot_md(g: dict) -> str:
    L = ["# Synthetic study: competence pilot readout (automatically generated, exploratory)", ""]
    w = L.append
    w(f"Gate pass: **{g['pass']}**. Infrastructure checks: {g['infrastructure_ok']}. Viability rule ({g['competence']['rule']}): "
      f"{g['competence']['viable']}.")
    w("")
    for v, c in g["release_cost"].items():
        w(f"Release cost of the {v} run (four models): reservation {A._f(c.get('reservation_gpu_hours'))} GPU-h, "
          f"projected use {A._f(c.get('projected_gpu_hours'))} GPU-h.")
    w("")
    w("The pilot scores only the neutral task line, so it is blind to the goal effect by construction. A cell passes "
      "when the yes/no AUC of success twins against matched failures is at least 0.80, at least 0.70 on the "
      "adversarial pairs, the median yes-plus-no mass is at least 0.5, and the model is not degenerate. Passing D2 "
      "certifies that the model reverses the shown state when told that boxes switch, not that it tracks which box "
      "changed.")
    w("")
    w("| Model | Cell | Pairs | Yes/no AUC | Adversarial AUC | Two-candidate AUC | Result |")
    w("|---|---|---|---|---|---|---|")
    for k, v in g["competence"]["per_model"].items():
        for c, x in v["cells"].items():
            if c.count("|") == 1:
                w(f"| {A.MODEL_NAMES.get(k, k)} | {c} | {x.get('n_pairs')} | {A._f(x.get('auc_r2'))} | "
                  f"{A._f(x.get('auc_r2_adversarial'))} | {A._f(x.get('auc_r1'))} | {x.get('reason')} |")
    w("")
    w("Cross-family correlation of the neutral log-odds of the same abstract item (familiar against counter, familiar "
      "against arbitrary; positive for a model that follows the printed rules):")
    w("")
    for k, v in g["competence"]["per_model"].items():
        cf = v["cross_family"]
        w(f"- {A.MODEL_NAMES.get(k, k)}: counter {A._ci(cf.get('counter'))}, arbitrary {A._ci(cf.get('arbitrary'))}.")
    w("")
    if g.get("problems"):
        w("Problems: " + "; ".join(g["problems"]))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.syn.gate")
    ap.add_argument("--root", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--main-items", required=True)
    ap.add_argument("--main-items-sha", required=True)
    ap.add_argument("--minimal-items", default="")
    ap.add_argument("--minimal-items-sha", default="")
    ap.add_argument("--models", required=True)
    ap.add_argument("--tag-commit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from wf.util import is_mock

    root, out = Path(a.root), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    models = [m for m in a.models.split(":") if m]
    problems = []
    if not is_mock():
        for v, sha in (("competence", a.items_sha), ("main", a.main_items_sha)):
            if S.frozen_sha(v) != sha:
                problems.append(f"{v} items SHA-256 differs from frozen.json")
    items = S.load_items(a.items, a.items_sha)
    main_items = S.load_items(a.main_items, a.main_items_sha)
    data, comp = {}, {}
    for k in models:
        val, mass, meta = A.load_scores(root, "competence", k)
        comp[k] = A.completeness(items, "competence", val)
        if not comp[k]["complete"]:
            problems.append(f"{k}: pilot incomplete {comp[k]}")
        if meta.get("commit") != a.tag_commit:
            problems.append(f"{k}: recorded commit {meta.get('commit')} is not the tag's {a.tag_commit}")
        if meta.get("items_sha256") != a.items_sha:
            problems.append(f"{k}: items SHA-256 differs")
        tc = root / "competence" / k / "tokenization_checks.json"
        if not is_mock() and not (tc.exists() and json.loads(tc.read_text()).get("ok")):
            problems.append(f"{k}: tokenization checks missing or failed")
        data[k] = (val, mass)
    infra_ok = not problems
    comp_res = A.pilot_gate(items, data)
    versions = {"main": main_items}
    if a.minimal_items:
        versions["minimal"] = S.load_items(a.minimal_items, a.minimal_items_sha)
        if not is_mock() and S.frozen_sha("minimal") != a.minimal_items_sha:
            problems.append("minimal items SHA-256 differs from frozen.json")
            infra_ok = False
    cost = projection(root, models, items, versions)
    g = {"pass": bool(infra_ok and comp_res["viable"]), "infrastructure_ok": infra_ok,
         "scientific_gate_pass": comp_res["viable"], "release_cost": cost, "problems": problems, "completeness": comp,
         "competence": comp_res, "models": models, "tag_commit": a.tag_commit,
         "sha256": {"competence": a.items_sha, "main": a.main_items_sha, "minimal": a.minimal_items_sha or None}}
    if not infra_ok:
        g["reason"] = "infrastructure checks failed"
    elif not comp_res["viable"]:
        g["reason"] = "competence gate failed (scientific; final, no bypass)"
    else:
        g["reason"] = "pass"
    out.write_text(json.dumps(A._jsonable(g), indent=1) + "\n")
    (out.parent / "pilot_report.md").write_text(pilot_md(A._jsonable(g)))
    sums = [f"{hashlib.sha256(q.read_bytes()).hexdigest()}  {q.name}" for q in (out, out.parent / "pilot_report.md")]
    (out.parent / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"gate: pass={g['pass']} ({g['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
