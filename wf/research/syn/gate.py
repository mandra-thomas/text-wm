"""The machine-checked gate after the competence pilot (notes/research/synthetic_tsys_design.md, section 8).

    python -m wf.research.syn.gate --root R --items F --items-sha S --main-items F2 --models a:b:c:d
        --tag-commit C --out R/gates/gate.json

Writes gate.json with "pass": true only if every check holds:
  infrastructure: every model's pilot run is complete (every planned score present and finite), its tokenization
      checks passed, its recorded commit equals the freeze tag's commit, and its items SHA-256 equals frozen.json's;
  science (the viability rule, fixed before any score): at least two core models pass the per-cell competence gate in
      all four familiar and arbitrary cells at D0 and D2 (neutral line, yes/no readout);
  cost: the main run's projected time per model, from the pilot's measured seconds per forward pass, fits in 90% of
      the main job's time limit.
A failed scientific gate is final for this pipeline: no automatic retry or bypass. The gate also writes a readable
pilot report (pilot_report.md) beside gate.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research.syn import analysis as A
from wf.research.syn import prompts as P
from wf.research.syn import score as S

MAIN_LIMIT_H = 2.5      # the main job's -t per model (pace/syn_gpu.sbatch)
LIMIT_SHARE = 0.9


def projection(root: Path, models: list[str], pilot_items: list[dict], main_items: list[dict]) -> dict:
    n_pilot = sum(P.passes(t, "competence") for t in pilot_items)
    n_main = sum(P.passes(t, "main") for t in main_items)
    n_prompts_pilot = len(S.plan(pilot_items, "competence"))
    n_prompts_main = len(S.plan(main_items, "main"))
    out = {}
    for k in models:
        tl = A.S_read(root / "competence" / k / "timing.jsonl")
        if not tl:
            out[k] = {"ok": False, "reason": "no timing record"}
            continue
        passes = sum(r["n_passes"] for r in tl)
        sec = sum(r["score_s"] for r in tl) / passes if passes else float("inf")
        load = max(r["load_and_checks_s"] for r in tl)
        hours = (n_main * sec + load * n_prompts_main / max(1, n_prompts_pilot)) / 3600
        out[k] = {"seconds_per_pass": sec, "pilot_load_and_checks_s": load, "main_passes": n_main,
                  "projected_main_hours": hours, "limit_hours": MAIN_LIMIT_H,
                  "ok": hours <= LIMIT_SHARE * MAIN_LIMIT_H}
    return {"per_model": out, "pilot_passes_per_model": n_pilot, "main_passes_per_model": n_main,
            "ok": bool(out) and all(v["ok"] for v in out.values())}


def pilot_md(g: dict) -> str:
    L = ["# Synthetic study: competence pilot readout (automatically generated, exploratory)", ""]
    w = L.append
    w(f"Gate pass: **{g['pass']}**. Infrastructure checks: {g['infrastructure_ok']}. Viability rule ({g['competence']['rule']}): "
      f"{g['competence']['viable']}. Cost projection within limits: {g['cost']['ok']}.")
    w("")
    w("The pilot scores only the neutral task line, so it is blind to the goal effect by construction. A cell passes "
      "when the yes/no AUC of success twins against matched failures is at least 0.80, at least 0.70 on the "
      "adversarial pairs, the median yes-plus-no mass is at least 0.5, and the model is not degenerate.")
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
    cost = projection(root, models, items, main_items)
    g = {"pass": bool(infra_ok and comp_res["viable"] and cost["ok"]), "infrastructure_ok": infra_ok,
         "scientific_gate_pass": comp_res["viable"], "cost": cost, "problems": problems, "completeness": comp,
         "competence": comp_res, "models": models, "tag_commit": a.tag_commit,
         "sha256": {"competence": a.items_sha, "main": a.main_items_sha}}
    if not infra_ok:
        g["reason"] = "infrastructure checks failed"
    elif not comp_res["viable"]:
        g["reason"] = "competence gate failed (scientific; final, no bypass)"
    elif not cost["ok"]:
        g["reason"] = "projected main-run time exceeds the job limit (cost stop; coordinator decides)"
    else:
        g["reason"] = "pass"
    out.write_text(json.dumps(A._jsonable(g), indent=1) + "\n")
    (out.parent / "pilot_report.md").write_text(pilot_md(A._jsonable(g)))
    print(f"gate: pass={g['pass']} ({g['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
