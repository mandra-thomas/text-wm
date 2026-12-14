"""X34 v2 readout (CPU): every scored run through its own frozen analysis, gates first; metrics JSON, a short report and
SHA256SUMS into OUT (`${R2}/analysis/`). Runs whatever exists: a model whose scores are missing or incomplete is read
by the analyses' own completeness gates (G-complete; v1's completeness rule), never dropped by hand.

  v2           `wf.research.x34v2.analysis.analyse_model` per model (gates first: G-complete, G-valid, G-gap, G-unc,
               G-balance), with the cue AUCs fixed by the build gate, T1's label from v1's reading on the designed
               construction (a second account reading with the crossed construction's label is reported beside it),
               the R1 descriptive, the cross-model summary, and the §2.2 predictions' logarithmic scores.
  v1x4         v1's frozen readout for BabyAI (`wf.research.x34.analysis`: X1's analyse through the stand-in adapter,
               v1's gates via `competence_by` and `passes`, the per-model matrix column).
  v1x4crossed  the same on the crossed construction's X items (C1's population, constructions proposal §4).
  v1x3         the same for τ with v1's two-family competence gate, plus the decoy-twin flag (descriptive).
  partial cross-environment outcome: `outcome_k` over the BabyAI-designed and τ-designed entries only, labelled PARTIAL:
               the ALFWorld and TextWorld rules-arm entries are not scored by this pipeline.

    python -m wf.research.x34v2.readout --root R2 --out R2/analysis --models M ... [--b 2000] [--commit C]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wf.research.x34v2.score import atomic_write_json, keys_unique, read_jsonl, sha256_file

PRED_SECTION_SHA = "544bedf276cb6b8263f1f98fcc68b022a54f3282303c67de9fb7206cf422ea4a"  # X34v2_HANDOFF.md
# X34v2_design.md §2.2 (labels P, Z, N, U, G)
PRED = {
    ("T2", "qwen3-8b"): (0.40, 0.05, 0.04, 0.11, 0.40), ("T2", "llama3.1-8b"): (0.25, 0.06, 0.04, 0.10, 0.55),
    ("T2", "mistral-7b-v0.3"): (0.20, 0.05, 0.03, 0.07, 0.65), ("T2", "olmo2-7b-instruct"): (0.15, 0.07, 0.06, 0.07, 0.65),
    ("T3", "qwen3-8b"): (0.15, 0.02, 0.05, 0.18, 0.60), ("T3", "llama3.1-8b"): (0.10, 0.02, 0.05, 0.13, 0.70),
    ("T3", "mistral-7b-v0.3"): (0.08, 0.01, 0.04, 0.07, 0.80), ("T3", "olmo2-7b-instruct"): (0.06, 0.02, 0.05, 0.07, 0.80),
}
PRED_A, PRED_B = 0.75, 0.84
LABEL_CODE = {"positive": "P", "about zero": "Z", "negative": "N", "not determined": "U"}
ROOT = Path(__file__).resolve().parents[3]


def pred_section_sha(design: Path = ROOT / "notes/research/X34v2_design.md") -> str:
    L = design.read_text().split("\n")
    i = next(k for k, ln in enumerate(L) if ln.startswith("### 2.2"))
    e = next(k for k, ln in enumerate(L) if ln.startswith("**Scoring rule.**"))
    while e + 1 < len(L) and L[e + 1].strip():
        e += 1
    return hashlib.sha256("\n".join(L[i:e + 1]).encode()).hexdigest()


def code(label: str) -> str:
    return LABEL_CODE.get(label, "G")  # "gate failed: descriptive only" and anything not read count as outside the gate


def score_predictions(per_model: dict[str, dict]) -> dict:
    """A model with no scores is outside every gate: its cells score as G (review P17)."""
    cells, total = {}, 0.0
    for (t, m), probs in PRED.items():
        lab = code(per_model[m]["tests"][t]["label"]) if m in per_model else "G"
        p = dict(zip("PZNUG", probs))[lab]
        s = math.log(p) - math.log(0.2)
        cells[f"{t}/{m}"] = {"label": lab, "p": p, "log_score_minus_uniform": s}
        total += s
    a = {}
    for m, r in per_model.items():
        if r["eligible"].get("T3"):
            pos = r["tests"]["T3"]["estimate"] > 0
            a[m] = {"t3_point_positive": bool(pos), "log_score_minus_half": math.log(PRED_A if pos else 1 - PRED_A) - math.log(0.5)}
    elig = [m for m, r in per_model.items() if r["eligible"].get("T2")]
    no_neg = all(per_model[m]["tests"]["T2"]["label"] != "negative" for m in elig)
    b = {"eligible": elig, "no_negative": no_neg,
         "log_score_minus_half": math.log(PRED_B if no_neg else 1 - PRED_B) - math.log(0.5)}
    return {"cells": cells, "sum_cells": total, "a": a, "b": b, "section_sha256": pred_section_sha(),
            "section_sha_matches_handoff": pred_section_sha() == PRED_SECTION_SHA}


# ---------------- inputs ----------------

def load_scores(root: Path, run: str, model: str, items_sha: str, hashes: dict, variant: str = "primary") -> tuple[list, dict]:
    d = root / "scores" / run / variant / model
    status = {"dir": str(d), "done": (d / "done.json").exists(), "partial": (d / "partial.json").exists()}
    p = d / "scores.jsonl"
    if not p.exists():
        status["missing"] = True
        return [], status
    meta = json.loads((d / "run_meta.json").read_text())
    if meta.get("items_sha256") != items_sha:
        raise SystemExit(f"{d}: scored against {meta.get('items_sha256')}, not {items_sha}")
    rows = read_jsonl(p)  # read only: the readout never rewrites a score file (review P1)
    if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
        raise SystemExit(f"{p}: a stored item_hash does not match the items file")
    keys_unique(rows, p)  # duplicate keys refused (review P1)
    for f in ("done.json", "partial.json"):
        if (d / f).exists():
            j = json.loads((d / f).read_text())
            status["skipped_by_set_and_reason"] = j.get("skipped_by_set_and_reason")  # review P16
            status["n_expected"] = j.get("n_expected")
    status.update({"n_rows": len(rows), "scores_sha256": sha256_file(p), "gpus": meta.get("gpus"),
                   "commit": meta.get("commit")})
    return rows, status


def runs_from_gates(root: Path) -> tuple[dict, dict]:
    g = json.loads((root / "gates" / "build_gate.json").read_text())
    runs = {k: v for k, v in g.get("files", {}).items()}
    for p in sorted((root / "gates").glob("extra_*.json")):
        e = json.loads(p.read_text())
        if e["run"] in runs:  # a registration never shadows a built run (review P14)
            raise SystemExit(f"{p}: registration named like a built run")
        runs[e["run"]] = {k: e[k] for k in ("path", "sha256", "plan", "analysis")}
    return g, runs


# ---------------- v1 readouts ----------------

def v1_env(items: list[dict], chat: dict[str, list], env: str, b: int) -> dict:
    from wf.research import x1
    from wf.research.x34 import analysis as A

    out = {"models": {}}
    gate = {}
    for m, rows in chat.items():
        key = (lambda t: t["family"]) if env == "tau" else None
        comp = A.competence_by(items, rows, key=key)
        its, rws = A.with_standin_failures(items, {m: rows})
        compl = x1.completeness(rws[m], its, "chat")
        try:
            gate[m] = A.passes(env, comp, complete=compl["complete"])
        except ValueError as e:  # e.g. a τ family without scored pairs
            gate[m], comp = False, {"error": str(e), **comp}
        out["models"][m] = {"competence": comp, "completeness": compl, "passes_v1_gates": gate[m]}
    passing = [m for m, ok in gate.items() if ok]
    out["passing"] = passing
    out["analyse_env"] = A.analyse_env(items, chat, b=b) if chat else None
    out["matrix_column"] = A.matrix_cells(items, chat, passing, b=b) if chat else {}
    if env == "tau":
        out["decoy_flag"] = decoy_flag(items, chat)
    return out


def decoy_flag(items: list[dict], chat: dict[str, list]) -> dict:
    """v1 rules §5 X3 flag (descriptive): neutral-line R2 AUC of the decoy-write twin against the mention-matched failure."""
    from wf.research import x1

    dec = {t["pair_id"]: t["id"] for t in items if t["item_set"] == "decoy_twin"}
    mf = {t["pair_id"]: t["id"] for t in items if t["item_set"] == "mfail"}
    out = {}
    for m, rows in chat.items():
        v = {r["transition_id"]: r["L"] for r in rows if r["condition"] == "yn_absent"}
        prs = [(v[mf[p]], v[d]) for p, d in dec.items() if p in mf and mf[p] in v and d in v]
        if len(prs) < 10:
            out[m] = {"n": len(prs), "auc": None}
            continue
        f, s = np.array([x for x, _ in prs]), np.array([y for _, y in prs])
        a = x1._wauc(s, np.ones(len(s)), f, np.ones(len(f)))
        out[m] = {"n": len(prs), "auc": a, "flag_below_0.70": a < 0.70}
    return out


def t1_labels(v1x4: dict | None) -> dict[str, str]:
    """Per model: v1's C1 reading on BabyAI (matrix column, R2, against the mention-matched failure) where the model
    passes v1's gates; otherwise why it has none."""
    if not v1x4:
        return {}
    out = {}
    for m, info in v1x4["models"].items():
        cell = v1x4["matrix_column"].get(m, {})
        out[m] = cell.get("c1") or "not read by v1" if info["passes_v1_gates"] else "gate failed (v1)"
    return out


def partial_outcome(runs_out: dict, items_by_run: dict, chat_by_run: dict, b: int) -> dict:
    from wf.research.x34 import analysis as A

    envs = {"babyai": "x4_designed", "tau": "x3_designed"}
    have = {e: r for e, r in envs.items() if r in runs_out and runs_out[r].get("models")}
    gates = {e: {m: v["passes_v1_gates"] for m, v in runs_out[r]["models"].items()} for e, r in have.items()}
    readable = [e for e in have if any(gates[e].values())]
    claim = A.claim_set(gates, readable)
    entries = {}
    for e, r in have.items():
        res = A.analyse_env(items_by_run[r], chat_by_run[r], claim={"full": claim, "yn": claim}, b=b)
        s = res["summary_across_models"][A.CMP][A.CLAIM_READOUT]
        cells = A.matrix_cells(items_by_run[r], chat_by_run[r], claim, b=b)
        entries[e] = {"readable": e in readable, "c1": s["readings"]["c1"], "c2": s["readings"]["c2"],
                      "model_c1": {m: c["c1"] for m, c in cells.items() if c["gate"]}}
    res = A.outcome_k(entries, claim)
    res["PARTIAL"] = ("ALFWorld and TextWorld rules-arm entries are not scored by this pipeline; x34_crossenv_rules.md §5 "
                      "reads four entries. This is not v1's cross-environment outcome.")
    return res


# ---------------- report ----------------

def _md(results: dict) -> str:
    L = ["# X34 v2 readout", "", f"Commit {results.get('commit')}. Generated by `wf.research.x34v2.readout`.", ""]
    for run, r in results["runs"].items():
        L += [f"## {run} ({r.get('analysis')})", ""]
        for m, s in r.get("score_status", {}).items():
            L.append(f"- {m}: done={s.get('done')} partial={s.get('partial')} rows={s.get('n_rows', 0)}")
        if r.get("analysis") == "v2":
            for m, pm in r.get("per_model", {}).items():
                labs = {t: pm["tests"][t]["label"] for t in ("T1", "T2", "T3", "DN0", "T3a")}
                L.append(f"- {m}: read on {pm.get('primary_item_set')}; gates {pm['gates']}; labels {labs}; "
                         f"reading: {pm['account_reading']}")
            for k, rr in (r.get("robustness_secondary") or {}).items():
                L.append(f"- robustness (secondary) {k}: {rr.get('reading')}")
            L.append(f"- summary: {r.get('summary')}")
        elif r.get("models"):
            for m, v in r["models"].items():
                c = r.get("matrix_column", {}).get(m, {})
                L.append(f"- {m}: passes v1 gates {v['passes_v1_gates']}; C1 {c.get('c1')}; C2 {c.get('c2')}")
        L.append("")
    if "partial_cross_environment" in results:
        L += ["## Partial cross-environment outcome (NOT v1's outcome)", "", json.dumps(results["partial_cross_environment"],
                                                                                     default=str)[:2000], ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34v2.readout")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--runs", nargs="*", default=None, help="the runs the scoring stage planned (default: every run)")
    ap.add_argument("--final", action="store_true",
                    help="read effects even if some planned scoring is incomplete (after the last resubmission)")
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty: each readout writes its own folder (review P10)")
    gate, runs = runs_from_gates(root)
    # review P6: effects are read only when every planned (run, model) is complete, or with --final; otherwise the
    # readout reports completion status only, so no resubmission decision can depend on an estimate
    from wf.research.x34v2.score import DERIVED, base_run

    default = [r for r in runs if r != "v2"] + (["v2core", "v2ext"] if "v2" in runs else [])
    planned = [r for r in (a.runs or default) if base_run(r) in runs and runs[base_run(r)].get("pass") is not False]
    complete = {(f"{r}/{v}" if v != "primary" else r, m): (root / "scores" / r / v / m / "done.json").exists()
                for r in planned for v in (DERIVED[r]["variants"] if r in DERIVED else ("primary",))
                for m in a.models if not (runs[base_run(r)]["analysis"] == "v1x3" and m == "olmo2-7b-instruct")}
    if not all(complete.values()) and not a.final:
        status = {"mode": "status only (scoring incomplete; rerun with --final after the last resubmission)",
                  "commit": a.commit, "complete": {f"{r}/{m}": v for (r, m), v in complete.items()}, "runs": {}}
        for run in complete_runs(complete):
            st = {}
            r_, _, v_ = run.partition("/")
            for m in a.models:
                d = root / "scores" / r_ / (v_ or "primary") / m
                for f in ("done.json", "partial.json"):
                    if (d / f).exists():
                        j = json.loads((d / f).read_text())
                        st[m] = {"marker": f, **{k: j.get(k) for k in ("n_expected", "n_scored", "n_skipped",
                                                                         "skipped_by_set_and_reason", "stopped")}}
                        break
                else:
                    st[m] = {"marker": None}
            status["runs"][run] = st
        atomic_write_json(out / "status.json", status)
        (out / "SHA256SUMS").write_text(f"{sha256_file(out / 'status.json')}  status.json\n")
        print(json.dumps(status["complete"]))
        return 0
    results = {"commit": a.commit, "build_gate_pass": gate.get("pass"), "final_flag": a.final, "planned": planned,
               "complete": {f"{r}/{m}": v for (r, m), v in complete.items()}, "runs": {}}
    items_by_run, chat_by_run = {}, {}
    order = sorted(runs, key=lambda r: (runs[r]["analysis"] == "v2", r))  # v1 readings first: T1 labels feed v2
    for run in order:
        spec = runs[run]
        if spec.get("pass") is False:
            results["runs"][run] = {"analysis": spec["analysis"], "note": "build gate failed for this run: not read"}
            continue
        try:
            r = read_run(run, spec, a, root, gate, results, items_by_run, chat_by_run)
        except (SystemExit, Exception) as e:  # one run's problem does not stop the others (review P10)
            r = {"analysis": spec["analysis"], "error": f"{type(e).__name__}: {e}"}
        results["runs"][run] = r
        atomic_write_json(out / run / "metrics.json", r)
        print(run, "read", flush=True)
    if "x4_designed" in results["runs"] and "x3_designed" in results["runs"]:
        try:
            results["partial_cross_environment"] = partial_outcome(results["runs"], items_by_run, chat_by_run, a.b)
        except Exception as e:  # reported, not fatal: the per-run readings stand on their own
            results["partial_cross_environment"] = {"error": f"{type(e).__name__}: {e}"}
    atomic_write_json(out / "metrics.json", {k: v for k, v in results.items() if k != "runs"} |
                      {"runs": sorted(results["runs"])})
    (out / "report.md").write_text(_md(results))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.relative_to(out)}\n" for p in files))
    return 0


def complete_runs(complete: dict) -> list[str]:
    return sorted({r for r, _ in complete})


def read_run(run, spec, a, root, gate, results, items_by_run, chat_by_run) -> dict:
    from wf.research.x34v2 import analysis as AV
    from wf.research.x34v2.score import load_items

    items = load_items(spec["path"], spec["sha256"])
    hashes = {t["id"]: t["item_hash"] for t in items}
    chat, status = {}, {}
    for m in a.models:
        if run == "v2":  # the both-readouts core and the R2-only extension (power study §4.1), two folders, one file
            rows = []
            for part in ("v2core", "v2ext"):
                rw, st = load_scores(root, part, m, spec["sha256"], hashes)
                rows += rw
                status[f"{m}/{part}"] = st
            keys_unique(rows, f"v2 core and extension of {m}")
        else:
            rows, st = load_scores(root, run, m, spec["sha256"], hashes)
            status[m] = st
        if rows:
            chat[m] = rows
    items_by_run[run], chat_by_run[run] = items, chat
    r = {"analysis": spec["analysis"], "items_sha256": spec["sha256"], "score_status": status}
    kind = spec["analysis"]
    if kind == "v1x4":
        r.update(v1_env(items, chat, "babyai", a.b))
    elif kind == "v1x4crossed":
        xs = [t for t in items if t["pair_id"].endswith("_X")]
        r.update(v1_env(xs, chat, "babyai", a.b))
        r["population"] = "X items only (constructions proposal §4; not frozen)"
    elif kind == "v1x3":
        r.update(v1_env(items, chat, "tau", a.b))
    elif kind == "v2":
        t1d = t1_labels(results["runs"].get("x4_designed"))
        t1c = t1_labels(results["runs"].get("x4_crossed"))
        mf = [t for t in items_by_run.get("x4_designed", []) if t["item_set"] == "mfail"]
        per = {}
        for m in a.models:
            if m not in chat:
                continue
            rows = chat[m] + [x for x in chat_by_run.get("x4_designed", {}).get(m, [])
                              if x["transition_id"] in {t["id"] for t in mf}]
            sel, mode = (AV.primary_item_set(items, chat[m]) if run == "v2"  # full if R2-complete, else core (§4.1)
                         else (items, "full"))  # an extra file of kind v2 is read whole (wiring review W7)
            res = AV.analyse_model(sel + mf, rows, b=a.b, t1_reading=t1d.get(m),
                                   cue_auc_i1_i0=gate.get("cue_auc_i1_i0"), cue_auc_u_n0=gate.get("cue_auc_u_n0"))
            res["primary_item_set"] = {"mode": mode, "n_items": len(sel)}
            lab = {t: res["tests"][t]["label"] for t in ("T2", "T3", "DN0", "T3a")}
            res["account_reading_t1_crossed"] = AV.account_reading(t1c.get(m, "not read by v1"), lab["T2"], lab["T3"],
                                                                   lab["DN0"], lab["T3a"])
            res["t1_labels"] = {"designed": t1d.get(m), "crossed": t1c.get(m)}
            per[m] = res
        r["per_model"] = per
        # secondary, descriptive, never replaces the primary reading; read whenever robustness scores exist, whatever
        # --runs names (wiring review W3); completeness is checked only for runs that --runs names
        if run == "v2" and (root / "scores" / "v2rob").exists():
            from wf.research.x34v2 import prompt_variants as V
            from wf.research.x34v2.score import DERIVED

            sub = V.robustness_subset(items)
            rob = {}
            for m in a.models:
                for var in DERIVED["v2rob"]["variants"]:
                    rv, st = load_scores(root, "v2rob", m, spec["sha256"], hashes, variant=var)
                    if m in chat and rv:
                        rob[f"{m}/{var}"] = {**AV.robustness_reading(sub, chat[m], rv, b=a.b), "score_status": st}
                    else:
                        rob[f"{m}/{var}"] = {"reading": "not scored", "score_status": st}
            r["robustness_secondary"] = rob
        r["summary"] = AV.summary(per) if per else "no model scored"
        r["predictions"] = score_predictions(per) if per else None
    else:
        r["note"] = f"analysis kind {kind!r}: scores collected, no readout defined here"
    return r


if __name__ == "__main__":
    raise SystemExit(main())
