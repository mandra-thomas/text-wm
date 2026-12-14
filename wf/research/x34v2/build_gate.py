"""Gate B of X34v2_design.md §9 step 2, machine-readable, plus the pinned inputs every later job uses (CPU, no model).

Writes OUT/gates/build_gate.json once (a passing gate is never overwritten; a failed one may be retried): a shared
block (the v2 classes, the smoke's dry set and v1's practice file; top-level `pass` is the shared block's), and per run its items file, SHA-256, plan, readout kind and its own
`pass`, so a failure in one of v1's runs blocks only that run (review P2). An unreadable shared input writes no file
(exit 2) so the gate can be retried. Later jobs take every SHA from here and refuse any other file.

Checks:
  v2 (tail-gap classes)  U, I0 and I1 filled to the configured count; N0 short only by reported match keys; every kept
                         item's text-side class equals its class (no text-engine disagreement kept); no settled label
                         differing from its reference; U calibration |z| < 3; the three lines' prompts differ only in the
                         task line; the cue report written (its U-N0 and I1-I0 surface AUCs are fixed here as the G-balance
                         and G-gap inputs, before any score); seeds in the v2 evaluation span; pinned MiniGrid and
                         Gymnasium; v1's renderer.
  dry (smoke items)      the dry build exists, every record in the dry span, at least the smoke's count. Shared block.
  x4_designed (T1)       v1's builder: no band shortfall, no action kind above 1% engine-rule mismatches, at least 95% of
                         the planned pairs kept, the few-shot file identical to v1's committed one, v1's renderer.
  x4_crossed (T1)        the crossed build: no set shortfall, the same audit rule, at least 95% of the planned X pairs.
  x3_* and practice      v1's files, unchanged: SHA-256 equal to the values pinned in x34_runs.md.

    python -m wf.research.x34v2.build_gate --root R2 --v1-items DIR --per-class 600 --t1d-pairs-per-level 300 \
        --t1c-sets-per-level 300 --smoke-n 40 [--runs x4_designed,x4_crossed,x3_designed,x3_symmetric]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.x34v2.score import sha256_file, write_gate_once

V1_PINNED = {  # notes/research/x34_runs.md, "Item files"
    "x3_designed": ("items_x3_eval_v3.jsonl", "e3d6b5c2c5b845f72616adf59ec80da7ea2a70ff046a1938ba17e97918cd846b"),
    "x3_symmetric": ("items_x3_symmetric_eval_v3.jsonl", "30960d5ab0ced122060c27d222577d19d2ecb1b9dbf8e8f70ad9627b0352fad5"),
    "practice": ("practice_items.jsonl", "78974324a0077a1666953cc03e4d944430c91f420758f0482bfd47278ba143e3"),
    "x4_designed_v1_minimal": ("items_x4_test.jsonl", "202fd07f4dec9591d99f9ad584c85efdff9ac2664edf4327b8ff935635a1fe92"),
}
FEWSHOT_X4_SHA = "f30c3d815b81c2e5b0a23215430471fd8749e163be9787e7f15b27a1b53dee52"
VERSIONS = {"minigrid": "3.3.0", "gymnasium": "1.4.0"}
SHARED = ("v2", "dry", "practice")  # the primary study and the smoke's inputs: a failure here stops everything
RUN_KIND = {"v2": ("v2", "v2"), "x4_designed": ("v1", "v1x4"), "x4_crossed": ("v1", "v1x4crossed"),
            "x3_designed": ("v1", "v1x3"), "x3_symmetric": ("v1", "v1x3")}
ROOT = Path(__file__).resolve().parents[3]


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _v1_renderer_sha() -> str:
    return json.loads((ROOT / "notes/research/x34_x4_build_report_designed.json").read_text())["renderer_sha256"]


def check_v2(items_path: Path, report_path: Path, per_class: int, per_class_settled: int | None = None) -> dict:
    """`per_class_settled`: the I0 and I1 quota when it differs from U's (X34v2_T3_power.md §4.1); default per_class."""
    settled = per_class_settled or per_class
    from wf.research.x34 import prompts as P
    from wf.research.x34v2 import items as I
    from wf.research.x34v2.score import fewshots

    rep = json.loads(report_path.read_text())
    recs = _read(items_path)
    sha = sha256_file(items_path)
    fs = fewshots()
    n = {c: sum(r["item_set"] == c for r in recs) for c in I.CLASSES}
    n_u_matched = sum(1 for r in recs if r["item_set"] == "u" and r.get("n0_matched"))
    text_bad = [r["id"] for r in recs if I.text_class(r["history_text"], r["goal_object"]) != r["item_set"]]
    settled_bad = [r["id"] for r in recs if r["item_set"] != "u" and float(r["label_success"]) != r["reference_p"]]
    diff_bad = [r["id"] for r in recs if not P.only_task_line_differs(None, r, fs)]
    seeds_bad = [r["id"] for r in recs if not (I.V2_SEED_OFFSET <= r["world_seed"] < I.V2_SEED_OFFSET + I.V2_SEED_SPAN)]
    cues = rep.get("cues", {})
    z = rep.get("audit", {}).get("u", {}).get("calibration_z")
    checks = {
        "report_sha_matches_file": rep.get("items_sha256") == sha,
        "tag_is_x34v2": rep.get("tag") == "x34v2",
        "per_class_as_configured": rep.get("per_class") == per_class,
        "u_i0_i1_filled": n["u"] == per_class and all(n[c] == settled for c in ("i0", "i1")),
        "settled_quota_as_configured": rep.get("per_class_settled", rep.get("per_class")) == settled,
        "n0_short_only_by_reported_keys": n["n0"] + sum(rep.get("n0_pattern_shortfall", {}).values()) == n["u"]
        and n["n0"] == n_u_matched,
        "no_text_engine_disagreement_kept": not text_bad,
        "no_settled_label_differs_from_reference": not settled_bad,
        "u_calibration_abs_z_below_3": z is not None and abs(z) < 3,
        "prompts_differ_only_in_task_line": not diff_bad,
        "cue_report_written": all(k in cues and "oof_auc_surface" in cues[k] for k in ("u_vs_n0", "i1_vs_i0")),
        "seeds_in_v2_evaluation_span": not seeds_bad,
        "versions_pinned": rep.get("versions") == VERSIONS,
        "renderer_is_v1s": rep.get("renderer_sha256") == _v1_renderer_sha(),
    }
    return {"pass": all(checks.values()), "checks": checks, "path": str(items_path), "sha256": sha, "n_items": len(recs),
            "by_class": n, "u_matched": n_u_matched, "calibration_z": z,
            "cue_auc_u_n0": cues.get("u_vs_n0", {}).get("oof_auc_surface"),
            "cue_auc_i1_i0": cues.get("i1_vs_i0", {}).get("oof_auc_surface"),
            "examples": {"text": text_bad[:3], "settled": settled_bad[:3], "diff": diff_bad[:3], "seeds": seeds_bad[:3]}}


def check_dry(items_path: Path, report_path: Path, smoke_n: int) -> dict:
    from wf.research.x34v2.score import DRY_SPAN

    rep = json.loads(report_path.read_text())
    recs = _read(items_path)
    sha = sha256_file(items_path)
    checks = {"report_sha_matches_file": rep.get("items_sha256") == sha, "tag_is_dry": rep.get("tag") == "dry",
              "all_in_dry_span": all(DRY_SPAN[0] <= r["world_seed"] < DRY_SPAN[1] for r in recs),
              "enough_for_smoke": len(recs) >= smoke_n}
    return {"pass": all(checks.values()), "checks": checks, "path": str(items_path), "sha256": sha, "n_items": len(recs)}


def _audit_ok(audit: dict) -> bool:
    return all(not v["over_1pct"] for v in audit.get("by_action", {}).values())


def check_designed(d: Path, tag: str, pairs_per_level: int) -> dict:
    items_path, rep_path = d / f"items_x4_{tag}.jsonl", d / f"x4_build_report_{tag}.json"
    rep = json.loads(rep_path.read_text())
    sha = sha256_file(items_path)
    recs = _read(items_path)
    n_pairs = sum(r["item_set"] == "twin" for r in recs)
    checks = {"report_sha_matches_file": rep["sha256"].get(items_path.name) == sha,
              "variant_designed": rep.get("variant") == "designed",
              "fewshot_is_v1s": sha256_file(d / "fewshot_x4.json") == FEWSHOT_X4_SHA,
              "no_band_shortfall": all(not any(v["shortfall"]) for v in rep["levels"].values()),
              "audit_no_action_above_1pct": _audit_ok(rep["audit"]),
              "at_least_95pct_pairs": n_pairs >= 0.95 * 2 * pairs_per_level,
              "versions_pinned": rep.get("versions") == VERSIONS,
              "renderer_is_v1s": rep.get("renderer_sha256") == _v1_renderer_sha()}
    return {"pass": all(checks.values()), "checks": checks, "path": str(items_path), "sha256": sha,
            "n_items": len(recs), "n_pairs": n_pairs, "pairs_removed": rep["audit"].get("pairs_removed")}


def check_crossed(d: Path, sets_per_level: int) -> dict:
    from wf.research.x34v2.t1_crossed import TAG

    items_path, rep_path = d / f"items_x4_{TAG}.jsonl", d / f"x4_build_report_{TAG}.json"
    rep = json.loads(rep_path.read_text())
    sha = sha256_file(items_path)
    recs = _read(items_path)
    n_x = sum(r["item_set"] == "twin" and r["pair_id"].endswith("_X") for r in recs)
    checks = {"report_sha_matches_file": rep["sha256"].get(items_path.name) == sha,
              "no_set_shortfall": all(v["shortfall"] == 0 for v in rep["levels"].values()),
              "audit_no_action_above_1pct": _audit_ok(rep["audit"]),
              "at_least_95pct_x_pairs": n_x >= 0.95 * 2 * sets_per_level,
              "versions_pinned": rep.get("versions") == VERSIONS,
              "renderer_is_v1s": rep.get("renderer_sha256") == _v1_renderer_sha()}
    return {"pass": all(checks.values()), "checks": checks, "path": str(items_path), "sha256": sha,
            "n_items": len(recs), "n_x_pairs": n_x, "pairs_removed": rep["audit"].get("pairs_removed")}


def check_pinned(v1_items: Path, key: str) -> dict:
    name, want = V1_PINNED[key]
    p = v1_items / name
    if not p.exists():  # an unreadable input is an infrastructure error, not a gate reading (review P2)
        raise FileNotFoundError(str(p))
    sha = sha256_file(p)
    return {"pass": sha == want, "checks": {"sha_equals_x34_runs_md": sha == want}, "path": str(p), "sha256": sha}


def build_gate(root: Path, v1_items: Path, per_class: int, t1d_pairs_per_level: int, t1d_tag: str,
               t1c_sets_per_level: int, smoke_n: int, runs: list[str], per_class_settled: int | None = None) -> dict:
    items = root / "items"
    out = {"design": "notes/research/X34v2_design.md §9 step 2 (Gate B)", "files": {}, "inputs": {}}
    res = {}

    def guarded(name, fn, *args):
        try:
            res[name] = fn(*args)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as e:
            res[name] = {"pass": False, "error": f"{type(e).__name__}: {e}"}

    guarded("v2", check_v2, items / "v2" / "x4v2_x34v2_BabyAI-PutNextLocal-v0.jsonl",
            items / "v2" / "x4v2_x34v2_BabyAI-PutNextLocal-v0_report.json", per_class, per_class_settled)
    guarded("dry", check_dry, items / "dry" / "x4v2_dry_BabyAI-PutNextLocal-v0.jsonl",
            items / "dry" / "x4v2_dry_BabyAI-PutNextLocal-v0_report.json", smoke_n)
    guarded("practice", check_pinned, v1_items, "practice")
    if "x4_designed" in runs:
        guarded("x4_designed", check_designed, items / "t1_designed", t1d_tag, t1d_pairs_per_level)
    if "x4_crossed" in runs:
        guarded("x4_crossed", check_crossed, items / "t1_crossed", t1c_sets_per_level)
    for k in ("x3_designed", "x3_symmetric"):
        if k in runs:
            guarded(k, check_pinned, v1_items, k)
    out["checks"] = res
    for name, r in res.items():
        if name in RUN_KIND and r.get("sha256"):
            plan, kind = RUN_KIND[name]
            out["files"][name] = {"path": r["path"], "sha256": r["sha256"], "plan": plan, "analysis": kind,
                                  "n_items": r.get("n_items"), "pass": r.get("pass") is True}
        elif name in ("dry", "practice") and r.get("sha256"):
            out["inputs"][name] = {"path": r["path"], "sha256": r["sha256"]}
    v2 = res.get("v2", {})
    out["cue_auc_u_n0"], out["cue_auc_i1_i0"] = v2.get("cue_auc_u_n0"), v2.get("cue_auc_i1_i0")
    out["config"] = {"per_class": per_class, "per_class_settled": per_class_settled or per_class,
                     "t1d_pairs_per_level": t1d_pairs_per_level, "t1d_tag": t1d_tag,
                     "t1c_sets_per_level": t1c_sets_per_level, "smoke_n": smoke_n, "runs": runs}
    # review P2: a shared block (the v2 classes, the smoke's dry set and the practice file) and a pass per run, so that a
    # failure in one of v1's runs blocks only that run; "pass" is the shared block's
    out["shared"] = {"pass": all(res.get(k, {}).get("pass") is True for k in SHARED), "parts": list(SHARED)}
    out["runs_pass"] = {r: out["files"].get(r, {}).get("pass", False) for r in runs}
    out["pass"] = out["shared"]["pass"]
    out["infrastructure_errors"] = {k: v["error"] for k, v in res.items() if "error" in v and k in SHARED}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34v2.build_gate")
    ap.add_argument("--root", required=True)
    ap.add_argument("--v1-items", required=True)
    ap.add_argument("--per-class", type=int, required=True)
    ap.add_argument("--per-class-settled", type=int, default=None)  # I0, I1 quota; default --per-class
    ap.add_argument("--t1d-pairs-per-level", type=int, required=True)
    ap.add_argument("--t1d-tag", default="test600")
    ap.add_argument("--t1c-sets-per-level", type=int, required=True)
    ap.add_argument("--smoke-n", type=int, required=True)
    ap.add_argument("--runs", default="v2,x4_designed,x4_crossed,x3_designed,x3_symmetric")
    ap.add_argument("--commit", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    gp = root / "gates" / "build_gate.json"
    if gp.exists() and json.loads(gp.read_text()).get("pass") is True:
        raise SystemExit(f"{gp} exists and passed: a gate is written once")
    runs = [r for r in a.runs.split(",") if r]
    if "v2" not in runs or any(r not in RUN_KIND for r in runs):
        raise SystemExit(f"runs must include v2 and come from {sorted(RUN_KIND)}")
    g = build_gate(root, Path(a.v1_items), a.per_class, a.t1d_pairs_per_level, a.t1d_tag, a.t1c_sets_per_level,
                   a.smoke_n, runs, a.per_class_settled)
    g["commit"] = a.commit
    if g["infrastructure_errors"]:  # review P2: an unreadable shared input writes no gate, so the gate can be retried
        print(json.dumps({"no gate written; shared inputs unreadable": g["infrastructure_errors"]}))
        return 2
    write_gate_once(gp, g)
    print(json.dumps({"shared_pass": g["pass"], "runs_pass": g["runs_pass"]}))
    return 0 if g["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
