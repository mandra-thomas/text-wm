"""Recompute the τ-bench retail metrics from per-item scores and compare them with the committed metrics files.

    python repro/secondary/taubench/recompute.py          (from the top level of the extracted ZIP)

Three studies, each run by its own analysis code in a separate process (the module names clash):
  notes/tau_metrics.json           the first τ-bench study; wf/tau/pipeline.py on main (= the analysed commit c737cd6)
  notes/tau_families_metrics.json  τ families; wf/tau/families.py from repro/snapshots/tau-families-a078a8d.tar.gz
  notes/tau_auth_metrics.json      authorization study; wf/tau/auth.py from repro/snapshots/tau-auth-f70b285.tar.gz
  notes/tau_auth_l32_metrics.json  its Llama-3.2-3B extension; wf/tau/auth.py from repro/snapshots/tau-auth-a70e652.tar.gz
Each worker rebuilds the items and score records from data/ and runs the body of the study's run_*_analysis function
(its own model_block, verdict and comparison functions), leaving out only file reading, run bookkeeping and the
tokenizer reports (made at scoring time, not derived from scores). Every leaf of the committed file is compared with
the recomputed one by exact equality (floats with ==, NaN equal to NaN), with one exception: the median two-way
probability masses (exp(logp_plus) + exp(logp_minus), keys containing "mass_median") may differ by a relative 1e-12,
because math.exp comes from the platform's C library and differs in the last bit between the cluster's Linux and
other systems (one such leaf, in notes/tau_auth_l32_metrics.json, differs by 1.1e-16 on macOS). Exit status 1 on any
mismatch.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = HERE.parents[2]  # the extracted ZIP's top level (holds wf/, notes/, repro/)
SNAPSHOTS = TOP / "repro" / "snapshots"
STUDIES = {  # name -> (committed metrics, code: None = main, else snapshot name)
    "tau": ("notes/tau_metrics.json", None),
    "families": ("notes/tau_families_metrics.json", "tau-families-a078a8d"),
    "auth": ("notes/tau_auth_metrics.json", "tau-auth-f70b285"),
    "auth_l32": ("notes/tau_auth_l32_metrics.json", "tau-auth-a70e652"),
}
EXP_TOL = 1e-12  # relative tolerance for "mass_median" leaves only (see the module docstring)
# leaves not compared: tokenizer reports written at scoring time, and run bookkeeping (cluster paths, commit ids)
SKIP = {
    "tau": [("token_checks",)],
    "families": [("token_reports",), ("reference_run", "folders"), ("reference_run", "git_sha"), ("reference_check", "path")],
    "auth": [("token_checks",)],
    "auth_l32": [("token_checks",)],
}


# ---------------- workers (run in a child process, with one code version first on sys.path) ----------------


def worker_tau() -> dict:
    """wf.tau.pipeline.run_tau_analysis, non-smoke branch, fed from data/."""
    import _taudata as D
    from wf.tau import pipeline as P

    cfg = {"models": ["qwen3-8b-fewshot", "llama3.1-8b-fewshot"]}  # runs/tau_analysis/config.json
    scfg = D.configs()["tau_score"]
    items = D.items()  # == scoring_sets(scfg): score_unachievable false, natural items scored
    # extra_arm_ids hashes the original item ids, so its draw is read from the stored flags
    arms = {"rules_only": {t["id"] for t in items if t["_arm_rules_only"]}, "matched": {t["id"] for t in items if t["_arm_matched"]}}
    primary_items = [t for t in items if P.is_primary(t)]
    main = [t for t in items if t["source"] == "generated" and t["main_pool"]]
    natural = [t for t in items if t["source"] == "natural"]
    unach = [t for t in items if t["source"] == "generated" and not t["main_pool"]]
    arm_items = {arm: [t for t in items if t["id"] in ids] for arm, ids in arms.items()}
    hashes = {t["id"]: t["_item_hash"] for t in items}  # item_hash of the original item text
    scores = D.scores("scores_tau_score.csv.gz", hashes)
    stale = sum(1 for s in scores if hashes.get(s["transition_id"]) != s.get("item_hash"))
    models = tuple(cfg["models"])
    wanted = {(m, t["id"], *job) for m in models for t in items for job in P.jobs_for(t, scfg, arms)}
    got = {P.score_key(s) for s in scores}
    missing = len(wanted - got)
    report = {"items": {"primary": len(primary_items), "primary_users": len({t["user_id"] for t in primary_items}),
                        "main": len(main), "main_users": len({t["user_id"] for t in main}),
                        "natural": len(natural), "unachievable": len(unach),
                        **{f"{arm}_arm": len(v) for arm, v in arm_items.items()}},
              "missing_scores": missing, "stale_scores": stale, "models": {}}
    by_model = {m: {(s["transition_id"], s.get("arm", "main"), s.get("action", "fail"), s["readout"], s["condition"]): s
                    for s in scores if s["model"] == m} for m in models}
    primary, checks, matched = {}, {}, {}
    for m in models:
        blk = P.model_block(by_model[m], primary_items, main, natural, unach, arm_items)
        report["models"][m] = blk
        primary[m] = blk["primary"]["first"]["aligned_minus_swapped"]
        checks[m] = P.checks_of(blk["primary_controls"])
        if blk["matched_arm"]:
            matched[m] = blk["matched_arm"]["first"]["matched"]["aligned_minus_swapped"]
    report["verdicts"] = P.verdicts(primary, checks)
    report["sensitivity_without_fewshot_tool_classes"] = P.sensitivity_verdicts(
        {m: report["models"][m]["primary"]["first_without_fewshot_tool_classes"]["aligned_minus_swapped"] for m in models}, primary)
    report["matched_arm_verdicts"] = P.matched_verdicts(matched, report["verdicts"]["per_model"]) if matched else None
    return report


def worker_families() -> dict:
    """wf.tau.families.run_tau_family_analysis at a078a8d, non-smoke branch, fed from data/."""
    import _taudata as D
    from wf.tau import families as FA
    from wf.tau import pipeline as P

    cfg = {"models": ["mistral-7b-v0.3", "llama3.2-3b"], "placement_items": 300,  # runs/tau_family_analysis/config.json
           "placement_run": "tau_family_placement_mistral-7b-v0.3", "reference_run": "tau_score_reference"}
    every = [t for t in D.items() if P.is_primary(t)]  # == primary_items(cfg): the 856 primary items in build order
    hashes = {t["id"]: t["_item_hash"] for t in every}
    fam = D.scores("scores_tau_family.csv.gz", hashes)
    scores = {m: [x for x in fam if x["model"] == m] for m in cfg["models"]}
    wanted = {m: {(m, t["id"], *job) for t in every for job in FA.jobs_for(t)} for m in cfg["models"]}
    missing = {m: len(wanted[m] - {FA.score_key(x) for x in scores[m]}) for m in cfg["models"]}
    stale = {m: sum(1 for x in scores[m] if hashes.get(x["transition_id"]) != x.get("item_hash")) for m in cfg["models"]}
    report = {"items": {"primary": len(every), "primary_users": len({t["user_id"] for t in every})},
              "missing_scores": missing, "stale_scores": stale, "models": {},
              "excluded": FA.EXCLUDED, "design": "notes/tau_families_design.md"}
    by_model = {m: FA._by(scores[m], m) for m in cfg["models"]}
    for m in cfg["models"]:
        report["models"][m] = FA.model_block(by_model[m], every)
    # _read_reference: the reference models' records of this protocol's jobs, from the first study's scoring run
    all_hashes = {t["id"]: t["_item_hash"] for t in D.items()}
    ref_wanted = {(m, t["id"], *job) for m in FA.REFERENCE for t in every for job in FA.PROTOCOL_JOBS}
    ref_recs = [x for x in D.scores("scores_tau_score.csv.gz", all_hashes) if FA.score_key(x) in ref_wanted]
    ref_info = {"run": cfg["reference_run"], "problems": [],
                "stale": sum(1 for x in ref_recs if hashes[x["transition_id"]] != x.get("item_hash")),
                "missing": len(ref_wanted - {FA.score_key(x) for x in ref_recs})}
    report["reference_run"] = ref_info
    ref_by = {m: FA._by(ref_recs, m) for m in FA.REFERENCE} if ref_recs else {}
    report["reference"] = {m: FA.model_block(b, every) for m, b in ref_by.items()}
    report["reference_check"] = FA.reference_check(report["reference"], TOP / "notes" / "tau_metrics.json")
    report["verdicts"] = FA.family_verdicts(report["models"], FA.SCORED)
    report["sensitivity_without_fewshot_tool_classes"] = P.sensitivity_verdicts(
        {m: report["models"][m]["primary"]["first_without_fewshot_tool_classes"]["aligned_minus_swapped"] for m in report["models"]},
        {m: report["models"][m]["primary"]["first"]["aligned_minus_swapped"] for m in report["models"]},
        models=FA.SCORED)
    for m, x in report["verdicts"]["per_model"].items():
        blk = report["models"].get(m)
        x["ci_above_0"] = bool(blk) and P._ci_above(blk["primary"]["first"]["aligned_minus_swapped"])
    everyone = {**by_model, **ref_by}
    ms = cfg["models"]
    pairs = [(a, b) for a in ms for b in ref_by] + [(a, b) for i, a in enumerate(ms) for b in ms[i + 1:]]
    report["comparisons"] = {f"{a} vs {b}": {r: FA.compare(everyone[a], everyone[b], every, r) for r in ("first", "yn")}
                             for a, b in pairs}
    report["comparisons_note"] = ("descriptive; a model not interpretable or gated to inconclusive is left out of every "
                                  "cross-model reading (design §7.5); the yes/no comparison is read only for models "
                                  "interpretable on the yes/no readout")
    FA.mark_comparisons(report)
    report["patterns"] = FA.pattern_readings(report["verdicts"]["per_model"],
                                             {k: v["first"] for k, v in report["comparisons"].items()},
                                             {m: b["description"] for m, b in report["models"].items()},
                                             {m: b["description"] for m, b in report["reference"].items()})
    alt = [x for x in D.scores("scores_tau_family_placement.csv.gz", hashes) if x["model"] == FA.PLACEMENT_MODEL + FA.FIRST_TURN]
    pitems = FA.placement_items(every, int(cfg["placement_items"]))  # seeded sample in id order (ids keep their order)
    report["placement"] = {**FA.placement_block(by_model[FA.PLACEMENT_MODEL], FA._by(alt, FA.PLACEMENT_MODEL + FA.FIRST_TURN), pitems),
                           "run": cfg["placement_run"]}
    return report


def worker_auth() -> dict:
    """wf.tau.auth.run_tau_auth_analysis at f70b285, non-smoke branch, fed from data/."""
    import _taudata as D
    from wf.tau import auth as AU
    from wf.tau import pipeline as P

    cfg = {"models": ["qwen3-8b-fewshot", "llama3.1-8b-fewshot"], "n_perm_primary": 10000}  # runs/tau_auth_analysis/config.json
    by_id = {t["id"]: t for t in D.items()}
    order = D.auth_order()  # == chosen_items(scfg): h(id, "auth") order per class, drawn from the original ids
    items = [by_id[i] for i, _ in order]
    comp = {i for i, c in order if c}
    comp_items = [t for t in items if t["id"] in comp]
    hashes = {t["id"]: t["_item_hash"] for t in items}
    scores = D.scores("scores_tau_auth.csv.gz", hashes)
    stale = sum(1 for s in scores if hashes.get(s["transition_id"]) != s.get("item_hash"))
    models = tuple(cfg["models"])
    wanted = {(m, t["id"], *j) for m in models for t, j in AU.all_jobs(items, comp)}
    missing = len(wanted - {AU.score_key(s) for s in scores})
    report = {"items": len(items), "users": len({t["user_id"] for t in items}),
              "comprehension_items": len(comp_items), "by_class": {c: sum(t["cls"] == c for t in items) for c in AU.CLASSES},
              "missing_scores": missing, "stale_scores": stale, "models": {}}
    by_model = {m: {(s["transition_id"], s["arm"], s["action"], s["readout"], s["condition"]): s for s in scores if s["model"] == m}
                for m in models}
    primary, gates = {}, {}
    for m in models:  # the analysis config names no reference run, so there is no reproducibility block
        blk = AU.model_block(by_model[m], items, comp_items, int(cfg["n_perm_primary"]))
        report["models"][m] = blk
        primary[m] = blk["primary"]
        gates[m] = blk["gates"]
    report["decision"] = AU.decide(primary, gates, by_class={m: report["models"][m]["by_class"] for m in models},
                                   shares={m: report["models"][m]["removed_shares"] for m in models})
    return report


def worker_auth_l32() -> dict:
    """wf.tau.auth.run_tau_auth_analysis at a70e652 (the Llama-3.2-3B extension), non-smoke branch, fed from data/."""
    import _taudata as D
    from wf.tau import auth as AU

    cfg = {"models": ["llama3.2-3b"], "holm_family": ["llama3.2-3b"], "n_perm_primary": 10000}  # tau_auth_l32_analysis
    by_id = {t["id"]: t for t in D.items()}
    order = D.auth_order()  # the same 192 items and 24 comprehension items (same build, same item settings)
    items = [by_id[i] for i, _ in order]
    comp = {i for i, c in order if c}
    comp_items = [t for t in items if t["id"] in comp]
    hashes = {t["id"]: t["_item_hash"] for t in items}
    scores = D.scores("scores_tau_auth_l32.csv.gz", hashes)
    stale = sum(1 for s in scores if hashes.get(s["transition_id"]) != s.get("item_hash"))
    models, family = tuple(cfg["models"]), tuple(cfg["holm_family"])
    wanted = {(m, t["id"], *j) for m in models for t, j in AU.all_jobs(items, comp)}
    missing = len(wanted - {AU.score_key(s) for s in scores})
    report = {"items": len(items), "users": len({t["user_id"] for t in items}),
              "comprehension_items": len(comp_items), "by_class": {c: sum(t["cls"] == c for t in items) for c in AU.CLASSES},
              "missing_scores": missing, "stale_scores": stale, "models": {}}
    by_model = {m: {(s["transition_id"], s["arm"], s["action"], s["readout"], s["condition"]): s for s in scores if s["model"] == m}
                for m in models}
    # _reference_scores: the config's reference run is the τ families scoring run of Llama-3.2-3B (every record, keyed)
    all_hashes = {t["id"]: t["_item_hash"] for t in D.items()}
    reference: dict = {}
    for s in D.scores("scores_tau_family.csv.gz", all_hashes):
        reference.setdefault(s["model"], {})[(s["transition_id"], s.get("arm", "main"), s.get("action", "fail"),
                                               s["readout"], s["condition"])] = s
    primary, gates = {}, {}
    for m in models:
        blk = AU.model_block(by_model[m], items, comp_items, int(cfg["n_perm_primary"]))
        blk["reproducibility_main_arm"] = AU.reproducibility(by_model[m], reference.get(m, {}))
        report["models"][m] = blk
        primary[m] = blk["primary"]
        gates[m] = blk["gates"]
    report["decision"] = AU.decide(primary, gates, by_class={m: report["models"][m]["by_class"] for m in models},
                                   shares={m: report["models"][m]["removed_shares"] for m in models}, family=family)
    return report


def run_worker(name: str, code: str, out: str) -> None:
    sys.path[:0] = [code, str(HERE)]
    report = {"tau": worker_tau, "families": worker_families, "auth": worker_auth, "auth_l32": worker_auth_l32}[name]()
    Path(out).write_text(json.dumps({"report": report, "cpu_seconds": time.process_time()}), encoding="utf-8")


# ---------------- comparison (parent process; no project code imported) ----------------


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, path + (i,))
    else:
        yield path, x


def get(x, path):
    for k in path:
        if isinstance(x, dict) and k in x:
            x = x[k]
        elif isinstance(x, list) and isinstance(k, int) and k < len(x):
            x = x[k]
        else:
            raise KeyError(path)
    return x


def same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (a != a and b != b) or a == b
    return type(a) is type(b) and a == b


def rel(a, b) -> float:
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return 0.0
    if a != a or b != b or a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def compare(name: str, committed: dict, mine: dict) -> tuple[int, int, float, int, int]:
    n = ok = skipped = tol = 0
    worst = 0.0
    for path, want in leaves(committed):
        label = name + ":" + ".".join(str(k) for k in path)
        if any(path[:len(s)] == s for s in SKIP[name]):
            skipped += 1
            continue
        n += 1
        try:
            got = get(mine, path)
        except KeyError:
            print(f"MISMATCH {label}: committed {want!r}, recomputed (absent)")
            continue
        if same(got, want):
            ok += 1
            print(f"MATCH {label}")
        elif any("mass_median" in str(k) for k in path) and rel(got, want) <= EXP_TOL:
            ok += 1
            tol += 1
            worst = max(worst, rel(got, want))
            print(f"MATCH {label} (within relative {EXP_TOL:g}: committed {want!r}, recomputed {got!r}; platform exp)")
        else:
            worst = max(worst, rel(got, want))
            print(f"MISMATCH {label}: committed {want!r}, recomputed {got!r}")
    return n, ok, worst, skipped, tol


def main() -> int:
    t0 = time.time()
    total = matched = 0
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        procs = {}
        for name, (_, snap) in STUDIES.items():
            if snap is None:
                code = str(TOP)
            else:
                with tarfile.open(SNAPSHOTS / f"{snap}.tar.gz") as tf:
                    tf.extractall(tmp, filter="data")
                code = str(Path(tmp) / snap)
            out = str(Path(tmp) / f"{name}.json")
            procs[name] = (subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", name, code, out],
                                            cwd=tmp), out)
        summary = []
        for name, (p, out) in procs.items():
            if p.wait() != 0:
                print(f"{name}: worker failed (exit {p.returncode})")
                return 1
            committed = json.loads((TOP / STUDIES[name][0]).read_text(encoding="utf-8"))
            res = json.loads(Path(out).read_text(encoding="utf-8"))
            n, ok, w, skipped, tol = compare(name, committed, res["report"])
            summary.append(f"  {STUDIES[name][0]}: {n} compared, {ok} match ({ok - tol} exactly, {tol} within relative "
                           f"{EXP_TOL:g}; max relative difference {w:.3g}); {skipped} tokenizer/bookkeeping leaves not "
                           f"compared; worker {res['cpu_seconds']:.0f} CPU-s")
            total, matched, worst = total + n, matched + ok, max(worst, w)
    print("\n".join(summary))
    print(f"taubench: {total} compared, {matched} match (max relative difference {worst:.3g}); {time.time() - t0:.0f} s")
    return 0 if matched == total else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(main())
