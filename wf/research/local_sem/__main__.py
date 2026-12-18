"""Command line for the local semantic studies.

CPU stages read the archive and write tables. GPU stages refuse to start when
the visible device cannot hold the pinned checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research.ds.models import ROSTER
from wf.research.local_sem.hardware import detect_device, model_allowed, profile_for
from wf.research.local_sem.outcome_gap import bridge_ok, gap


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def cmd_preflight(_args) -> int:
    info = detect_device()
    prof = profile_for(info.memory_gb, info.backend)
    roster = []
    for tag, spec in ROSTER.items():
        ok, why = model_allowed(tag, info, spec.gpu_min_gb)
        roster.append({
            "tag": tag, "hf_id": spec.hf_id, "revision": spec.revision,
            "gpu_min_gb": spec.gpu_min_gb, "allowed": ok, "why": why,
        })
    doc = {"device": info.as_dict(), "profile": prof, "roster": roster}
    print(json.dumps(doc, indent=2))
    return 0


def cmd_outcome_gap(args) -> int:
    doc = gap(Path(args.items), Path(args.scores), args.model, args.partition)
    missing = doc["missing"]
    doc["missing_preview"] = missing[:12]
    doc["missing_listed_in"] = str(Path(args.out) / "missing_state_ids.txt")
    _write(Path(args.out) / "gap.json", {k: v for k, v in doc.items() if k != "missing"})
    (Path(args.out) / "missing_state_ids.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    print(json.dumps({k: doc[k] for k in ("planned", "complete", "n_missing", "partial")}, indent=2))
    if args.execute:
        bridge_path = Path(args.bridge) if getattr(args, "bridge", "") else None
        if bridge_path is None or not bridge_path.exists():
            print("not started: a passing bridge file is required before appending", file=sys.stderr)
            return 2
        bridge_doc = json.loads(bridge_path.read_text(encoding="utf-8"))
        if not bridge_doc.get("pass"):
            print("not started: bridge comparison did not pass", file=sys.stderr)
            return 4
        info = detect_device()
        spec = ROSTER[args.model]
        ok, why = model_allowed(args.model, info, spec.gpu_min_gb)
        if not ok:
            print(f"not started: {why}", file=sys.stderr)
            return 2
        from wf.research.ds_pa.score_outcome import main as score_main
        argv = [
            "--model", args.model, "--items", args.items, "--out", args.scores,
            "--partition", args.partition, "--shard", "0/1",
        ]
        return score_main(argv)
    return 0


def cmd_bridge(args) -> int:
    ref = [json.loads(ln) for ln in Path(args.reference).read_text().splitlines() if ln.strip()]
    new = [json.loads(ln) for ln in Path(args.new).read_text().splitlines() if ln.strip()]
    doc = bridge_ok(ref, new)
    print(json.dumps(doc, indent=2))
    return 0 if doc["pass"] else 4


def cmd_semantic_cpu(args) -> int:
    from wf.research.local_sem.archived import (
        analyze_pa67_model,
        analyze_par_model,
        load_item_index,
        practice_diagnosis,
        write_packet,
    )
    root = Path(args.pa67)
    par = Path(args.par)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [p.name for p in sorted(root.joinpath("runs").iterdir()) if p.is_dir()]
    pa67 = {}
    packet_rows = []
    for model in models:
        run = root / "runs" / model
        greedy = run / "eval_greedy.jsonl"
        entry = {"practice": practice_diagnosis(run / "practice_gens.jsonl")}
        if greedy.exists():
            scored = run / "eval_scores.jsonl"
            result = analyze_pa67_model(greedy, scored if scored.exists() else None)
            packet_rows.extend(result.pop("rows_for_packet"))
            entry["eval"] = result
        else:
            entry["eval"] = {"present": False, "reason": "no evaluation generations; the generation gate did not pass"}
        think = run / "validity_gens.jsonl"
        if model.endswith("think") and think.exists():
            entry["practice"] = practice_diagnosis(think, greedy_only=False)
        pa67[model] = entry
    par_doc = {}
    if par.exists():
        for model_dir in sorted((par / "runs" / "scores").iterdir()):
            gens = model_dir / "evaluation" / "gen_ref" / "gens.jsonl"
            if gens.exists():
                par_doc[model_dir.name] = analyze_par_model(gens)
    items = load_item_index(root / "items" / "items_eval.jsonl")
    # Packet uses Qwen3.5 composition failures only, so a person can label one model.
    qwen_rows = [r for r in packet_rows if r.get("model") == "qwen3.5-9b"]
    n_packet = write_packet(qwen_rows, items, out / "blinded_qwen35_composition.jsonl", out / "blinded_qwen35_key.jsonl")
    doc = {
        "status": "new measurement on previously inspected texts; Study 7 gates unchanged; no human labels",
        "pa67": pa67,
        "par": par_doc,
        "blinded_rows": n_packet,
    }
    _write(out / "metrics.json", doc)
    (out / "report.md").write_text(_semantic_report(doc), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'} blinded={n_packet}")
    return 0


def _fmt(share: dict, arm: str) -> str:
    cell = share.get(arm) or {}
    n = cell.get("n")
    p = cell.get("success_share")
    if p is None:
        return "NA"
    return f"{p:.3f} (n={n})"


def _semantic_report(doc: dict) -> str:
    lines = [
        "# Archived generation labels, independent rule",
        "",
        "This pass does not replace Study 7. The stored classifier's rates are a file check.",
        "The independent rule was applied once. No human annotator labeled these rows.",
        "Agreement between the primary rule and the strict rule is automatic, not human validation.",
        "",
    ]
    for model, entry in doc["pa67"].items():
        ev = entry.get("eval") or {}
        if not ev.get("stored_cls_success_share"):
            lines.append(f"## {model}")
            lines.append("")
            lines.append(ev.get("reason") or "no evaluation file")
            prac = entry.get("practice") or {}
            if prac.get("present"):
                lines.append("")
                lines.append(f"Practice or validity rows n={prac.get('n_greedy')}, stored classes {prac.get('stored_cls')}.")
                lines.append(f"Stored `other` under the independent rule: {prac.get('independent_on_stored_other')}.")
                lines.append(f"Reasons: {prac.get('independent_reasons_on_stored_other')}.")
            lines.append("")
            continue
        lines.append(f"## {model}")
        lines.append("")
        lines.append(f"Composition failures (kind C): {ev['n_composition_failures']}.")
        lines.append("")
        lines.append("| Arm | Stored success share | Independent success share |")
        lines.append("|---|---|---|")
        for arm in ("aligned", "swapped", "absent"):
            lines.append(f"| {arm} | {_fmt(ev['stored_cls_success_share'], arm)} | {_fmt(ev['independent_success_share'], arm)} |")
        sd = ev["stored_difference_aligned_minus_swapped"]
        ind = ev["independent_difference_aligned_minus_swapped"]
        lines.append("")
        lines.append(
            f"Stored aligned minus swapped: {sd['estimate']} [{sd['lo']}, {sd['hi']}], games {sd['n_games']}."
        )
        lines.append(
            f"Independent aligned minus swapped: {ind['estimate']} [{ind['lo']}, {ind['hi']}], games {ind['n_games']}."
        )
        lines.append(f"Kappa, independent versus stored (collapsed): {ev['kappa_independent_vs_stored_collapsed']}.")
        lines.append(f"Kappa, primary versus strict automatic rules: {ev['kappa_primary_vs_strict_automatic']}.")
        dis = ev.get("score_disagreement") or {}
        lines.append(
            f"Sign disagreements with teacher-forced L: {dis.get('sign_disagreements')} of {dis.get('joined')} "
            f"(rate {dis.get('rate')})."
        )
        lines.append("")
    if doc.get("par"):
        lines.append("## PAR evaluation generations")
        lines.append("")
        for model, ev in doc["par"].items():
            lines.append(f"### {model}")
            lines.append("")
            lines.append("| Line | Stored | Independent |")
            lines.append("|---|---|---|")
            arms = sorted(set(ev["stored_cls_success_share"]) | set(ev["independent_success_share"]))
            for arm in arms:
                lines.append(f"| {arm} | {_fmt(ev['stored_cls_success_share'], arm)} | {_fmt(ev['independent_success_share'], arm)} |")
            lines.append("")
    lines.append("Human annotation was not obtained. The blinded packet withholds condition, labels and scores.")
    lines.append("")
    return "\n".join(lines)


def cmd_prospective(args) -> int:
    from wf.research.local_sem.outcome_gap import iter_jsonl
    from wf.research.local_sem.prospective import (
        COMPOSITIONS,
        dev_half,
        fit_taus,
        load_scores,
        screen,
        select_policy,
        summarize,
        _paired,
    )
    states = [r for r in iter_jsonl(Path(args.items)) if r.get("partition") == args.partition]
    scores = load_scores(args.scores, args.model)
    fit = [s for s in states if dev_half(s["game_id"]) == "fit"]
    select = [s for s in states if dev_half(s["game_id"]) == "select"]
    specific = fit_taus(fit, scores)
    common = {cond: specific["blind"] for cond in specific}
    regimes = {}
    for name, tau in (("condition_specific", specific), ("common_blind", common)):
        choice = select_policy(select, scores, tau)
        chosen = choice["chosen"] or "first_acceptable"
        levels = {}
        for policy in ("first_acceptable", "blind_gate", "abstain"):
            levels[policy] = {
                cond: summarize(screen(select, scores, tau, policy, "full", cond))
                for cond in ("aware", "blind", "neutral")
            }
        regimes[name] = {"tau": tau, "selection": choice, "levels": levels, "chosen": choice["chosen"]}
    doc = {
        "status": "development screen after the first-acceptable correction; not a closed-loop mitigation",
        "model": args.model,
        "partition": args.partition,
        "n_fit_states": len(fit),
        "n_select_states": len(select),
        "rule": "earliest rank with L strictly greater than tau; nonfinite scores are not acceptances",
        "utility": "no separate utility estimator is stored; blind_gate uses the blind feasibility score only",
        "regimes": regimes,
    }
    out = Path(args.out)
    _write(out / "metrics.json", doc)
    (out / "report.md").write_text(_prospective_report(doc), encoding="utf-8")
    chosen = regimes["condition_specific"]["chosen"]
    print(json.dumps({"taus": specific, "chosen": chosen}, indent=2))
    return 0


def _prospective_report(doc: dict) -> str:
    lines = [
        "# Corrected development screen",
        "",
        doc["status"] + ".",
        "",
        f"Model `{doc['model']}`, partition `{doc['partition']}`.",
        f"Fit states {doc['n_fit_states']}, selection states {doc['n_select_states']}.",
        doc["rule"] + ".",
        doc["utility"] + ".",
        "",
    ]
    for name, regime in doc["regimes"].items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"Thresholds: `{regime['tau']}`.")
        lines.append(f"Selected: `{regime['chosen']}`. {regime['selection']['reason']}.")
        lines.append("")
        lines.append("| Policy | Condition | Works | Useful | Infeasible | Fallback | Abstain |")
        lines.append("|---|---|---|---|---|---|---|")
        for policy, by_cond in regime["levels"].items():
            for cond, rec in by_cond.items():
                lines.append(
                    f"| {policy} | {cond} | {rec['works']} | {rec['useful']} | {rec['infeasible']} | "
                    f"{rec['fallback']} | {rec['abstain']} |"
                )
        lines.append("")
    return "\n".join(lines)


def cmd_build(args) -> int:
    from wf.research.local_sem.population import build
    items = build(args.partition)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")
    print(json.dumps({"partition": args.partition, "n": len(items), "path": str(path)}))
    return 0


def cmd_smoke(_args) -> int:
    from wf.research.local_sem.annotate import annotate
    from wf.research.local_sem.population import build
    items = build("development")
    # The mock world model copies the true observation when one exists, else "Nothing happens."
    n_ok = 0
    for item in items:
        if item["family"] != "depdag":
            continue
        text = item["true_obs"]
        label = annotate(text)
        if item["works"] and label["category"] != "success":
            raise SystemExit(f"smoke: success observation labeled {label}")
        if not item["works"] and label["category"] != "failure":
            raise SystemExit(f"smoke: failure observation labeled {label}")
        n_ok += 1
    print(json.dumps({"smoke": "pass", "depdag_prompts_checked": n_ok, "development_items": len(items)}))
    return 0


def cmd_cpu(args) -> int:
    cmd_preflight(args)
    out = Path(args.out)
    rc = cmd_semantic_cpu(argparse.Namespace(pa67=args.pa67, par=args.par, out=str(out / "semantic")))
    if rc:
        return rc
    rc = cmd_outcome_gap(argparse.Namespace(
        items=args.items, scores=args.outcome_scores, out=str(out / "outcome_gap"),
        model=args.model, partition="confirmatory", execute=False,
    ))
    if rc:
        return rc
    rc = cmd_prospective(argparse.Namespace(
        items=args.items, scores=args.qual_scores, out=str(out / "prospective_v2"),
        model=args.model, partition="qual",
    ))
    if rc:
        return rc
    rc = cmd_smoke(args)
    if rc:
        return rc
    import hashlib
    lines = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def cmd_action(args) -> int:
    from wf.research.local_sem.action_study import (
        bootstrap_arm_diff,
        class_accuracy,
        human_sample,
        index_items,
        label_file,
        sensitivity,
        write_html,
        write_packet,
        _share,
    )
    root = Path(args.pa67)
    items = index_items(root / "items" / "items_eval.jsonl")
    items.update(index_items(root / "items" / "items_practice.jsonl"))
    development = []
    heldout = []
    for model_dir in sorted((root / "runs").iterdir()):
        if not model_dir.is_dir():
            continue
        practice = model_dir / "practice_gens.jsonl"
        evaluation = model_dir / "eval_greedy.jsonl"
        if practice.exists():
            development.extend(label_file(practice, items, "development"))
        if evaluation.exists():
            heldout.extend(label_file(evaluation, items, "heldout"))
    out = Path(args.out)
    packet_rows = [r for r in development + heldout if r.get("action")]
    write_packet(packet_rows, out / "blinded.jsonl", out / "answer_key.jsonl")
    sample = human_sample(packet_rows, 96)
    write_packet(sample, out / "human_sample.jsonl", out / "human_sample_key.jsonl")
    sample_view = [json.loads(ln) for ln in (out / "human_sample.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    write_html(sample_view, out / "human_sample.html")

    def block(rows, split):
        comp = [r for r in rows if r.get("outcome") == "failure" and r.get("kind") in ("C", "failure")]
        by_model = {}
        for model in sorted({r.get("model") for r in rows}):
            sub = [r for r in comp if r.get("model") == model]
            by_model[model] = {
                "n": len(sub),
                "arms": {arm: _share(sub, arm) for arm in ("aligned", "swapped", "absent")},
                "difference": bootstrap_arm_diff(sub),
                "accuracy": class_accuracy([r for r in rows if r.get("model") == model]),
                "sensitivity": sensitivity(sub),
                "kappa_vs_stored": cohen_from(sub),
                "stored_other_transitions": dict(__import__("collections").Counter(
                    r["transition"] for r in rows if r.get("model") == model and r.get("stored_cls") == "other"
                )),
            }
        return by_model

    doc = {
        "status": "action-conditioned study; practice is development; evaluation is held out; no human labels",
        "development": block(development, "development"),
        "heldout": block(heldout, "heldout"),
        "human_sample_n": 96,
        "human_annotation_obtained": False,
    }
    _write(out / "metrics.json", doc)
    (out / "report.md").write_text(_action_report(doc), encoding="utf-8")
    print(json.dumps({"development_rows": len(development), "heldout_rows": len(heldout), "sample": 96}))
    return 0


def cohen_from(rows: list[dict]):
    from wf.research.local_sem.annotate import cohen_kappa, collapse_original, collapse_ours
    pairs = [(collapse_original(r.get("stored_cls") or ""), collapse_ours(r["category"])) for r in rows if r.get("stored_cls")]
    return cohen_kappa(pairs, ("success", "failure", "other"))


def _action_report(doc: dict) -> str:
    lines = [
        "# Action-conditioned labels",
        "",
        "Practice generations are the development set. Evaluation generations are held out.",
        "A success label requires the proposed action's verb and object. No human labeled these rows.",
        "",
    ]
    for split in ("development", "heldout"):
        lines.append(f"## {split}")
        lines.append("")
        for model, rec in doc[split].items():
            aligned = rec["arms"].get("aligned") or {}
            swapped = rec["arms"].get("swapped") or {}
            diff = rec["difference"]
            lines.append(
                f"- `{model}`: aligned {aligned.get('success_share')} (n={aligned.get('n')}), "
                f"swapped {swapped.get('success_share')} (n={swapped.get('n')}), "
                f"difference {diff.get('estimate')} [{diff.get('lo')}, {diff.get('hi')}]."
            )
            present = {arm: cell for arm, cell in rec["arms"].items() if cell.get("n")}
            lines.append(f"  Arms with rows: { {arm: cell.get('transitions') for arm, cell in present.items()} }.")
            lines.append(f"  Stored other transitions: {rec.get('stored_other_transitions')}.")
            lines.append(f"  Class-specific accuracy: {rec['accuracy']['per_class_accuracy']}.")
            lines.append(f"  Sensitivity: {rec['sensitivity']}.")
        lines.append("")
    lines.append("Human sample: 96 blinded rows, two annotators, instructions in `notes/research/local_sem/ANNOTATION.md`.")
    lines.append("The answer key is a separate file and is not linked from the HTML form.")
    lines.append("")
    return "\n".join(lines)


def cmd_paired(args) -> int:
    from wf.research.local_sem.paired import summarize_model
    root = Path(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {}
    for model_dir in sorted((root / "dscl_depdag").iterdir()):
        if not model_dir.is_dir():
            continue
        sham = root / "dscl_depdag_sham" / model_dir.name
        doc[model_dir.name] = summarize_model(model_dir, sham if sham.exists() else None)
    _write(out / "metrics.json", doc)
    (out / "report.md").write_text(_paired_report(doc), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


def _paired_report(doc: dict) -> str:
    lines = ["# Paired closed-loop diagnostic intervals", "", "Retrospective. Oracle corrections are not a deployable mitigation.", ""]
    wanted = {
        "corr_suppression minus aware",
        "corr_inflation minus aware",
        "corr_suppression minus corr_sham_rand",
        "corr_suppression minus corr_sham_signflip",
        "corr_suppression minus corr_sham_anti",
        "corr_both minus aware",
        "corr_suppression minus blind",
        "aware minus blind",
    }
    for model, rec in doc.items():
        lines.append(f"## {model}")
        lines.append("")
        lines.append("| Contrast | Steps | Fails | Fallback events |")
        lines.append("|---|---|---|---|")
        by = {}
        for row in rec["contrasts"]:
            if row["contrast"] in wanted and row["field"] in ("steps_used", "n_fails", "n_all_rejected_fallback"):
                by.setdefault(row["contrast"], {})[row["field"]] = row
        for contrast, fields in by.items():
            def cell(field):
                row = fields.get(field) or {}
                if row.get("estimate") is None:
                    return "NA"
                return f"{row['estimate']:.3f} [{row['lo']:.3f}, {row['hi']:.3f}] (n={row['n_pairs']})"
            lines.append(f"| {contrast} | {cell('steps_used')} | {cell('n_fails')} | {cell('n_all_rejected_fallback')} |")
        lines.append("")
    return "\n".join(lines)


def cmd_outcome_analyze(args) -> int:
    from wf.research.local_sem.outcome_analyze import confirmatory_contrast, coverage
    cov = coverage(Path(args.items), Path(args.scores), args.model, "confirmatory")
    doc = confirmatory_contrast(Path(args.items), Path(args.scores), args.model)
    doc["coverage"] = cov
    out = Path(args.out)
    _write(out / "metrics.json", doc)
    print(json.dumps({"complete": cov["complete"], "missing": cov["missing"], "computed": doc["computed"]}))
    return 0 if cov["complete"] else 3


def cmd_generate(args) -> int:
    from wf.research.local_sem.generate import generate
    items = [json.loads(ln) for ln in Path(args.items).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.exclude_games:
        banned = set(Path(args.exclude_games).read_text().split())
        overlap = sorted({item.get("game_id") for item in items} & banned)
        if overlap:
            print(f"refusing: {len(overlap)} game ids were already used", file=sys.stderr)
            return 2
    doc = generate(items, Path(args.out), args.model, mock=args.mock, limit=args.limit)
    print(json.dumps(doc))
    return 0 if doc.get("started") else 2


def cmd_analyze_gen(args) -> int:
    from wf.research.local_sem.generate import analyze_generations
    doc = analyze_generations(Path(args.gens))
    _write(Path(args.out) / "metrics.json", doc)
    print(json.dumps({"n": doc["n"], "cells": len(doc["cells"])}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper A local semantic studies")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("outcome-gap")
    p.add_argument("--items", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="qwen3.5-9b")
    p.add_argument("--partition", default="confirmatory")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--bridge", default="", help="JSON from a passing bridge comparison; required with --execute")
    p.set_defaults(func=cmd_outcome_gap)

    p = sub.add_parser("bridge")
    p.add_argument("--reference", required=True)
    p.add_argument("--new", required=True)
    p.set_defaults(func=cmd_bridge)

    p = sub.add_parser("semantic-cpu")
    p.add_argument("--pa67", required=True)
    p.add_argument("--par", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_semantic_cpu)

    p = sub.add_parser("prospective")
    p.add_argument("--items", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="qwen3.5-9b")
    p.add_argument("--partition", default="qual")
    p.set_defaults(func=cmd_prospective)

    p = sub.add_parser("build")
    p.add_argument("--partition", choices=("development", "confirmatory"), required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("smoke")
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("action")
    p.add_argument("--pa67", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_action)

    p = sub.add_parser("paired")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_paired)

    p = sub.add_parser("outcome-analyze")
    p.add_argument("--items", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="qwen3.5-9b")
    p.set_defaults(func=cmd_outcome_analyze)

    p = sub.add_parser("generate")
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--exclude-games", default="")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("analyze-generations")
    p.add_argument("--gens", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_analyze_gen)

    p = sub.add_parser("cpu")
    p.add_argument("--pa67", required=True)
    p.add_argument("--par", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--outcome-scores", required=True)
    p.add_argument("--qual-scores", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="qwen3.5-9b")
    p.set_defaults(func=cmd_cpu)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
