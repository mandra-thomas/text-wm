"""Run audited baseline metrics and nonsealed precision checks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from diagnostics import auc_uncertainty, bootstrap, crossfit, cutoff, curves, grouped_weights, operating, within

MODELS = ("qwen3-8b", "llama3.1-8b")
EXP3 = ("qwen3-8b", "qwen3.5-9b", "mistral-7b-v0.3", "gemma4-31b-it")
GIT_PIN = "0c1cff3c"
FILES = {}
GATES = []
CHECKS = []


def source_name(path):
    if isinstance(path, Path):
        return str(path.relative_to(archive_root))
    return str(path)


def read(p):
    raw = p.read_bytes()
    FILES[source_name(p)] = hashlib.sha256(raw).hexdigest()
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


def unique(rows, fields):
    out = {}
    for r in rows:
        k = tuple(r[f] for f in fields)
        if k in out:
            raise ValueError(f"duplicate key {k}")
        out[k] = r
    return out


def gate(study, model, readout, split, name, kind, measure, threshold, relation, n,
         original, source, affects, numerator=None, timing="baseline", value=None):
    status = {"pass": True, "fail": False}
    reproduced = None if measure is None else {
        "<": measure < threshold, ">": measure > threshold, ">=": measure >= threshold, "<=": measure <= threshold,
        "==": measure == threshold}[relation]
    row = dict(study=study, model=model, readout=readout, split=split, gate=name,
               environment="ALFWorld", gate_type=kind, metric=measure, threshold=threshold,
               predicate=relation, n=n, frozen_status=original, source=source_name(source),
               affects=affects, numerator=numerator, timing=timing,
               margin=None if measure is None else (threshold-measure if relation in ("<", "<=", "==") else measure-threshold),
               retrospective_status="diagnostic only",
               independently_validated_status="not established",
               reproduction=value or ("recomputed" if measure is not None else "artifact-only"))
    if measure is not None and original in status and reproduced != status[original]:
        row["discrepancy"] = True
    GATES.append(row)


def check(name, actual, expected, tol=1e-12):
    same = (abs(actual - expected) <= tol if isinstance(actual, float) else actual == expected)
    CHECKS.append(dict(name=name, actual=actual, expected=expected, matches=bool(same)))


def vectors(rows):
    y, score, game, menu, verb = map(np.asarray, zip(*rows))
    return y.astype(int).astype(bool), score.astype(float), game, menu, verb


def verb_group(action):
    return "go to" if action.startswith("go to ") else action.split()[0]


def baseline(rows, deep=False):
    y, score, game, menu, verb = vectors(rows)
    result = dict(rows=len(y), working=int(y.sum()), failing=int((~y).sum()),
                  games=len(set(game)), prevalence=float(y.mean()),
                  raw_score_range=[float(score.min()), float(score.max())], pooled=curves(y, score),
                  equal_game_weighting=curves(y, score, grouped_weights(game)),
                  within_menu=within(y, score, menu), zero=operating(y, score > 0))
    result["auc_cluster"] = auc_uncertainty(y, score, game, draws=10000 if deep else 2000)
    result["by_verb"] = {}
    for v in sorted(set(verb)):
        ix = verb == v
        result["by_verb"][v] = {"working": int(y[ix].sum()), "failing": int((~y[ix]).sum()),
                                "games": len(set(game[ix])),
                                "auc": curves(y[ix], score[ix])["auc"] if len(set(y[ix])) == 2 else None}
    result["affine"] = {"auc": curves(y, 2*score+10)["auc"], "zero": operating(y, 2*score+10 > 0)}
    if deep:
        result["crossfit"], accepted = crossfit(y, score, game, verb)
        metrics = {}
        for k, a in {"zero": score > 0, **accepted}.items():
            for metric, pop in (("TPR", y), ("FPR", ~y)):
                metrics[f"{k}:{metric}"] = (pop, a)
                if k != "zero":
                    metrics[f"{k}-zero:{metric}"] = (pop, a.astype(int) - (score > 0))
        result["conditional_cluster_intervals"] = bootstrap(y, game, metrics, 10000)
        result["auc_sensitivity"] = {str(t): bool(result["pooled"]["auc"] >= t)
                                     for t in (.6, .65, .7, .75, .8, .85, .9)}
    return result


def option_c(archive):
    study = archive / "text-wm-fix40/runs"
    metric_path = study / "optionc_step0_analysis/metrics.json"
    frozen = read(metric_path)["models"]
    index = {}
    for i in range(3):
        path = archive / f"text-wm-fix17/runs/rq12_transitions_s{i}/transitions.jsonl"
        loaded = {k: row for k, row in unique(read(path), ("id",)).items() if row["state_idx"] == 0}
        if index.keys() & loaded.keys():
            raise ValueError("repeated Option C transition ID across shards")
        index.update(loaded)
    result = {}
    for model in MODELS:
        source = study / f"optionc_step0_{model}/scoring.jsonl"
        scores = unique(read(source), ("readout","arm","transition_id"))
        result[model] = {}
        for readout in ("obs", "yn"):
            rows = {}
            for (r, arm, tid), s in scores.items():
                if r != readout:
                    continue
                t = index[(tid,)]
                assert (t["game_id"], t["action"]) == (s["game_id"], s["action"])
                y = t["true_obs"].strip() != "Nothing happens."
                rows.setdefault(arm, {})[tid] = (int(y), s["L"], t["game_id"], t["game_id"],
                                                 t["action_type"] or verb_group(t["action"]))
            b = baseline(list(rows["blind"].values()), deep=True)
            result[model][readout] = b
            b["arm_coverage"] = {a: len(x) for a, x in rows.items()}
            b["paired_fixed_zero"] = {}
            for a in ("neutral", "aware", "swapped"):
                joint = sorted(rows["blind"].keys() & rows[a].keys())
                y, blind, game, _, _ = vectors([rows["blind"][k] for k in joint])
                seen = vectors([rows[a][k] for k in joint])[1]
                delta = (seen > 0).astype(int) - (blind > 0)
                b["paired_fixed_zero"][a] = {"rows": len(joint),
                    "delta_fpr": float(delta[~y].mean()), "delta_tpr": float(delta[y].mean()),
                    "cluster": bootstrap(y, game, {"delta_fpr": (~y, delta), "delta_tpr": (y, delta)}, 2000)}
            f = frozen[model]["blind_competence"][readout]
            for key, name, observed, lim, op, n, num in (
                ("auc", "pooled AUROC", b["pooled"]["auc"], .70, ">=", b["rows"], None),
                ("yes_failures", "zero-cutoff failure acceptance", b["zero"]["fpr"], .95, "<=", b["failing"], b["zero"]["accepted_failure"]),
                ("yes_successes", "zero-cutoff success acceptance", b["zero"]["tpr"], .05, ">=", b["working"], b["zero"]["accepted_success"])):
                check(f"Option C {model} {readout} {key}", observed, f[key])
                gate("Option C", model, readout, "step 0 omission", name, "baseline discrimination / calibration",
                     observed, lim, op, n, "pass" if f["checks"][key] else "fail", source,
                     "readout-specific collapse interpretation", num)
    return result


def exp3_frozen_q2_q4(pairs):
    y, score, game, menu, _ = vectors(pairs)
    fold = np.array([int(hashlib.sha256(f"qcv|{g}".encode()).hexdigest()[:8], 16) % 2 for g in game])
    decisions = {}
    for alpha in (.1, .2):
        tau = np.array([cutoff(score[(fold != j) & ~y], alpha) for j in range(2)])
        decisions[alpha] = score > tau[fold]
    policies = []
    for m in dict.fromkeys(menu):
        ix = np.flatnonzero(menu == m)
        pred = [ix[0], ix[np.argmax(score[ix])]]
        for accepted in decisions.values():
            choice = ix[accepted[ix]]
            pred.append(choice[0] if len(choice) else ix[0])
        policies.append(~y[pred])
    fail = np.mean(policies, axis=0)
    gain = float(fail[0] - min(fail[1:]))
    ws = within(y, score, menu)["auc"]
    multi = np.unique(menu, return_counts=True)[1] >= 2
    return {"q2": operating(y, decisions[.2]), "q4_gain": gain,
            "q4_pass": bool(multi.mean() < .15 or gain >= .01 or (gain >= 0 and (ws or 0) >= .60)),
            "n_menus": len(policies), "within": ws}


def exp3(repo, archive):
    root = archive / "research_2026-12/EXP3"
    data_path = "data/ds_pa/withlist_fresh_v1.jsonl.gz"
    raw = subprocess.check_output(["git", "-C", str(repo), "show", f"{GIT_PIN}:{data_path}"])
    FILES[f"git:{GIT_PIN}:{data_path}"] = hashlib.sha256(raw).hexdigest()
    items = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    dev = {(s["state_id"], c["action"]): (s, c) for s in items if s["partition"] == "dev" for c in s["cands"]}
    result = {}
    published = read(root / "analysis/main_addendum_gemma/metrics.json")
    for model in EXP3:
        run = root / "runs/main" / model
        gen_path = run / f"gen_{model}_shard00.jsonl"
        gen = read(gen_path)
        violations = sum(r["first_id"] != r["argmax_id"] and r["top2_gap"] >= .001 for r in gen)
        b = result[model] = {"generation_checks": len(gen), "violations": violations,
                             "published_verdict": published["models"][model]["decision"],
                             "published_keys": sorted(published["models"][model])}
        gate("EXP3", model, "first token", "development generation", "G0 cached/uncached: violations",
             "engineering integrity", violations, 0, "==", len(gen), "fail" if model == "qwen3-8b" else "pass",
             gen_path, "all primary forecasts", violations, timing="includes intervention-conditioned checks")
        if model == "qwen3-8b":
            check("Qwen3-8B EXP3 early stop", [violations, len(gen)], [1, 1180])
            continue
        gatepath = run / f"gates_{model}.json"
        released = read(gatepath)
        score_path = run / f"scores_{model}_s1dev_shard00.jsonl"
        rows = unique(read(score_path), ("state_id", "action"))
        assert rows.keys() == dev.keys()
        for r in rows.values():
            assert r["cond"] == "blind" and r["partition"] == "dev"
        b["by_readout"] = {}
        for readout in ("L_F", "L_YN", "L_full"):
            pairs = [(int(c["works"]), rows[k][readout], s["game_id"], k[0], verb_group(k[1]))
                     for k, (s, c) in dev.items()]
            b["by_readout"][readout] = baseline(pairs, deep=readout == "L_F")
            nb = [x for x in pairs if x[4] != "go to"]
            y, score, game, menu, verb = vectors(nb)
            non_go = curves(y, score)["auc"]
            choices = released["g1"] if readout == "L_F" else released["readout_qualified"][readout]
            for q, v, cut, n in (("Q1", b["by_readout"][readout]["pooled"]["auc"], .65, len(pairs)),
                                 ("Q1_verb", non_go, .60, len(nb))):
                gate("EXP3", model, readout, "development omission", "G1 "+q,
                     "baseline discrimination / calibration", v, cut, ">=", n,
                     "pass" if choices[q] else "fail", score_path, "qualification")
                raw_key = "auroc" if q == "Q1" else "auroc_nongo"
                if raw_key in choices:
                    check(f"EXP3 {model} {q}", round(v, 4), choices[raw_key])
            fr = exp3_frozen_q2_q4(pairs)
            b["by_readout"][readout]["frozen_q2_q4"] = fr
            if "oof_tpr20" in choices:
                check(f"EXP3 {model} frozen TPR at target FPR .20",
                      round(fr["q2"]["tpr"], 4), choices["oof_tpr20"])
            gate("EXP3", model, readout, "development omission", "G1 Q2",
                 "baseline discrimination / calibration", fr["q2"]["tpr"], .30, ">=",
                 sum(x[0] for x in pairs), "pass" if choices["Q2"] else "fail",
                 score_path, "qualification", fr["q2"]["accepted_success"])
            if "Q4" in choices:
                check(f"EXP3 {model} Q4", fr["q4_pass"], choices["Q4"])
                gate("EXP3", model, readout, "development omission", "G1 Q4 composite",
                     "policy benefit", float(fr["q4_pass"]), 1, "==", fr["n_menus"],
                     "pass" if choices["Q4"] else "fail", score_path, "qualification")
        for cond, fields in released["g2"].items():
            for k in ("off_ok", "c3_ok", "c4_ok"):
                if k not in fields:
                    continue
                if model == "mistral-7b-v0.3" and cond == "aware" and k == "c3_ok":
                    token = released["g0"]["tokens"]["nothing_id"]
                    subset = [r for r in gen if r["cond"] == cond]
                    count = sum(r["first_id"] == token for r in subset)
                    b["aware_nothing_starts"] = {"n": len(subset), "numerator": count}
                    check("Mistral EXP3 published empty C3 denominator", [count, len(subset)], [0, 300])
                gate("EXP3", model, "L_F", cond, f"G2 {k}", "semantic readout validity",
                     None, None, ">=", fields["n"], "pass" if fields[k] else "fail", gatepath,
                     "forecast interpretation", timing="baseline" if cond == "blind" else "post-treatment")
    return result


def precision(archive):
    root = archive / "research_2026-12/EXP3"
    out = {}
    for model in EXP3[:-1]:
        sub = "gcdiag_precision2/mistral" if model.startswith("mistral") else "gcdiag_precision"
        d = read(root / sub / f"precision_{model}.json")
        run = root / "runs/main" / model / f"gen_{model}_shard00.jsonl"
        gen = read(run)
        result = out[model] = {"model_revision": d["env"]["loading_info"]["commit_hash"],
                               "hardware": d["env"]["gpu"], "cells": {}}
        for i, r in d["rows"].items():
            assert (r["L"] + 3 + 63) // 64 * 64 == r["P"]
            cond = gen[int(i)]["cond"]
            for sample, admit in [("diagnostic panel", True), ("random sample", r["in_random"])]:
                if not admit:
                    continue
                key = (sample, cond, str(r["crosses"]))
                result["cells"].setdefault("|".join(key), []).append(r)
        for key, rows in result["cells"].items():
            vals = {}
            for mode in ("bf16_asrun", "bf16_padded", "fp32"):
                q = [r[mode] for r in rows if mode in r and "delta_contested" in r[mode]]
                if q:
                    lf = np.array([r["LF_score"] - r["LF_gen"] for r in q])
                    vals[mode] = {"n": len(q), "mean_signed_path_delta": float(lf.mean()),
                                  "max_abs_path_delta": float(abs(lf).max()),
                                  "p90_abs": float(np.quantile(abs(lf), .9)),
                                  "argmax_violations": sum(r["violation"] for r in q)}
            deltas = [r["fp32"]["bf16_minus_fp32_LF_score"] for r in rows
                      if "fp32" in r and "bf16_minus_fp32_LF_score" in r["fp32"]]
            vals["bf16_minus_fp32"] = ({"n": len(deltas), "mean_signed": float(np.mean(deltas)),
                                       "max_abs": float(np.max(np.abs(deltas)))} if deltas else None)
            result["cells"][key] = vals
        v = [r for r in d["rows"].values() if r["in_viol"]]
        result["asrun_violation_rows"] = [{k: r[k] for k in ("L", "crosses", "bf16_asrun", "bf16_padded", "fp32")
                                          if k in r} for r in v]
    return out


def qfl(repo):
    commit = "d3703a681cdc5ad2318e7688e35b54713ac9ee8f"
    base = "notes/research/paperA_cpu/QFL_development_analysis_2026-12-24"

    def released(name):
        key = f"{commit}:{base}/{name}"
        raw = subprocess.check_output(["git", "-C", str(repo), "show", key])
        FILES[f"git:{key}"] = hashlib.sha256(raw).hexdigest()
        return raw

    episodes = "runs/qfl_dev/qwen3.5-9b/episodes_shard0.jsonl"
    source = f"git:{commit}:{base}/{episodes}"
    rows = [json.loads(line) for line in released(episodes).splitlines()]
    by_key = unique(rows, ("arm", "game_id"))
    games = sorted({r["game_id"] for r in rows})
    frozen = json.loads(released("metrics.json"))["detail"]
    result = {}
    for arm, readout in (("out_blind", "outcome"), ("yn_blind", "yesno")):
        v = [by_key[(arm, g)] for g in games]
        delta = np.array([by_key[(arm, g)]["steps_used"] - by_key[("none", g)]["steps_used"]
                          for g in games])
        assert len(v) == 60
        ci = np.quantile(delta[np.random.default_rng(31221003).integers(0, 60, (2000,60))].mean(axis=1),
                         [.025, .975])
        orig = frozen["G2_dev"][readout]["blind_minus_none"]
        check(f"QFL {arm} benefit", round(float(delta.mean()), 4), orig["mean"])
        check(f"QFL {arm} bootstrap endpoints", [round(float(x), 4) for x in ci], orig["ci95"])
        gate("QFL", "qwen3.5-9b", readout, "development omission", "G2 blind utility",
             "policy benefit", float(ci[1]), 0, "<", len(v), "pass", source, "development admission only")
        GATES[-1]["environment"] = "TextCraft"
        den = sum(r["n_decision_steps"] for r in v)
        fields = [("n_mixed_steps", .2), ("n_premature_goal_proposed", .1), ("n_useful_prereq_proposed", .2)]
        result[readout] = {"delta": float(delta.mean()), "ci95": ci.tolist(), "n_games": len(games),
                           "steps": den, "exposure": {}}
        for k, lim in fields:
            n = sum(r[k] for r in v)
            result[readout]["exposure"][k] = n / den
            gate("QFL", "qwen3.5-9b", readout, "development omission", "G3 "+k,
                 "policy exposure", n / den, lim, ">=", den, "pass", source, "development admission only", n)
            GATES[-1]["environment"] = "TextCraft"
    return result


def main():
    global archive_root
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    archive_root = a.archive
    a.out.mkdir(parents=True, exist_ok=True)
    metrics = {"option_c": option_c(a.archive), "exp3": exp3(a.repo, a.archive),
               "precision": precision(a.archive), "qfl": qfl(a.repo)}
    for name, data in (("metrics", metrics), ("gate_ledger", GATES), ("frozen_checks", CHECKS),
                       ("source_manifest", FILES)):
        (a.out / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    mismatches = [r for r in CHECKS if not r["matches"]]
    print(f"{len(GATES)} gate rows, {len(CHECKS)} frozen checks, {len(mismatches)} discrepancies")
    for row in mismatches:
        print(row)
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
