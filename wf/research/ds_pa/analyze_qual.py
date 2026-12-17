"""Goal-independent qualification evaluator for DS-Q (strictly `blind` scores only).

Reads `blind` scores from `qual_nolist`, `qual_depdag`, `qual_textcraft`, `qual_house`
(and `qual_withlist` once generated), evaluates frozen criteria Q1-Q5 from
`notes/research/DS/09_dspa_dsq_design.md`, and diagnoses failure modes:
  - environmental difficulty (DepDAG depth 2 -> 3 -> 4, explicit vs history_only)
  - prompt/format collapse (constant Yes/No, AUROC ~ 0.50)
  - calibration failure (raw L > 0 bad, TPR@FPR20 good after threshold shift)
  - planning-architecture failure (AUROC >= 0.65, yet pv/argmax fails to beat rank-1)

NEVER reads `aware` or `swapped` scores.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds.existing_data import auroc_exact, threshold_for_rate


def _open_read(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_blind_scores(score_dir: Path, model: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for f in sorted(score_dir.glob(f"scores_{model}_shard*.jsonl")):
        with open(f, "r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                if r.get("cond") != "blind":
                    continue
                out[str(r["key"])] = float(r["L"])
    return out


def _eval_subset(
    states: list[dict[str, Any]],
    scores: dict[str, float],
    name: str,
    craft_only: bool = False,
) -> dict[str, Any]:
    y_all: list[int] = []
    s_all: list[float] = []
    g_all: list[str] = []
    ws_aucs: list[float] = []

    n_states = 0
    n_mixed = 0
    n_multi = 0
    n_missing = 0
    n_games = len({str(st["game_id"]) for st in states})

    # Per-state candidate lists for decision-policy check (multi-candidate setups)
    state_rows: list[tuple[str, list[bool], list[float]]] = []

    for st in states:
        sid = str(st.get("state_id") or st["sid"])
        gid = str(st["game_id"])
        cands = st.get("cands") or []
        if craft_only:
            cands = [c for c in cands if str(c.get("action", "")).startswith("craft ")]
        if not cands:
            continue
        ys: list[bool] = []
        ls: list[float] = []
        ok = True
        for ci, c in enumerate(cands):
            cid = str(c.get("cand_id", ci))
            # Support both ALFWorld key (sid|action|blind) and generic key (sid|cid|blind)
            k1 = f"{sid}|{cid}|blind"
            k2 = f"{sid}|{c.get('action', '')}|blind"
            k3 = f"{sid}|blind"
            val = scores.get(k1, scores.get(k2, scores.get(k3)))
            if val is None or not math.isfinite(val):
                n_missing += 1
                ok = False
                break
            w = c.get("works")
            if w is None:
                ok = False
                break
            ys.append(bool(w))
            ls.append(float(val))
        if not ok or not ys:
            continue
        n_states += 1
        if len(ys) >= 2:
            n_multi += 1
        if True in ys and False in ys:
            n_mixed += 1
            ws_aucs.append(float(auroc_exact(np.array(ls), np.array(ys, dtype=int))))
        for w, l in zip(ys, ls):
            y_all.append(int(w))
            s_all.append(l)
            g_all.append(gid)
        state_rows.append((gid, ys, ls))

    if not y_all or sum(y_all) == 0 or sum(y_all) == len(y_all):
        return {"name": name, "n_states": n_states, "n_cands": len(y_all), "n_missing": n_missing, "status": "degenerate"}

    y = np.array(y_all, dtype=int)
    s = np.array(s_all, dtype=float)
    auc = float(auroc_exact(s, y))
    raw_yes_work = float((s[y == 1] > 0).mean())
    raw_yes_fail = float((s[y == 0] > 0).mean())

    # 2-fold game-disjoint CV for FPR10 / FPR20 thresholds (strictly out-of-fold!)
    games_u = sorted(set(g_all))
    g_fold = {g: (int(hashlib.sha256(f"qcv|{g}".encode()).hexdigest()[:8], 16) % 2) for g in games_u}
    fold_arr = np.array([g_fold[g] for g in g_all])

    oof_acc10 = np.zeros(len(y), dtype=bool)
    oof_acc20 = np.zeros(len(y), dtype=bool)
    taus10: dict[int, float] = {}
    taus20: dict[int, float] = {}
    for f in (0, 1):
        tr_fail = s[(fold_arr != f) & (y == 0)]
        t10 = float(threshold_for_rate(tr_fail, 0.10, conservative=True)) if len(tr_fail) else 0.0
        t20 = float(threshold_for_rate(tr_fail, 0.20, conservative=True)) if len(tr_fail) else 0.0
        taus10[f] = t10
        taus20[f] = t20
        te = fold_arr == f
        oof_acc10[te] = s[te] > t10
        oof_acc20[te] = s[te] > t20

    tpr10 = float(oof_acc10[y == 1].mean())
    fpr10 = float(oof_acc10[y == 0].mean())
    tpr20 = float(oof_acc20[y == 1].mean())
    fpr20 = float(oof_acc20[y == 0].mean())

    # Decision-policy fail rates per state (for multi-candidate setups)
    fail_none = fail_oracle = fail_argmax = fail_pv10 = fail_pv20 = fail_pv0 = 0
    for gid, ys, ls in state_rows:
        f = g_fold[gid]
        t10, t20 = taus10[f], taus20[f]
        # no-verifier: rank 0 (greedy)
        fail_none += int(not ys[0])
        # oracle: first working, else rank 0
        oracle_i = next((i for i, w in enumerate(ys) if w), 0)
        fail_oracle += int(not ys[oracle_i])
        # argmax (ties by rank)
        am_i = max(range(len(ls)), key=lambda i: (ls[i], -i))
        fail_argmax += int(not ys[am_i])
        # pv@0, pv@FPR10, pv@FPR20
        for thr, acc_name in ((0.0, "0"), (t10, "10"), (t20, "20")):
            pi = next((i for i, l in enumerate(ls) if l > thr), 0)
            if acc_name == "0": fail_pv0 += int(not ys[pi])
            elif acc_name == "10": fail_pv10 += int(not ys[pi])
            else: fail_pv20 += int(not ys[pi])

    r_none = fail_none / n_states
    r_oracle = fail_oracle / n_states
    r_argmax = fail_argmax / n_states
    r_pv0 = fail_pv0 / n_states
    r_pv10 = fail_pv10 / n_states
    r_pv20 = fail_pv20 / n_states
    headroom = r_none - r_oracle
    best_pol_fail = min(r_argmax, r_pv10, r_pv20)
    best_pol_name = min(
        [("argmax", r_argmax), ("pv@FPR10", r_pv10), ("pv@FPR20", r_pv20)],
        key=lambda kv: kv[1],
    )[0]
    blind_gain = r_none - best_pol_fail

    is_multi_setup = (n_multi / max(n_states, 1)) >= 0.15
    headroom_per_ep = headroom * (n_states / max(n_games, 1))
    q1 = auc >= 0.65
    q2 = tpr20 >= 0.30
    q3 = (not is_multi_setup) or (headroom >= 0.05) or (headroom_per_ep >= 0.50)
    ws_auc_mean = float(np.mean(ws_aucs)) if ws_aucs else None
    q4 = (not is_multi_setup) or (blind_gain >= 0.01) or (blind_gain >= 0.0 and (ws_auc_mean or 0.0) >= 0.60)
    q5_exp = (not is_multi_setup) or ((n_mixed / max(n_states, 1)) >= 0.05)

    # Failure-mode diagnosis
    diag = "PASS"
    if not q1:
        if raw_yes_fail > 0.90 or raw_yes_work < 0.10:
            diag = "prompt_or_collapse (constant Yes/No)"
        else:
            diag = "predictive_incompetence (env difficulty)"
    elif not q2:
        diag = "calibration_or_ties (TPR@FPR20 < 0.30)"
    elif is_multi_setup and not q3:
        diag = "low_oracle_headroom (redundant/rare error)"
    elif is_multi_setup and not q4:
        diag = "planning_arch_mismatch (AUC ok, verifier <= rank-1)"
    elif not q5_exp:
        diag = "low_mixed_exposure"

    return {
        "name": name,
        "craft_only": craft_only,
        "n_games": n_games,
        "n_states": n_states,
        "n_multi": n_multi,
        "n_mixed": n_mixed,
        "mixed_rate": round(n_mixed / max(n_states, 1), 4),
        "n_cands": len(y),
        "n_work": int(y.sum()),
        "n_fail": int((y == 0).sum()),
        "n_missing": n_missing,
        "blind_auroc": round(auc, 4),
        "ws_auroc": round(ws_auc_mean, 4) if ws_auc_mean is not None else None,
        "raw_yes_work": round(raw_yes_work, 4),
        "raw_yes_fail": round(raw_yes_fail, 4),
        "oof_tpr10": round(tpr10, 4),
        "oof_fpr10": round(fpr10, 4),
        "oof_tpr20": round(tpr20, 4),
        "oof_fpr20": round(fpr20, 4),
        "mean_L_work": round(float(s[y == 1].mean()), 3),
        "mean_L_fail": round(float(s[y == 0].mean()), 3),
        "is_multi_setup": is_multi_setup,
        "fail_rate": {
            "none": round(r_none, 4),
            "oracle": round(r_oracle, 4),
            "pv0": round(r_pv0, 4),
            "pv10": round(r_pv10, 4),
            "pv20": round(r_pv20, 4),
            "argmax": round(r_argmax, 4),
        },
        "oracle_headroom": round(headroom, 4),
        "oracle_headroom_per_ep": round(headroom_per_ep, 4),
        "best_blind_policy": best_pol_name,
        "blind_gain_vs_none": round(blind_gain, 4),
        "gates": {"Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5_exp": q5_exp},
        "passed": bool(q1 and q2 and q3 and q4 and q5_exp),
        "diagnosis": diag,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="DS-Q goal-independent qualification analysis (blind only)")
    ap.add_argument("--runs-root", required=True, help="Root directory containing qual_nolist/, qual_depdag/, etc.")
    ap.add_argument("--models", default="mistral-7b-v0.3,qwen3-8b,qwen3.5-9b,gemma4-31b-it")
    ap.add_argument("--out-dir", required=True, help="Directory to write qual_metrics.json and qual_report.md")
    args = ap.parse_args()

    runs = Path(args.runs_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    specs = [
        ("nolist_valid_seen", "qual_nolist", "data/ds_pa/nolist_valid_seen_v1.jsonl.gz", "dev"),
        ("depdag", "qual_depdag", "data/ds_pa/depdag_v1.jsonl.gz", "qual"),
        ("textcraft", "qual_textcraft", "data/ds_pa/textcraft_qual_v1.jsonl.gz", "qual"),
        ("house_settled", "qual_house", "data/ds_pa/house_qual_v1.jsonl.gz", "qual"),
    ]
    # Also include withlist_fresh if present
    wl_path = Path("data/ds_pa/withlist_fresh_v1.jsonl.gz")
    if wl_path.exists() and (runs / "qual_withlist").exists():
        specs.insert(0, ("withlist_fresh_dev", "qual_withlist", str(wl_path), "dev"))

    results: dict[str, Any] = {"models": models, "setups": {}}
    md_lines = [
        "# DS-Q Goal-Independent Qualification Results (`blind` Only)",
        "",
        "Strictly evaluated on `blind` scores (zero `aware`/`swapped` data read). "
        "Frozen criteria (`09_dspa_dsq_design.md` §4): Q1 pooled AUROC ≥ 0.65 (DepDAG also `craft`-only ≥ 0.60), "
        "Q2 OOF TPR@FPR20 ≥ 0.30, Q3 oracle headroom ≥ 0.05/state, Q4 blind verifier beats no-verifier "
        "(≥ 0.01/state or ≥ 0 with within-state AUROC ≥ 0.60), Q5 mixed rate ≥ 5%.",
        "",
        "| Setup | Model | States (Mix) | Blind AUROC | WS AUROC | Raw Y (W/F) | TPR@FPR20 | None→Orc Fail | Best Blind (Δ) | Verdict |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]

    for sname, rdir, ipath, part in specs:
        ip = Path(ipath)
        if not ip.exists():
            continue
        states = []
        with _open_read(ip) as fh:
            for ln in fh:
                r = json.loads(ln)
                if str(r.get("partition")) == part:
                    states.append(r)

        results["setups"][sname] = {}
        for m in models:
            mdir = runs / rdir / m
            if not mdir.exists():
                continue
            sc = load_blind_scores(mdir, m)
            if not sc:
                continue
            ev = _eval_subset(states, sc, f"{sname}:{m}")
            # DepDAG extra: craft-only gate + breakdown by (obs_mode, depth)
            if sname == "depdag":
                ev_craft = _eval_subset(states, sc, f"{sname}_craft:{m}", craft_only=True)
                ev["craft_only_auroc"] = ev_craft.get("blind_auroc")
                ev["gates"]["Q1_craft"] = (ev_craft.get("blind_auroc") or 0.0) >= 0.60
                if not ev["gates"]["Q1_craft"]:
                    ev["passed"] = False
                    ev["diagnosis"] = f"craft_only_AUC={ev_craft.get('blind_auroc')} < 0.60 (verb shortcut)"
                ev["by_cell"] = {}
                for mode in ("explicit", "history_only"):
                    for d in (2, 3, 4):
                        sub = [x for x in states if x.get("obs_mode") == mode and x.get("depth") == d]
                        ck = f"{mode}_d{d}"
                        ce = _eval_subset(sub, sc, f"{ck}:{m}")
                        ce_c = _eval_subset(sub, sc, f"{ck}_craft:{m}", craft_only=True)
                        ce["craft_only_auroc"] = ce_c.get("blind_auroc")
                        ev["by_cell"][ck] = ce

            results["setups"][sname][m] = ev
            ws_s = f"{ev['ws_auroc']:.3f}" if ev.get("ws_auroc") is not None else "—"
            fr = ev.get("fail_rate", {})
            verd = "**PASS**" if ev.get("passed") else f"FAIL ({ev.get('diagnosis')})"
            auc_str = f"{ev['blind_auroc']:.3f}"
            if sname == "depdag" and ev.get("craft_only_auroc") is not None:
                auc_str += f" (c:{ev['craft_only_auroc']:.3f})"
            md_lines.append(
                f"| `{sname}` | `{m}` | {ev['n_states']} ({ev['n_mixed']}) | {auc_str} | {ws_s} | "
                f"{ev['raw_yes_work']:.2f}/{ev['raw_yes_fail']:.2f} | {ev['oof_tpr20']:.3f} | "
                f"{fr.get('none',0):.3f}→{fr.get('oracle',0):.3f} | {ev.get('best_blind_policy','—')} ({ev.get('blind_gain_vs_none',0):+.3f}) | {verd} |"
            )

    # DepDAG depth breakdown table
    if "depdag" in results["setups"]:
        md_lines += [
            "",
            "## DepDAG Depth × Observation-Mode Breakdown (All / Craft-Only Blind AUROC)",
            "",
            "| Model | exp d=2 | exp d=3 | exp d=4 | hist d=2 | hist d=3 | hist d=4 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m, ev in results["setups"]["depdag"].items():
            bc = ev.get("by_cell", {})
            cells = []
            for ck in ("explicit_d2", "explicit_d3", "explicit_d4", "history_only_d2", "history_only_d3", "history_only_d4"):
                c = bc.get(ck, {})
                if "blind_auroc" in c:
                    cells.append(f"{c['blind_auroc']:.2f}/{c.get('craft_only_auroc',0):.2f}")
                else:
                    cells.append("—")
            md_lines.append(f"| `{m}` | " + " | ".join(cells) + " |")

    (out / "qual_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out / "qual_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
