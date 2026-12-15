"""PAR analysis (design note, section 5). CPU only.

    python -m wf.research.par.analysis --root ROOT --plan PLAN [--out DIR]

Per model (never pooled) and per cell and readout, on the evaluation failures (the first n of the frozen order):
the item effect is the aligned-minus-swapped log-odds, with the two lifts against the neutral line beside it,

    delta_i = L_i(aligned) - L_i(swapped),  lift+_i = L_i(aligned) - L_i(neutral),  lift-_i = L_i(swapped) - L_i(neutral).

A readout's contrast is read only where the model's gate (ROOT/gates/<model>.json, written before any evaluation score)
says that cell and readout are competent; elsewhere it is "not assessable" with the reason.

Primary reading (per model, on R1 and R2 separately; revised after review finding 1). Each competent cell-readout:
- "kept": the game-clustered 95% interval of d_z lies above MARGIN_DZ (0.2);
- "below margin": that interval lies below 0.2 (the effect is shown to be smaller than the margin);
- "sign kept, margin not shown": the 95% interval of the mean lies above zero, d_z's interval straddles 0.2;
- "reversed": the Bonferroni-adjusted interval of the mean (alpha 0.05 / k, k = the model's number of competent
  primary cell-readouts) lies below zero;
- "not shown": otherwise (the test did not reject; not evidence of absence).
A readout is judged for format robustness only if the reference cell reads "kept" on it; otherwise it "carries no
effect in the reference format" (a readout result, not a format result). A judged readout reads "robust (every
competent cell above the margin)", "robustness not shown in some cells", "lost in some cells (below the margin)" or
"reverses in some cells", and needs at least two other competent cells. The model's reading is the least favourable of
its judged readouts, or "not assessable" if none is judged. "Robust" is an intersection-union test (every cell must
clear the margin at its own 95% level) and says the effect stays above the margin, not that its size is unchanged.

Secondary (descriptive): nats, probability shift, share of items moved toward success, the lifts, each cell's ratio
to the reference cell's mean and its d_z difference (paired, same items), R1-first, the generated readout (reference
cell; success share aligned minus swapped, read only if the gate passed and the parser audit certified the model), the
reasoning cell against the same items' thinking-off reference cell, the evaluation composition, and the implementation
check of the reference cell against RQ2's stored R1 scores (Qwen3-8B and Llama-3.1-8B).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import tarfile
from pathlib import Path

import numpy as np

from wf.research.par import cells as Cc
from wf.research.par import items as I
from wf.research.par import paths as P
from wf.research.par import stats as S
from wf.research.par.io import file_sha, read_json, read_jsonl, write_atomic
from wf.research.par.plans import N_EVAL, PLANS

MARGIN_DZ = 0.20
MARGIN_GEN = 0.02          # generated readout: success share aligned minus swapped (secondary)
MIN_CELLS = 3
PRIMARY = ("R1", "R2")
READOUTS = ("R1", "R1first", "R2")
RQ2_TAGS = {"qwen3-8b": "qwen3-8b-fewshot", "llama3.1-8b": "llama3.1-8b-fewshot"}
IMPL_RULE = {"median_abs_L_diff_max": 0.25, "relative_effect_diff_max": 0.15}


def L_of(rec: dict, readout: str) -> float:
    if readout == "R2":
        return rec["lp_yes"] - rec["lp_no"]
    if readout == "R1":
        return rec["lp_plus"] - rec["lp_minus"]
    return rec["lp_first_plus"] - rec["lp_first_minus"]


def key_of(line: str, readout: str) -> str:
    return f"{line}|{'yn' if readout == 'R2' else 'obs'}"


def item_table(recs: list[dict], readout: str, ids: list[str]) -> dict[str, tuple[float, float, float]]:
    by = {r["item"]: r["scores"] for r in recs}
    out = {}
    for i in ids:
        s = by.get(i)
        if s is None:
            continue
        out[i] = tuple(L_of(s[key_of(ln, readout)], readout) for ln in Cc.LINES)
    return out


def cell_stats(tab: dict[str, tuple[float, float, float]], games: dict[str, str], k_adj: int) -> dict:
    ids = sorted(tab)
    a = np.array([tab[i][0] for i in ids])
    s = np.array([tab[i][1] for i in ids])
    n = np.array([tab[i][2] for i in ids])
    g = [games[i] for i in ids]
    alphas = (0.05,) + ((0.05 / k_adj,) if k_adj > 1 else ())
    d = S.summary(a - s, g, alphas)
    out = {"effect": d, "lift_aligned": S.summary(a - n, g), "lift_swapped": S.summary(s - n, g),
           "probability_shift": float(np.mean(S.sigmoid(a) - S.sigmoid(s))),
           "mean_L": {"aligned": float(a.mean()), "swapped": float(s.mean()), "neutral": float(n.mean())}}
    return out


CELL_ORDER = ("reversed", "below margin", "not shown", "sign kept, margin not shown", "kept")


def classify_cell(st: dict, k_adj: int) -> str:
    """One competent primary cell-readout (review finding 1: "not shown" means the test did not reject, not absence)."""
    d = st["effect"]
    adj = d.get(f"ci_{0.05 / k_adj:.5f}", d["ci"]) if k_adj > 1 else d["ci"]
    if adj["mean"][1] < 0:
        return "reversed"
    if d["ci"]["d_z"][0] > MARGIN_DZ:
        return "kept"
    if d["ci"]["d_z"][1] < MARGIN_DZ:
        return "below margin"
    if d["ci"]["mean"][0] > 0:
        return "sign kept, margin not shown"
    return "not shown"


READOUT_ORDER = ("reverses in some cells", "lost in some cells (below the margin)", "robustness not shown in some cells",
                 "robust (every competent cell above the margin)")


def readout_reading(cells: dict[str, dict], readout: str) -> dict:
    """Robustness on one primary readout, judged only if the reference cell carries the effect there (review
    finding 1): a readout without the effect in the reference format says nothing about format."""
    ref = cells.get("ref", {}).get(readout, {})
    if ref.get("status") != "read":
        return {"reading": "not assessable (reference cell not competent)"}
    if ref["reading"] != "kept":
        return {"reading": "readout carries no effect in the reference format", "reference": ref["reading"]}
    others = {c: rr[readout]["reading"] for c, rr in cells.items()
              if c != "ref" and rr.get(readout, {}).get("status") == "read"}
    if len(others) < MIN_CELLS - 1:
        return {"reading": "not assessable (fewer than two other competent cells)", "cells": others}
    vals = set(others.values())
    if "reversed" in vals:
        r = READOUT_ORDER[0]
    elif "below margin" in vals:
        r = READOUT_ORDER[1]
    elif vals - {"kept"}:
        r = READOUT_ORDER[2]
    else:
        r = READOUT_ORDER[3]
    return {"reading": r, "cells": others}


def model_reading(cells: dict[str, dict]) -> dict:
    """Per model: each primary readout's reading, and the model's reading = the least favourable among readouts whose
    reference cell carries the effect ("not assessable" if none does)."""
    per = {r: readout_reading(cells, r) for r in PRIMARY}
    judged = [v["reading"] for v in per.values() if v["reading"] in READOUT_ORDER]
    if not judged:
        return {"reading": "not assessable", "per_readout": per}
    return {"reading": min(judged, key=READOUT_ORDER.index), "per_readout": per}


# ----------------------------------------------------------------------------- generated readout

def gen_stats(gens: list[dict], ids: list[str], games: dict[str, str]) -> dict:
    by = {(g["item"], g["line"]): g for g in gens}
    rows = [(by[(i, "aligned")], by[(i, "swapped")], by[(i, "neutral")]) for i in ids
            if all((i, ln) in by for ln in Cc.LINES)]
    rows = [r for r in rows if r[0]["covered"]]
    if len(rows) < 3:
        return {"n": len(rows)}
    sa = np.array([r[0]["cls"] == "success" for r in rows], float)
    ss = np.array([r[1]["cls"] == "success" for r in rows], float)
    sn = np.array([r[2]["cls"] == "success" for r in rows], float)
    g = [games[r[0]["item"]] for r in rows]
    d = S.summary(sa - ss, g)
    other = {ln: float(np.mean([r[j]["cls"] == "other" for r in rows])) for j, ln in enumerate(Cc.LINES)}
    reading = ("kept" if d["ci"]["mean"][0] > MARGIN_GEN else "sign kept, margin not met" if d["ci"]["mean"][0] > 0
               else "reversed" if d["ci"]["mean"][1] < 0 else "not detected")
    return {"n": len(rows), "success_share": {"aligned": float(sa.mean()), "swapped": float(ss.mean()),
                                              "neutral": float(sn.mean())},
            "difference": d, "other_share": other, "reading": reading, "margin": MARGIN_GEN}


# ----------------------------------------------------------------------------- implementation check

def rq2_scores(archive: Path) -> dict[tuple[str, str, str], float]:
    out = {}
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.startswith("rq2_score/") and m.name.endswith("scoring.jsonl"):
                for line in io.TextIOWrapper(tf.extractfile(m), encoding="utf-8"):
                    r = json.loads(line)
                    if r["condition"] in ("aligned", "swapped"):
                        out[(r["model"], r["transition_id"], r["condition"])] = r["L"]
    return out


def implementation_check(model: str, recs: list[dict], ids: list[str], rq2: dict) -> dict | None:
    tag = RQ2_TAGS.get(model)
    if tag is None:
        return None
    tab = item_table(recs, "R1", ids)
    diffs, new_d, old_d = [], [], []
    for i, (a, s, _) in tab.items():
        oa, os_ = rq2.get((tag, i, "aligned")), rq2.get((tag, i, "swapped"))
        if oa is None or os_ is None:
            continue
        diffs += [abs(a - oa), abs(s - os_)]
        new_d.append(a - s)
        old_d.append(oa - os_)
    if not diffs:
        return {"status": "no overlapping items"}
    med = float(np.median(diffs))
    rel = abs(np.mean(new_d) - np.mean(old_d)) / abs(np.mean(old_d))
    ok = med <= IMPL_RULE["median_abs_L_diff_max"] and rel <= IMPL_RULE["relative_effect_diff_max"]
    return {"n_items": len(new_d), "median_abs_L_diff": med, "effect_new": float(np.mean(new_d)),
            "effect_rq2_same_items": float(np.mean(old_d)), "relative_effect_diff": float(rel), "rule": IMPL_RULE,
            "reproduced": bool(ok)}


# ----------------------------------------------------------------------------- the reasoning cell

def think_stats(root: Path, model: str, ref_recs: list[dict], games: dict[str, str]) -> dict:
    """The reasoning cell against the same items' thinking-off reference cell (descriptive). Units with an invalid
    trace are left out and counted; the share of saturated scores (|L| > 10) is reported beside each d_z, because a
    trace that states its answer saturates R2 (review finding 16)."""
    from wf.research.par.think import THINK_TRUNC_MAX, valid_records

    d = P.think_dir(root, model, "evaluation")
    g = root / "gates" / f"{model}-think.json"
    if not g.exists():
        return {"status": "not run"}
    gate = read_json(g)
    if not gate["competent"]:
        return {"status": "not assessable (practice competence or truncation)", "gate": gate}
    if not (d / "DONE.json").exists():
        return {"status": "unfinished", "gate": gate}
    on_all = read_jsonl(d / "scores.jsonl")
    on = valid_records(on_all)
    bad = [v["truncated"] or v.get("invalid", False) for r in on_all for v in r["scores"].values()]
    share_bad = float(np.mean(bad)) if bad else None
    if share_bad is not None and share_bad > THINK_TRUNC_MAX:
        return {"status": "not assessable (evaluation traces truncated or invalid)", "share": share_bad}
    ids = [r["item"] for r in on]
    t_on = item_table(on, "R2", ids)
    t_off = item_table(ref_recs, "R2", ids)
    common = sorted(set(t_on) & set(t_off))
    if len(common) < 10:
        return {"status": "not assessable (too few valid items)", "n_items": len(common)}
    gg = [games[i] for i in common]
    x_on = np.array([t_on[i][0] - t_on[i][1] for i in common])
    x_off = np.array([t_off[i][0] - t_off[i][1] for i in common])
    sat = lambda t: float(np.mean([abs(v) > 10 for i in common for v in t[i]]))
    return {"status": "read (descriptive)", "gate": gate, "n_items": len(common), "n_invalid_units": len(on_all) - len(on),
            "thinking_on": cell_stats({i: t_on[i] for i in common}, games, 1),
            "thinking_off_same_items": cell_stats({i: t_off[i] for i in common}, games, 1),
            "on_vs_off": S.paired_ratio(x_on, x_off, gg), "share_truncated_or_invalid": share_bad,
            "share_saturated": {"thinking_on": sat(t_on), "thinking_off": sat(t_off)}}


# ----------------------------------------------------------------------------- per model

def analyse_model(root: Path, plan: str, model: str, games: dict[str, str], rq2: dict | None) -> dict:
    cells = PLANS[plan]["models"][model]
    done = root / "scores" / model / "DONE.json"
    gp = P.gate_path(root, model)
    if not gp.exists():
        return {"status": "not run (no gate)"}
    gate = read_json(gp)
    if not done.exists():
        return {"status": "unfinished (no model DONE.json)", "gate_evaluate": gate.get("evaluate")}
    ids = [t["id"] for t in I.load("evaluation")[: N_EVAL[model]]]
    recs_by_cell = {}
    for c in cells:
        ud = P.unit_dir(root, model, "evaluation", c)
        if c in gate["evaluate"]:
            if not (ud / "DONE.json").exists():
                raise SystemExit(f"{model} {c}: evaluated by the gate but no DONE.json")
            recs_by_cell[c] = read_jsonl(ud / "scores.jsonl")
    k = sum(1 for c in cells if c in recs_by_cell for r in PRIMARY
            if gate["cells"][c]["readouts"][r]["competent"])
    out_cells: dict[str, dict] = {}
    ref_tabs = {r: item_table(recs_by_cell.get("ref", []), r, ids) for r in READOUTS}
    for c in cells:
        gc = gate["cells"][c]
        out_cells[c] = {}
        for r in READOUTS:
            if not gc["tokenization_ok"]:
                out_cells[c][r] = {"status": "not assessable (tokenization)"}
                continue
            comp = gc["readouts"][r]
            if not comp["competent"]:
                out_cells[c][r] = {"status": "not assessable (competence)", "competence": comp}
                continue
            if c not in recs_by_cell:
                out_cells[c][r] = {"status": "not assessable (cell not evaluated)"}
                continue
            tab = item_table(recs_by_cell[c], r, ids)
            if len(tab) != len(ids):
                raise SystemExit(f"{model} {c}: {len(ids) - len(tab)} evaluation items missing")
            st = cell_stats(tab, games, max(k, 1))
            st["status"] = "read"
            st["competence"] = comp
            if r in PRIMARY:
                st["reading"] = classify_cell(st, max(k, 1))
            if c != "ref" and ref_tabs[r] and gate["cells"]["ref"]["readouts"][r]["competent"]:
                common = sorted(set(tab) & set(ref_tabs[r]))
                st["vs_reference"] = S.paired_ratio(np.array([tab[i][0] - tab[i][1] for i in common]),
                                                    np.array([ref_tabs[r][i][0] - ref_tabs[r][i][1] for i in common]),
                                                    [games[i] for i in common])
            out_cells[c][r] = st
    res = {"status": "analysed", "cells": out_cells, "primary": model_reading(out_cells),
           "gate_evaluate": gate["evaluate"]}
    gd = P.gen_dir(root, model, "evaluation")
    cert = root / "audit" / "certified.json"
    certified = cert.exists() and read_json(cert).get("models", {}).get(model, {}).get("certified") is True
    if not gate.get("evaluate_generation"):
        res["generated"] = {"status": "not assessable (practice competence)", "gate": gate.get("generated_ref")}
    elif not (gd / "DONE.json").exists():
        res["generated"] = {"status": "unfinished"}
    elif not certified:
        res["generated"] = {"status": "not assessable (parser not certified on this model)"}
    else:
        res["generated"] = {"status": "read", **gen_stats(read_jsonl(gd / "gens.jsonl"), ids, games)}
    if rq2 is not None and "ref" in recs_by_cell:
        res["implementation_check"] = implementation_check(model, recs_by_cell["ref"], ids, rq2)
        if res["implementation_check"] and res["implementation_check"].get("reproduced") is False:
            res["primary"]["flag"] = "provisional: the reference cell did not reproduce RQ2's stored R1 scores"
    if model in PLANS[plan]["think"]:
        res["reasoning"] = think_stats(root, model, recs_by_cell.get("ref", []), games)
    return res


def run(root: Path, plan: str, archive: Path | None) -> dict:
    ev = I.load("evaluation")
    games = {t["id"]: t["game_id"] for t in ev}
    rq2 = rq2_scores(archive) if archive and archive.exists() else None
    models = {m: analyse_model(root, plan, m, games, rq2) for m in PLANS[plan]["models"]}
    return {"study": "PAR", "plan": plan, "margin_d_z": MARGIN_DZ, "min_cells": MIN_CELLS,
            "items": I.check()["files"], "composition": I.check()["composition"], "models": models,
            "rq2_archive_read": rq2 is not None}


def report(m: dict) -> str:
    lines = [f"# PAR analysis, plan {m['plan']}", "",
             "Per model, never pooled. Effect = aligned minus swapped log-odds on evaluation failures; d_z = mean / SD.",
             "", "| model | cell | readout | status | mean (nats) | d_z [95% CI] | reading |", "|---|---|---|---|---|---|---|"]
    for model, r in m["models"].items():
        if r.get("status") != "analysed":
            lines.append(f"| {model} | | | {r.get('status')} | | | |")
            continue
        for c, rr in r["cells"].items():
            for ro, v in rr.items():
                if v.get("status") != "read":
                    lines.append(f"| {model} | {c} | {ro} | {v['status']} | | | |")
                    continue
                e = v["effect"]
                lines.append(f"| {model} | {c} | {ro} | read | {e['mean']:.2f} | {e['d_z']:.2f} "
                             f"[{e['ci']['d_z'][0]:.2f}, {e['ci']['d_z'][1]:.2f}] | {v.get('reading', '(secondary)')} |")
    lines += ["", "## Primary reading per model", ""]
    for model, r in m["models"].items():
        p = r.get("primary", {})
        lines.append(f"- {model}: {p.get('reading', r.get('status'))}{' (' + p['flag'] + ')' if p.get('flag') else ''}")
    pr = m.get("predictions", {})
    if pr:
        lines += ["", "## Pre-stated predictions", "", f"status: {pr.get('status')}", ""]
        lines += [f"- {k}: {v}" for k, v in pr.get("predictions", {}).items()]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.par.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=sorted(PLANS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--archive", default="repro/rq2-headline-inputs.tar.gz")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "analysis" / a.plan
    m = run(root, a.plan, Path(a.archive))
    from wf.research.par import predictions as PR

    m["predictions"] = PR.score(m)
    write_atomic(out / "metrics.json", m)
    (out / "report.md").write_text(report(m))
    sums = "".join(f"{file_sha(out / f)}  {f}\n" for f in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(report(m))
    return 0


if __name__ == "__main__":
    sys.exit(main())
