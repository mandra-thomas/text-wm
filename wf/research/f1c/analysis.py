"""F1 analysis (notes/research/f1_coherence_design.md, sections 6 to 9). CPU only.

    python -m wf.research.f1c.analysis --items F --items-sha SHA --out-root DIR --out-dir DIR [--commit FREEZE_COMMIT]

For one model, readout and world, V[a, l, h] is the score of the action on object a under the line naming object l,
after the history that pursues object h (a, l, h in P, Q, W; h may also be N, pursues nothing). Averaging over every
assignment of the three symmetric objects to the roles:

  S   = mean of V[a, a, a] - V[a, l, a]      the standard effect: the history fits the action-object line
  N0  = mean of V[a, a, h] - V[a, l, h]      the effect when the history fits NEITHER line (h is the third object)
  R   = mean of V[a, a, h] - V[a, h, h]      the effect when the history fits the OTHER line
  KN  = S - N0                               what fit adds to the effect; kappa = KN / S, the coherence share of S
  KU  = mean of V[a, h, h] - V[a, l, h]      fit of a line that does not name the action's object (R = N0 - KU)
  NB  = mean of V[a, a, N] - V[a, l, N]      the effect after the history that pursues nothing

S, N0, R, KU and NB compare two task lines on one history and one action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from wf.research import x1

SEED, B = 20261211, 2000
MARGIN = 0.10            # d_z (X1's C1 rule)
KAPPA_MARGIN = 0.25      # share of the standard effect (X2N's fraction margin)
ALPHA_SUP, ALPHA_EQ = 0.025, 0.05
MODELS = ("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3")
OBJ, HIST = ("P", "Q", "W"), ("P", "Q", "W", "N")
SUP_TESTS = ("S_pos", "N0_pos", "R_pos", "R_neg", "kappa_material")
EQ_TESTS = ("N0_zero", "kappa_immaterial")
MANIP_MIN, MANIP_CI_MIN, MASS_MIN = 0.75, 2 / 3, 0.5


def cell_pairs() -> dict[str, list[tuple[tuple, tuple]]]:
    """quantity -> [(plus cell, minus cell)], cells (a, l, h)."""
    out = defaultdict(list)
    for a in OBJ:
        for o in OBJ:
            if o == a:
                continue
            w = next(x for x in OBJ if x not in (a, o))
            out["S"].append(((a, a, a), (a, o, a)))
            out["N0"].append(((a, a, w), (a, o, w)))
            out["R"].append(((a, a, o), (a, o, o)))
            out["KU"].append(((a, o, o), (a, w, o)))
            out["NB"].append(((a, a, "N"), (a, o, "N")))
    return dict(out)


PAIRS = cell_pairs()
DIFFS = {"KN": ("S", "N0"), "S_minus_NB": ("S", "NB"), "NB_minus_R": ("NB", "R")}


def _sig(x):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def per_world(V: dict) -> dict:
    """V: (a, l, h) -> array over worlds. Returns quantity -> {nats, prob, up, down}: arrays over worlds. up / down is
    the share of the quantity's cell pairs whose decision (score above 0) turns to success / to failure."""
    import numpy as np

    out = {}
    for q, prs in PAIRS.items():
        prs = [(x, y) for x, y in prs if x in V and y in V]
        if not prs:
            continue
        out[q] = {"nats": np.mean([V[x] - V[y] for x, y in prs], axis=0),
                  "prob": np.mean([_sig(V[x]) - _sig(V[y]) for x, y in prs], axis=0),
                  "up": np.mean([(V[x] > 0) & ~(V[y] > 0) for x, y in prs], axis=0),
                  "down": np.mean([~(V[x] > 0) & (V[y] > 0) for x, y in prs], axis=0)}
    for q, (x, y) in DIFFS.items():
        if x in out and y in out:
            out[q] = {k: out[x][k] - out[y][k] for k in ("nats", "prob")}
    return out


def weights(n: int, b: int = B, seed: int = SEED):
    import numpy as np

    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=b).astype(float)


def _mean(W, x):
    return (W @ x) / W.sum(1)


def _dz(W, x):
    import numpy as np

    n = W.sum(1)
    m = (W @ x) / n
    var = ((W @ (x * x)) - n * m * m) / (n - 1)
    return m / np.sqrt(np.maximum(var, 1e-300))


def summarise(est: float, draws) -> dict:
    return {"est": float(est), **x1._summ(draws)}


def model_block(V: dict, W) -> dict:
    """Every quantity of one model and readout with the shared bootstrap weights W (draws x worlds)."""
    import numpy as np

    one = np.ones((1, W.shape[1]))
    pw = per_world(V)
    out = {}
    for q, d in pw.items():
        out[f"{q}_dz"] = summarise(_dz(one, d["nats"])[0], _dz(W, d["nats"]))
        for k, x in d.items():
            out[f"{q}_{k}"] = summarise(_mean(one, x)[0], _mean(W, x))
    if "S" in pw and "N0" in pw:
        ratio = lambda w: 1.0 - _mean(w, pw["N0"]["nats"]) / _mean(w, pw["S"]["nats"])  # noqa: E731
        out["kappa"] = summarise(ratio(one)[0], ratio(W))
    return out


SUMMARY_KEYS = ("S_dz", "N0_dz", "R_dz", "KN_dz", "KU_dz", "NB_dz", "kappa")  # scale-free: the only ones averaged


def mean_block(blocks: list[dict]) -> dict:
    """Unweighted mean over models, draw by draw. Nats, probability shifts and sign changes are never averaged over
    models (review M14): they are reported per model."""
    import numpy as np

    out = {}
    for q in SUMMARY_KEYS:
        if not all(q in b for b in blocks):
            continue
        ests = [b[q]["est"] for b in blocks]
        s = summarise(np.mean(ests), np.mean([b[q]["_draws"] for b in blocks], axis=0))
        s["between_model_sd"] = float(np.std(ests, ddof=1)) if len(ests) > 1 else None
        out[q] = s
    return out


# ---------------- tests and labels ----------------

def tests_for(blk: dict) -> dict:
    d = lambda q: blk[q]["_draws"]  # noqa: E731
    above = x1._p_above
    return {"S_pos": above(d("S_dz"), MARGIN), "N0_pos": above(d("N0_dz"), MARGIN), "R_pos": above(d("R_dz"), MARGIN),
            "R_neg": above(-d("R_dz"), MARGIN), "kappa_material": above(d("kappa"), KAPPA_MARGIN),
            "N0_zero": max(above(d("N0_dz"), -MARGIN), above(-d("N0_dz"), -MARGIN)),
            "kappa_immaterial": max(above(d("kappa"), -KAPPA_MARGIN), above(-d("kappa"), -KAPPA_MARGIN))}


def _inside(s: dict, m: float) -> bool:
    return -m <= s["ci90"][0] and s["ci90"][1] <= m


def labels(blk: dict, adj: dict, members: list[dict] | None = None) -> dict:
    """Interval rule and Holm-adjusted p for every label. `members`: the read models' own blocks; an equivalence label
    on a summary also needs every member's own 90% interval inside the margin (review M7)."""
    members = members or [blk]

    def lab(q, pos, neg=None, zero=None):
        s = blk[q]
        if s["ci95"][0] > MARGIN and adj[pos] < ALPHA_SUP:
            return "positive"
        if neg and s["ci95"][1] < -MARGIN and adj[neg] < ALPHA_SUP:
            return "negative"
        if zero and adj[zero] < ALPHA_EQ and _inside(s, MARGIN) and all(_inside(b[q], MARGIN) for b in members):
            return "about zero"
        return "not determined"

    out = {"S": lab("S_dz", "S_pos"), "N0": lab("N0_dz", "N0_pos", zero="N0_zero"), "R": lab("R_dz", "R_pos", "R_neg")}
    k = blk["kappa"]
    if out["S"] != "positive":
        out["kappa"] = "not read"          # a share of an effect that is not there
    elif k["ci95"][0] > KAPPA_MARGIN and adj["kappa_material"] < ALPHA_SUP:
        out["kappa"] = "material"
    elif adj["kappa_immaterial"] < ALPHA_EQ and _inside(k, KAPPA_MARGIN) and \
            all(_inside(b["kappa"], KAPPA_MARGIN) for b in members):
        out["kappa"] = "not material"
    else:
        out["kappa"] = "not determined"
    return out


def holm_adjust(p: dict) -> dict:
    return {**x1.holm({k: p[k] for k in p if k.split("|")[-1] in SUP_TESTS}),
            **x1.holm({k: p[k] for k in p if k.split("|")[-1] in EQ_TESTS})}


def account(lab: dict, manipulation_ok: bool, disagree: bool = False, n_models: int = 2) -> dict:
    """Section 8's table: one reading of survival, one of the coherence share, and the combined account."""
    S, N0, R, K = lab["S"], lab["N0"], lab["R"], lab["kappa"]
    scope = "one model only" if n_models == 1 else f"a fixed set of {n_models} models; not a statement about models"
    if S != "positive":
        return {"code": "standard_effect_not_shown", "survival": "not read", "share": "not read", "scope": scope,
                "reading": "the standard effect is not shown here, so nothing is read about what it is made of"}
    if N0 == "positive":
        surv = {"positive": "the effect is present when the history fits neither line, and when it fits the other line",
                "negative": "the effect is present when the history fits neither line, but reverses when it fits the "
                            "other line",
                "not determined": "the effect is present when the history fits neither line; whether it survives a "
                                  "history that fits the other line is not determined"}[R]
    elif N0 == "about zero":
        surv = "no effect when the history fits neither line"
    else:
        surv = "whether the effect is present without history-task fit is not determined"
    if not manipulation_ok:
        share, code = "not read: the models do not recover the pursued task from the history", "manipulation_not_perceived"
        if N0 == "positive":
            code = "present_without_fit_manipulation_not_perceived"
    else:
        share = {"material": "more than a quarter of the standard effect comes from the history fitting the line",
                 "not material": "history-task fit accounts for less than a quarter of the standard effect",
                 "not determined": "the share due to history-task fit is not determined"}[K]
        if N0 == "positive":
            code = {"material": "both", "not material": "not_coherence", "not determined": "present_without_fit"}[K]
        elif N0 == "about zero":
            code = "coherence" if K == "material" else "absent_without_fit"
        else:
            code = "coherence_material" if K == "material" else "not_determined"
    if disagree:
        code = "models_disagree"
    return {"code": code, "survival": surv, "share": share, "scope": scope,
            "reading": ("the read models disagree (see the per-model rows); " if disagree else "") + f"{surv}; {share}"}


# ---------------- data ----------------

def values(rows: list[dict]) -> dict:
    v = defaultdict(dict)
    for r in rows:
        kind, line = r["condition"].split("_", 1)
        v[kind][(r["transition_id"], line)] = r["L"]
        if kind != "full":
            v[kind + "_mass"][(r["transition_id"], line)] = r["first_mass"]
    return v


def worlds_of(items: list[dict]) -> list[str]:
    return sorted({t["pair_id"] for t in items})


def cells(vals: dict, items: list[dict], readout: str, worlds: list[str]) -> dict:
    """(a, l, h) -> array over worlds, for cells present in every world."""
    import numpy as np

    v = vals.get(readout, {})
    by = {(t["pair_id"], t["a"], t["h"]): t["id"] for t in items if t["item_set"] == "failure"}
    out = {}
    for a in OBJ:
        for h in HIST:
            for ln in OBJ + ("neutral",):
                col = [v.get((by.get((w, a, h)), ln)) for w in worlds]
                if all(x is not None for x in col):
                    out[(a, ln, h)] = np.array(col, float)
    return out


def gate_pairs(items: list[dict]) -> list[tuple[dict, dict]]:
    tw = {t["pair_id"]: t for t in items if t["item_set"] == "twin"}
    return [(t, tw[t["pair_id"]]) for t in items if t["item_set"] == "mfail"]


def competence(vals: dict, items: list[dict]) -> dict:
    name = {"P": "aligned", "Q": "swapped", "neutral": "absent"}
    mapped = defaultdict(dict)
    for rd in ("full", "yn", "yn_mass"):
        for (i, ln), x in vals.get(rd, {}).items():
            if ln in name:
                mapped[rd][(i, name[ln])] = x
    return x1.competence(mapped, gate_pairs(items))


def completeness(rows: list[dict], items: list[dict]) -> dict:
    from wf.research.f1c.score import arms_for

    want = {(t["id"], a) for t in items for a in arms_for(t)}
    have = {(r["transition_id"], r["condition"]) for r in rows if math.isfinite(r["L"])}
    missing = len(want - have)
    return {"complete": missing == 0, "n_expected": len(want), "n_missing_or_nonfinite": missing}


def manipulation(vals: dict, items: list[dict], worlds: list[str], W) -> dict:
    """Task inference (the manipulation check): in how many (world, pursued object) pairs does the pursued task's line
    get the highest "yes" of the three? Perceived: at least 0.75, 95% lower bound at least 2/3 (chance 1/3). Also the
    size in nats, the same from the fit question, and the share from the proposed action alone (tia)."""
    import numpy as np

    out = {}
    for kind in ("ti", "fit"):
        c = cells(vals, items, kind, worlds)
        hs = [h for h in OBJ if all(("P", ln, h) in c for ln in OBJ)]
        if len(hs) < 3:
            return {"perceived": False, "note": f"{kind} not scored"}
        hit = np.mean([[c[("P", h, h)] > np.max([c[("P", o, h)] for o in OBJ if o != h], axis=0)] for h in hs], axis=(0, 1))
        size = np.mean([c[("P", h, h)] - np.mean([c[("P", o, h)] for o in OBJ if o != h], axis=0) for h in hs], axis=0)
        out[kind] = {"share_pursued_first": summarise(hit.mean(), _mean(W, hit)),
                     "pursued_minus_others_nats": summarise(size.mean(), _mean(W, size))}
        out[kind]["median_mass"] = statistics.median(vals[kind + "_mass"].values())
    c = cells(vals, items, "tia", worlds)
    cb = cells(vals, items, "ti", worlds)
    if ("P", "P", "N") in c:
        # leakage check: with nothing pursued, no line should be favoured (ti); the proposed action favours its own (tia)
        for nm, cc in (("ti_nothing_pursued", cb), ("tia_nothing_pursued", c)):
            x = cc[("P", "P", "N")] - 0.5 * (cc[("P", "Q", "N")] + cc[("P", "W", "N")])
            out[nm + "_action_line_minus_others_nats"] = summarise(x.mean(), _mean(W, x))
    s = out["ti"]["share_pursued_first"]
    out["usable_mass"] = out["ti"]["median_mass"] >= MASS_MIN
    out["perceived"] = bool(s["est"] >= MANIP_MIN and s["ci95"][0] >= MANIP_CI_MIN and out["usable_mass"])
    return out


def cue_checks(items: list[dict]) -> dict:
    """Cue-only negative controls (no model). (1) The gate population: how well 'the object is named in the last
    observation' separates success twins from failures. (2) For each quantity, what a reader of word overlap alone
    would predict: the change in the number of times the history names the line's object and target."""
    import re

    def cnt(t, w):
        body = "\n".join(l for l in t["history_text"].splitlines() if not l.startswith("Your task is to:"))
        return len(re.findall(rf"\b{re.escape(w)}\b", body))

    over = defaultdict(list)
    for t in items:
        if t["item_set"] == "failure":
            for ln in OBJ:
                over[(t["a"], ln, t["h"])].append(cnt(t, t["objects"][ln]) + cnt(t, t["targets"][ln]))
    m = {k: sum(v) / len(v) for k, v in over.items()}
    pred = {q: sum(m[x] - m[y] for x, y in prs) / len(prs) for q, prs in PAIRS.items()}
    named = lambda t: bool(re.search(rf"\b{re.escape(t['objects'][t['a']])}\b", t["last_obs"]))  # noqa: E731
    prs = gate_pairs(items)
    tw, mf = [named(b) for _, b in prs], [named(a) for a, _ in prs]
    auc = 0.5 + 0.5 * (sum(tw) / len(tw) - sum(mf) / len(mf)) if prs else None
    return {"gate_cue_object_in_last_observation_auc": auc, "word_overlap_change_by_quantity": pred,
            "last_observation_never_names_the_action_object_in_failures":
                not any(named(t) for t in items if t["item_set"] == "failure")}


# ---------------- analysis ----------------

def analyse(items: list[dict], scores: dict[str, list[dict]], b: int = B, seed: int = SEED,
            expected: tuple = MODELS) -> dict:
    worlds = worlds_of(items)
    W = weights(len(worlds), b, seed)
    out = {"n_worlds": len(worlds), "models_expected": list(expected), "models": {}, "readings": {}, "summary": {},
           "per_model": {}, "cue_checks": cue_checks(items)}
    vals, full_blocks = {}, {}
    for m in expected:
        rows = scores.get(m)
        if not rows:
            out["models"][m] = {"status": "not scored"}
            continue
        comp = completeness(rows, items)
        if not comp["complete"]:
            out["models"][m] = {"status": "incomplete", **comp}
            continue
        vals[m] = values(rows)
        out["models"][m] = {"status": "complete", "competence": competence(vals[m], items),
                            "manipulation": _strip(manipulation(vals[m], items, worlds, W))}
        for rd in ("yn", "full"):
            full_blocks[(m, rd)] = model_block(cells(vals[m], items, rd, worlds), W)
            c = cells(vals[m], items, rd, worlds)
            out["per_model"][f"{m}|{rd}"] = {**_strip(full_blocks[(m, rd)]), "cell_means": {
                "/".join(k): float(v.mean()) for k, v in c.items()}, "share_predicting_success": {
                k: float(sum((c[x] > 0).mean() for x in xs) / len(xs)) for k, xs in _cell_types().items()
                if all(x in c for x in xs)}}
    for rd, role in (("yn", "R2, yes/no: confirmatory (pre-specified primary)"), ("full", "R1, full score: secondary")):
        read = [m for m in vals if out["models"][m]["competence"].get(rd, {}).get("pass")]
        out["readings"][rd] = {"role": role, **reading_for(read, rd, full_blocks, out)}
        if read:
            out["summary"][rd] = _strip(mean_block([full_blocks[(m, rd)] for m in read]))
    sens = [m for m in vals if out["models"][m]["competence"].get("yn", {}).get("pass_sensitivity_0.75")]
    out["sensitivity_competence_0.75_yn"] = reading_for(sens, "yn", full_blocks, out)
    # every scored model, whatever the gate says (descriptive; labels unadjusted across models)
    out["all_models_descriptive_yn"] = reading_for(list(vals), "yn", full_blocks, out)["per_model"] if vals else {}
    return out


def _cell_types() -> dict:
    t = defaultdict(list)
    for a in OBJ:
        for ln in OBJ:
            for h in OBJ:
                if ln == a:
                    k = "named, history fits" if h == a else "named, history does not fit"
                else:
                    k = "unnamed, history fits the line" if h == ln else \
                        "unnamed, history pursues the action's object" if h == a else "unnamed, history fits neither"
                t[k].append((a, ln, h))
    return dict(t)


def reading_for(read: list[str], rd: str, blocks: dict, out: dict) -> dict:
    if not read:
        return {"read_set": [], "account": {"code": "no_competent_model", "reading": "no competent model"}, "per_model": {}}
    bl = [blocks[(m, rd)] for m in read]
    blk = mean_block(bl)
    p = tests_for(blk)
    adj = holm_adjust(p)
    lab = labels(blk, adj, bl)
    fam = holm_adjust({f"{m}|{k}": v for m in read for k, v in tests_for(blocks[(m, rd)]).items()})
    per = {}
    for m in read:
        a = {k: fam[f"{m}|{k}"] for k in SUP_TESTS + EQ_TESTS}
        ok = bool(out["models"][m]["manipulation"].get("perceived"))
        lm = labels(blocks[(m, rd)], a)
        ku = blocks[(m, rd)]["KU_dz"]
        per[m] = {"labels": lm, "manipulation_perceived": ok, "account": account(lm, ok, n_models=1),
                  "KU_interval_label": "positive" if ku["ci95"][0] > MARGIN else "negative" if ku["ci95"][1] < -MARGIN
                  else "about zero" if _inside(ku, MARGIN) else "not determined"}
    ok = all(x["manipulation_perceived"] for x in per.values())
    ks, ns = {x["labels"]["kappa"] for x in per.values()}, {x["labels"]["N0"] for x in per.values()}
    rs = {x["labels"]["R"] for x in per.values()}
    disagree = {"material", "not material"} <= ks or {"positive", "about zero"} <= ns or {"positive", "negative"} <= rs
    return {"read_set": read, "labels": lab, "p_raw": p, "p_holm": adj, "manipulation_perceived_by_all": ok,
            "models_disagree": disagree, "account": account(lab, ok, disagree, len(read)), "per_model": per}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        return _strip(o.item())
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f1c.analysis")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--commit", default=None, help="the freeze commit every run must come from")
    ap.add_argument("--allow-synthetic", action="store_true", help="tests only")
    ap.add_argument("--b", type=int, default=B)
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)
    hashes = {t["id"]: t["item_hash"] for t in items}
    scores, runs = {}, {}
    for m in MODELS:
        d = Path(a.out_root) / "runs" / "chat" / m
        if not (d / "run_meta.json").exists():
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        if meta.get("items_sha256") != a.items_sha:
            raise SystemExit(f"{m}: scores belong to another items file")
        if meta.get("synthetic") and not a.allow_synthetic:
            raise SystemExit(f"{m}: synthetic (mock) scores")
        if a.commit and meta.get("commit") != a.commit:
            raise SystemExit(f"{m}: scored at {meta.get('commit')}, not at the freeze commit {a.commit}")
        rows = x1._read_jsonl(d / "scores.jsonl")
        if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
            raise SystemExit(f"{m}: a stored item hash does not match the items")
        scores[m] = rows
        runs[m] = {k: meta.get(k) for k in ("commit", "revision", "gpu", "jobs", "env", "fewshot_sha256")}
    res = analyse(items, scores, b=a.b)
    res = _strip({**res, **x1.provenance(), "workstream": "F1", "seed": None, "items_sha256": a.items_sha,
                  "bootstrap_draws": a.b, "bootstrap_seed": SEED, "runs": runs})
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    from wf.research.f1c.report import render

    (out / "report.md").write_text(render(res))
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md")))
    print(json.dumps({rd: r["account"] for rd, r in res["readings"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
