"""X2N analysis (notes/research/x2n_name_design.md, sections 6 to 8). Yes/no readout only.

Per model and naming condition n (a, b, c, d), on each mention-matched failure i (X2's C1 population), with L the
yes/no log-odds under a task line:
  G  = L(aligned) - L(swapped)            X2's goal effect, reproduced under naming n
  U  = L(undesire_leave) - L(swapped)     the undesirable mention of X
  D  = L(desire_pair) - L(undesire_leave) desirability at equal words (X and Z exchange roles)
  Ng = L(undesire_never) - L(undesire_leave)  negated against non-negated undesirable line (parse check)
Across naming conditions, on the same X2 item:
  N_b = G(b) - G(a)   other household nouns: words and one token changed, meaning type kept
  N_c = G(c) - G(b)   made-up words against household nouns at equal token counts: meaning removed
  N_d = G(d) - G(b)   coloured shapes against household nouns at equal token counts: meaning domain changed

Each contrast's per-item values give a per-model standardized mean (mean / SD of the within-item values, as X2's d_z)
and a mean in nats. The summary is the unweighted mean over the contrast's model set, with one world-clustered
bootstrap (2,000 draws, seed 20261205) drawn once and applied to every model and contrast. Labels (X1's rules at the
margin MARGIN): positive / negative need the 95% interval beyond +-MARGIN and a Holm-adjusted one-sided p < 0.025;
about zero needs the 90% interval within +-MARGIN and a Holm-adjusted equivalence p < 0.05; else not determined.

Model set of a contrast (fixed before any score, effect-independent): X2's four models that pass the yes/no
competence gate (neutral-line AUC of twins against mention-matched failures >= 0.70, not degenerate, median yes+no
mass >= 0.5 under the aligned and neutral lines) and are complete in every naming condition the contrast uses.

Primary family (confirmatory): D(a), U(a), N_b, N_c, N_d. Everything else is exploratory.

    python -m wf.research.x2n.analysis --root DIR --items-dir DIR --out M.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from wf.research import x1
from wf.research.x2n.build import CONDITIONS
from wf.research.x2n.score import ARMS

MARGIN = 0.20
PRIMARY = ("D_a", "U_a", "N_b", "N_c", "N_d")
WITHIN = {"G": ("aligned", "swapped"), "Gp": ("desire_pair", "swapped"), "U": ("undesire_leave", "swapped"),
          "Un": ("undesire_never", "swapped"), "D": ("desire_pair", "undesire_leave"),
          "Ng": ("undesire_never", "undesire_leave")}
ACROSS = {"N_b": ("G", "b", "a"), "N_c": ("G", "c", "b"), "N_d": ("G", "d", "b"), "N_ca": ("G", "c", "a"),
          "N_da": ("G", "d", "a"), "NU_c": ("U", "c", "b"), "ND_c": ("D", "c", "b")}


def load(root: Path, items_dir: Path, sha: dict) -> tuple[dict, dict]:
    items, scores = {}, {}
    for n in CONDITIONS:
        items[n] = x1.load_items(str(items_dir / f"items_x2n_{n}.jsonl"), sha[n])
        hashes = {t["id"]: t["item_hash"] for t in items[n]}
        d0 = root / "runs" / "chat" / n
        for d in sorted(d0.glob("*")) if d0.exists() else []:
            meta = json.loads((d / "run_meta.json").read_text())
            if meta.get("items_sha256") != sha[n]:
                raise SystemExit(f"{d}: scored against other items")
            rows = x1._read_jsonl(d / "scores.jsonl")
            if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
                raise SystemExit(f"{d}: stored item hashes differ")
            scores[(d.name, n)] = rows
    return items, scores


def values(rows: list[dict]) -> tuple[dict, dict]:
    L = {(r["transition_id"], r["condition"]): float(r["L"]) for r in rows}
    mass = {(r["transition_id"], r["condition"]): float(r["first_mass"]) for r in rows}
    return L, mass


def competence(items: list[dict], L: dict, mass: dict) -> dict:
    import numpy as np

    tw = {t["pair_id"]: t["id"] for t in items if t["item_set"] == "twin"}
    mf = {t["pair_id"]: t["id"] for t in items if t["item_set"] == "mfail"}
    pids = [p for p in tw if p in mf and (tw[p], "yn_absent") in L and (mf[p], "yn_absent") in L]
    tv = np.array([L[(tw[p], "yn_absent")] for p in pids]); fv = np.array([L[(mf[p], "yn_absent")] for p in pids])
    auc = x1._wauc(tv, np.ones(len(tv)), fv, np.ones(len(fv))) if len(pids) else float("nan")
    pf, pt = (float((fv > 0).mean()), float((tv > 0).mean())) if len(pids) else (1.0, 0.0)
    nd = pf <= x1.DEGENERATE[0] and pt >= x1.DEGENERATE[1]
    ids = set(tw.values()) | set(mf.values())
    meds = {arm: float(np.median([m for (i, a_), m in mass.items() if a_ == arm and i in ids] or [0.0]))
            for arm in ("yn_aligned", "yn_absent")}
    want = {(t["id"], a_) for t in items for a_ in ARMS}
    complete = want <= set(L) and all(math.isfinite(L[k]) for k in want if k in L)
    ok = auc >= x1.COMPETENCE_AUC and nd and all(v >= x1.YN_MASS_MIN for v in meds.values())
    return {"auc_neutral": auc, "pos_on_failures": pf, "pos_on_twins": pt, "not_degenerate": nd,
            "median_mass": meds, "complete": complete, "pass": bool(ok and complete)}


def per_item(items: list[dict], L: dict) -> dict:
    """x2_id of the mention-matched failure -> {within-contrast: value}, plus the world for clustering."""
    out = {}
    for t in items:
        if t["item_set"] != "mfail":
            continue
        v = {k: L.get((t["id"], f"yn_{p}"), float("nan")) - L.get((t["id"], f"yn_{q}"), float("nan"))
             for k, (p, q) in WITHIN.items()}
        out[t["x2_id"]] = {**v, "_world": t["game_id"]}
    return out


def run(items: dict, scores: dict, b: int = x1.B) -> dict:
    import numpy as np

    models = sorted({m for m, _ in scores})
    comp = {(m, n): competence(items[n], *values(scores[(m, n)])) for (m, n) in scores}
    vals = {(m, n): per_item(items[n], values(scores[(m, n)])[0]) for (m, n) in scores}
    base = sorted(set.intersection(*[set(v) for v in vals.values()])) if vals else []
    worlds = sorted({vals[next(iter(vals))][k]["_world"] for k in base}) if base else []
    wi = {w: i for i, w in enumerate(worlds)}
    widx = np.array([wi[vals[next(iter(vals))][k]["_world"]] for k in base])
    rng = np.random.default_rng(x1.SEED)
    draws = rng.integers(0, len(worlds), size=(b, len(worlds))) if worlds else np.zeros((b, 0), int)
    members = [np.flatnonzero(widx == i) for i in range(len(worlds))]

    def series(m: str, name: str) -> np.ndarray | None:
        if name in ACROSS:
            k, n1, n2 = ACROSS[name]
            if (m, n1) not in vals or (m, n2) not in vals:
                return None
            return np.array([vals[(m, n1)][x][k] - vals[(m, n2)][x][k] for x in base])
        k, n = name.rsplit("_", 1)
        return np.array([vals[(m, n)][x][k] for x in base]) if (m, n) in vals else None

    def conds(name: str) -> tuple:
        return ACROSS[name][1:] if name in ACROSS else (name.rsplit("_", 1)[1],)

    names = [f"{k}_{n}" for n in CONDITIONS for k in WITHIN] + list(ACROSS)

    def stat(x: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
        y = x[idx]; y = y[np.isfinite(y)]
        if len(y) < 3 or y.std(ddof=1) == 0:
            return float("nan"), float("nan")
        return float(y.mean() / y.std(ddof=1)), float(y.mean())

    per_model, boot = {}, {}
    for name in names:
        for m in models:
            x = series(m, name)
            if x is None:
                continue
            dz, nats = stat(x, np.arange(len(x)))
            bd = np.array([stat(x, np.concatenate([members[w] for w in row]))[0] for row in draws])
            boot[(name, m)] = bd
            per_model.setdefault(name, {})[m] = {"dz": dz, "nats": nats, "n": int(np.isfinite(x).sum()),
                                                 **{k: v for k, v in x1._summ(bd).items() if k != "_draws"}}
    summary, ps_sup, ps_eq = {}, {}, {}
    for name in names:
        ms = [m for m in models if all(comp.get((m, n), {}).get("pass") for n in conds(name)) and (name, m) in boot]
        if not ms:
            summary[name] = {"models": [], "label": "no competent model"}
            continue
        est = float(np.mean([per_model[name][m]["dz"] for m in ms]))
        nats = float(np.mean([per_model[name][m]["nats"] for m in ms]))
        dr = np.mean(np.vstack([boot[(name, m)] for m in ms]), axis=0)
        s = x1._summ(dr)
        summary[name] = {"models": ms, "dz": est, "nats": nats, "ci95": s["ci95"], "ci90": s["ci90"],
                         "role": "confirmatory (primary family)" if name in PRIMARY else "exploratory"}
        if name in PRIMARY:
            ps_sup[(name, "pos")] = x1._p_above(dr, MARGIN)
            ps_sup[(name, "neg")] = x1._p_above(-dr, MARGIN)
            ps_eq[(name, "eq")] = max(x1._p_above(dr, -MARGIN), x1._p_above(-dr, -MARGIN))
    adj = {**x1.holm(ps_sup), **x1.holm(ps_eq)}
    for name, s in summary.items():
        if not s.get("models"):
            continue
        p = {k: adj.get((name, k), 1.0) for k in ("pos", "neg", "eq")} if name in PRIMARY else None
        s["holm_adjusted_p"] = p
        s["label"] = label(s, p)
    res = {"workstream": "X2N", "margin": MARGIN, "primary_family": list(PRIMARY), "competence":
           {f"{m}|{n}": c for (m, n), c in comp.items()}, "n_items": len(base), "n_worlds": len(worlds),
           "per_model": per_model, "summary": summary}
    res["accounts"] = accounts({k: summary[k].get("label", "no competent model") for k in PRIMARY})
    return res


def label(s: dict, p: dict | None) -> str:
    lo95, hi95 = s["ci95"]; lo90, hi90 = s["ci90"]
    if any(v != v for v in (lo95, hi95, lo90, hi90)):
        return "not determined"
    if p is None:  # exploratory: interval rule only, reported as such
        p = {"pos": 0.0, "neg": 0.0, "eq": 0.0}
    if lo95 > MARGIN and p["pos"] < 0.025:
        return "positive"
    if hi95 < -MARGIN and p["neg"] < 0.025:
        return "negative"
    if -MARGIN <= lo90 and hi90 <= MARGIN and p["eq"] < 0.05:
        return "about zero"
    return "not determined"


def accounts(lab: dict) -> dict:
    """Section 8 of the note: each account's prediction for the five primary contrasts; an account is contradicted
    (cannot be the sole account) when a determined label contradicts its prediction, consistent when every label it
    predicts is determined and matches, untested otherwise."""
    pred = {
        "lexical_priming": {"D_a": {"about zero"}, "U_a": {"positive"}, "N_b": {"about zero"}, "N_c": {"about zero"},
                            "N_d": {"about zero"}},
        "semantic_association": {"D_a": {"about zero"}, "U_a": {"positive"}, "N_b": {"about zero"},
                                 "N_c": {"negative"}, "N_d": {"negative", "about zero"}},
        "goal_dependent_distortion": {"D_a": {"positive"}, "U_a": {"about zero", "negative"}, "N_b": {"about zero"},
                                      "N_c": {"about zero"}, "N_d": {"about zero"}},
    }
    determined = {"positive", "negative", "about zero"}
    out = {}
    for acc, pr in pred.items():
        bad = [k for k, allowed in pr.items() if lab[k] in determined and lab[k] not in allowed]
        missing = [k for k in pr if lab[k] not in determined]
        out[acc] = {"status": "contradicted" if bad else ("consistent" if not missing else "untested"),
                    "contradicted_by": bad, "not_determined": missing}
    cons = [a for a, v in out.items() if v["status"] == "consistent"]
    if "no competent model" in lab.values():
        reading = "not determined (no competent model for a primary contrast)"
    elif len(cons) == 1 and all(out[a]["status"] == "contradicted" for a in out if a not in cons):
        reading = f"consistent with {cons[0]} as the sole account; the other two are contradicted"
    elif all(v["status"] == "contradicted" for v in out.values()):
        reading = "no single account: each is contradicted (a mixture, or an account not on the list)"
    else:
        reading = "not separated: at least one account is untested (a needed label is not determined)"
    return {"per_account": out, "reading": reading, "labels": lab}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x2n.analysis")
    ap.add_argument("--root", required=True); ap.add_argument("--items-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.items_dir)
    sha = {n: (d / f"items_x2n_{n}.sha256").read_text().strip() for n in CONDITIONS}
    items, scores = load(Path(a.root), d, sha)
    res = run(items, scores)
    res.update({**x1.provenance(), "design": "notes/research/x2n_name_design.md", "items_sha256": sha})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(res["accounts"]["reading"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
