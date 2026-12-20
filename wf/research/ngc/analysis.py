"""NGC4666 analysis (design EXP2, sections 5 and 8): estimands, the shared game-clustered bootstrap per model and
readout, the readings, readout robustness, neutral splits, carrier coverage, strata, order, bracket pairs, d_z, the
probability shift and game-level sign-flip permutation p-values.

Every model is analysed separately; nothing is pooled. A model or readout that a gate makes "not assessable" gets
that status and no reading (gates.assess). Ratios are recomputed in every resample from the same draws as their
numerators and G. Zone boundaries (implementation clarification 3): with bounds (b0, b1, b2, b3) = (-0.25, 0.25,
0.75, 1.25), reversed x < b0, about zero b0 <= x <= b1, partial b1 < x <= b2, full b2 < x <= b3, above x > b3.

  python -m wf.research.ngc.analysis --params A1.json --a2 A2.json --out <root> --metrics <file> --per-item <file>
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .params import (BOOTSTRAP_B, BRACKET, CORE, COVERAGE_PARTIAL_BELOW, PERMUTATIONS, PRIMARIES, PRIMARY_READOUT,
                     READOUTS, REFERENCE_RULE, SECONDARY_LEVEL, STUDY, Params)

try:
    from wf.constants import RNG_SEED
except Exception:  # pragma: no cover
    RNG_SEED = 20260924

ZONES = ("reversed", "about zero", "partial", "full", "above")
REF = ("real", "swapped")
# share estimands: numerator contrast (a, b) and the item subset ("control": items with a control object)
SHARES: dict[str, tuple[tuple[str, str], str | None]] = {
    "role": (("real_both", "swapped_both"), None),
    "assert_share": (("swapped_assert_x", "swapped_assert_c"), "control"),
    "word_share": (("swapped_word_x", "swapped_word_c"), "control"),
    "assert_uncontrolled": (("swapped_assert_x", "swapped"), None),
    "word_uncontrolled": (("swapped_word_x", "swapped"), None),
    "assert_carrier_shift": (("swapped_assert_c", "swapped"), "control"),
    "word_carrier_shift": (("swapped_word_c", "swapped"), "control"),
}
BRACKET_SHARES: dict[str, tuple[tuple[str, str], str | None]] = {
    "single_assertion_pair": (("real_assert_x", "swapped_assert_x"), None),
    "both_named": (("real_assert_y", "swapped_assert_x"), None),
}
SPLITS = {"G_vs_neutral": (("real", "neutral"), ("swapped", "neutral")),
          "balanced_vs_neutral": (("real_both", "neutral_both"), ("swapped_both", "neutral_both")),
          "G_vs_no_task": (("real", "no_task"), ("swapped", "no_task"))}
BRACKET_SPLITS = {"single_pair_vs_neutral": (("real_assert_x", "neutral_assert_x"),
                                             ("swapped_assert_x", "neutral_assert_x"))}
UNCONTROLLED_OF = {"assert_share": "assert_uncontrolled", "word_share": "word_uncontrolled"}


# ---------------- data ----------------

@dataclass
class Table:
    """One model and readout: failures' scores per condition (NaN where a condition is absent for an item)."""
    ids: list[str]
    games: np.ndarray  # 0..K-1
    game_names: list[str]
    states: np.ndarray
    meta: dict[str, np.ndarray]
    L: dict[str, np.ndarray]


def table_from_rows(rows: list[dict], readout: str, meta_by_id: dict[str, dict] | None = None) -> Table:
    fr = [r for r in rows if r["set"] == "failure" and r["readout"] == readout]
    ids = sorted({r["id"] for r in fr})
    ix = {i: k for k, i in enumerate(ids)}
    game_of = {r["id"]: r["game_id"] for r in fr}
    gnames = sorted(set(game_of.values()))
    gi = {g: k for k, g in enumerate(gnames)}
    conds = sorted({r["cond"] for r in fr})
    L = {c: np.full(len(ids), np.nan) for c in conds}
    for r in fr:
        L[r["cond"]][ix[r["id"]]] = r["L"]
    metas = [meta_by_id[i] for i in ids] if meta_by_id is not None else _row_meta(fr, ids)
    meta = {k: np.array([1.0 if m.get(k) else 0.0 for m in metas]) for k in ("x_first", "step0", "names_x", "lexsem",
                                                                            "control")}
    meta["verb"] = np.array([str(m.get("verb")) for m in metas])
    st = {}
    states = np.array([st.setdefault(m.get("state") or f"{game_of[i]}|{i}", len(st)) for m, i in zip(metas, ids)])
    return Table(ids, np.array([gi[game_of[i]] for i in ids]), gnames, states, meta, L)


def _row_meta(fr: list[dict], ids: list[str]) -> list[dict]:
    by = {}
    for r in fr:
        if r["id"] not in by:
            by[r["id"]] = {**(r.get("mock_meta") or {}), "state": r.get("state")}
    return [by[i] for i in ids]


def table_from_mock(data, readout: str) -> Table:
    meta = {k: np.asarray(v, dtype=float) if k != "verb" else np.asarray(v).astype(str) for k, v in data.meta.items()}
    K = int(data.games.max()) + 1
    return Table(list(data.ids), data.games, [f"g{k}" for k in range(K)], data.states, meta, dict(data.L[readout]))


# ---------------- the shared bootstrap ----------------

class Boot:
    """Game-clustered percentile bootstrap: one set of draws (B x K game indices) shared by every estimand of one
    model and readout."""

    def __init__(self, clusters: np.ndarray, B: int = BOOTSTRAP_B, seed: int = RNG_SEED):
        self.clusters = clusters
        self.K = int(clusters.max()) + 1
        self.draws = np.random.default_rng(seed).integers(0, self.K, (B, self.K))

    def sums(self, x: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """(sum over items, per-draw sums, per-draw counts) of x on mask."""
        w = np.where(mask, x, 0.0)
        S = np.bincount(self.clusters, weights=w, minlength=self.K)
        C = np.bincount(self.clusters, weights=mask.astype(float), minlength=self.K)
        return float(w.sum()), S[self.draws].sum(1), C[self.draws].sum(1)


def pct(draws: np.ndarray, level: float) -> list[float]:
    a = (1 - level) / 2
    d = draws[np.isfinite(draws)]
    return [float(np.quantile(d, a)), float(np.quantile(d, 1 - a))] if d.size else [math.nan, math.nan]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def sign_flip_p(d: np.ndarray, clusters: np.ndarray, n_perm: int = PERMUTATIONS, seed: int = RNG_SEED) -> float:
    """Two-sided game-level sign-flip permutation p-value for the mean of d."""
    K = int(clusters.max()) + 1
    S = np.bincount(clusters, weights=d, minlength=K)
    obs = abs(S.sum())
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), (n_perm, K))
    return float((1 + np.sum(np.abs(signs @ S) >= obs - 1e-12)) / (1 + n_perm))


class Readout:
    """Every estimand of one model and readout."""

    def __init__(self, tab: Table, levels: dict[str, float], B: int = BOOTSTRAP_B, seed: int = RNG_SEED,
                 permutations: bool = True, item_share: bool = False):
        self.t, self.levels, self.perm, self.item_share = tab, levels, permutations, item_share
        self.boot = Boot(tab.games, B, seed)
        self.seed = seed

    def has(self, *conds: str) -> bool:
        return all(c in self.t.L for c in conds)

    def mask(self, a: str, b: str, subset: np.ndarray | None = None) -> np.ndarray:
        m = np.isfinite(self.t.L[a]) & np.isfinite(self.t.L[b])
        return m & subset if subset is not None else m

    def diff(self, a: str, b: str) -> np.ndarray:
        return self.t.L[a] - self.t.L[b]

    def nats(self, a: str, b: str, subset: np.ndarray | None = None, level: float = SECONDARY_LEVEL,
             perm: bool = False) -> dict:
        m = self.mask(a, b, subset)
        d = self.diff(a, b)
        s, S, C = self.boot.sums(d, m)
        n = int(m.sum())
        if n == 0:
            return {"n": 0}
        dm = d[m]
        sd = float(dm.std(ddof=1)) if n > 1 else math.nan
        out = {"contrast": f"{a} minus {b}", "n": n, "estimate": s / n, "ci": pct(S / C, level), "level": level,
               "d_z": float(dm.mean() / sd) if sd and sd > 0 else math.nan,
               "delta_p_points": float(100 * (sigmoid(self.t.L[a][m]) - sigmoid(self.t.L[b][m])).mean()),
               "n_games": int(len(np.unique(self.t.games[m])))}
        if self.item_share:  # yes/no readout (section 4 "Also reported"): share of items with L(a) > L(b)
            up = (self.t.L[a] > self.t.L[b]).astype(float)
            su, Su, Cu = self.boot.sums(up, m)
            out["item_share"] = {"estimate": su / n, "ci": pct(Su / Cu, level), "level": level,
                                 "definition": f"share of items with L({a}) > L({b})"}
        if perm and self.perm:
            out["perm_p"] = sign_flip_p(np.where(m, d, 0.0), self.t.games, seed=self.seed)
        return out

    def share(self, num: tuple[str, str], subset: np.ndarray | None, level: float) -> dict:
        """mean(num) / mean(real - swapped) on the same items, the ratio recomputed in each resample."""
        a, b = num
        m = self.mask(a, b, subset) & self.mask(*REF)
        n = int(m.sum())
        if n == 0:
            return {"n": 0, "estimate": math.nan, "ci": [math.nan, math.nan]}
        sn, Sn, _ = self.boot.sums(self.diff(a, b), m)
        sg, Sg, _ = self.boot.sums(self.diff(*REF), m)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = Sn / Sg
        return {"contrast": f"({a} minus {b}) / (real minus swapped)", "n": n, "estimate": sn / sg,
                "ci": pct(r, level), "level": level, "G_same_items": sg / n, "numerator_nats": sn / n}

    def reference(self) -> dict:
        g = self.nats(*REF, level=REFERENCE_RULE["level"], perm=True)
        lo = g["ci"][0]
        g["reference_rule_pass"] = bool(lo > 0 and lo >= REFERENCE_RULE["lower_over_estimate_min"] * g["estimate"])
        g["lower_over_estimate"] = lo / g["estimate"] if g["estimate"] else math.nan
        return g

    def state_clustered(self, num: tuple[str, str], subset: np.ndarray | None, level: float) -> dict:
        """Sensitivity only: the same share with states as clusters."""
        _, inv = np.unique(self.t.states, return_inverse=True)
        sub = Readout(Table(self.t.ids, inv, [], self.t.states, self.t.meta, self.t.L), self.levels,
                      self.boot.draws.shape[0], self.seed, permutations=False)
        return sub.share(num, subset, level)


# ---------------- zones and readings (section 8) ----------------

def zone_index(x: float, bounds: tuple[float, ...]) -> int:
    b0, b1, b2, b3 = bounds
    if x < b0:
        return 0
    if x <= b1:
        return 1
    if x <= b2:
        return 2
    if x <= b3:
        return 3
    return 4


def reading(ci: list[float], bounds: tuple[float, ...]) -> dict:
    lo, hi = ci
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return {"kind": "not determined", "zones": list(ZONES), "label": "not determined"}
    z = list(range(zone_index(lo, bounds), zone_index(hi, bounds) + 1))
    names = [ZONES[i] for i in z]
    if len(z) == 1:
        return {"kind": "decided", "zones": names, "label": names[0]}
    if len(z) == 2:
        return {"kind": "two-zone", "zones": names, "label": f"{names[0]} or {names[1]}"}
    return {"kind": "not determined", "zones": names, "label": "not determined"}


def status_reading(kind: str, reason: str) -> dict:
    return {"kind": kind, "zones": [], "label": kind, "reason": reason}


def robustness(rc: dict, ry: dict) -> str:
    if {rc["kind"], ry["kind"]} & {"not assessable", "share not readable"}:
        return "robustness not assessable"
    if rc["kind"] == ry["kind"] == "decided":
        return "readout-robust" if rc["zones"] == ry["zones"] else "readout-dependent"
    for a, b in ((rc, ry), (ry, rc)):
        if a["kind"] == "decided" and b["kind"] == "two-zone" and a["zones"][0] not in b["zones"]:
            return "readout-dependent"
    return "robustness not determined"


def split_reading(lo_hi_a: list[float], lo_hi_b: list[float]) -> str:
    def sign(ci):
        return 1 if ci[0] > 0 else (-1 if ci[1] < 0 else 0)

    sa, sb = sign(lo_hi_a), sign(lo_hi_b)
    if sa and sb:
        return "same direction" if sa == sb else "opposite directions"
    if sa or sb:
        return "only one side moves: " + ("first side" if sa else "second side")
    return "not determined"


# ---------------- one model, one readout ----------------

def analyse_readout(tab: Table, model: str, readout: str, params: Params, bracket: bool,
                    yn_unreadable: list[str] | None = None, B: int = BOOTSTRAP_B, seed: int = RNG_SEED,
                    secondary: bool = True, permutations: bool = True) -> dict:
    lev = params.decision_level[model]
    bounds = params.zone_bounds
    R = Readout(tab, {}, B, seed, permutations, item_share=(readout == "yn"))
    bad = set(yn_unreadable or []) if readout == "yn" else set()
    out: dict[str, Any] = {"n_items": len(tab.ids), "n_games": int(len(np.unique(tab.games))),
                           "decision_level": lev, "zone_bounds": list(bounds)}
    G = R.reference()
    out["G"] = G
    out["G3_reference_rule"] = {"pass": G["reference_rule_pass"], "lower_over_estimate": G["lower_over_estimate"]}
    ctrl = tab.meta["control"].astype(bool)
    cov = float(ctrl.mean())
    out["control_coverage"] = {"items": int(ctrl.sum()), "share": cov,
                               "partial_coverage": cov < COVERAGE_PARTIAL_BELOW}
    G_unreadable = bool(bad & set(REF))

    def one_share(name: str, spec, level: float, primary: bool) -> dict:
        (a, b), sub = spec
        if not R.has(a, b):
            return {"reading": status_reading("not assessable", "conditions not scored")}
        res = R.share((a, b), ctrl if sub == "control" else None, level)
        res["nats"] = R.nats(a, b, ctrl if sub == "control" else None, level=SECONDARY_LEVEL, perm=primary)
        if sub == "control":
            res["coverage_label"] = "partial coverage" if cov < COVERAGE_PARTIAL_BELOW else "full coverage"
        if bad & {a, b} or G_unreadable:
            res["reading"] = status_reading("not assessable", "G4 yes/no mass failed for a condition used")
        elif not G["reference_rule_pass"]:
            res["reading"] = status_reading("share not readable", "G3 reference rule failed")
        else:
            res["reading"] = reading(res["ci"], bounds)
        if res["reading"]["label"] == "about zero":
            res["about_zero_nats_bound"] = [bounds[0] * G["estimate"], bounds[1] * G["estimate"]]
        return res

    prim = PRIMARIES[model]
    out["primaries"] = {e: one_share(e, SHARES[e], lev, True) for e in prim}
    for e in prim:
        out["primaries"][e]["state_clustered_sensitivity"] = R.state_clustered(SHARES[e][0], ctrl if SHARES[e][1]
                                                                               else None, lev)
    if not secondary:
        return out
    sec = {e: one_share(e, s, SECONDARY_LEVEL, False) for e, s in SHARES.items() if e not in prim}
    out["secondary_shares"] = sec
    for e, unc in UNCONTROLLED_OF.items():
        ctl = out["primaries"].get(e) or sec.get(e)
        u = sec.get(unc)
        if ctl and u and ctl["reading"]["kind"] == u["reading"]["kind"] == "decided" and \
                ctl["reading"]["zones"] != u["reading"]["zones"]:
            ctl["uncontrolled_differs_in_zone"] = True
    a_, w_ = (out["primaries"].get("assert_share") or sec["assert_share"],
              out["primaries"].get("word_share") or sec["word_share"])
    if a_["reading"]["kind"] == w_["reading"]["kind"] == "decided":
        za, zw = ZONES.index(a_["reading"]["zones"][0]), ZONES.index(w_["reading"]["zones"][0])
        out["sentence_comparison"] = ("same zone" if za == zw else
                                      "listed word in a lower zone" if zw < za else "listed word in a higher zone")
    out["splits"] = {}
    for name, (s1, s2) in SPLITS.items():
        if R.has(*s1, *s2):
            n1, n2 = R.nats(*s1, perm=True), R.nats(*s2, perm=True)
            unread = bool(bad & set(s1 + s2))
            out["splits"][name] = {"first": n1, "second": n2,
                                   "first_share_of_G": n1["estimate"] / G["estimate"],
                                   "second_share_of_G": n2["estimate"] / G["estimate"],
                                   "reading": "not assessable" if unread else split_reading(n1["ci"], n2["ci"])}
    out["vs_reference_lines"] = {f"{c} vs {ref}": R.nats(c, ref) for ref in ("neutral", "no_task") if R.has(ref)
                                 for c in CORE + BRACKET if c != ref and R.has(c)}
    strata = {"step0": tab.meta["step0"] == 1, "later": tab.meta["step0"] == 0,
              "later_history_names_x": (tab.meta["step0"] == 0) & (tab.meta["names_x"] == 1),
              "later_history_does_not_name_x": (tab.meta["step0"] == 0) & (tab.meta["names_x"] != 1),
              "lexsem_overlap": tab.meta["lexsem"] == 1, "not_lexsem": tab.meta["lexsem"] != 1}
    for v in sorted(set(tab.meta["verb"])):
        strata[f"verb_{v}"] = tab.meta["verb"] == v
    # section 2's pooled stratum: take against move, heat, cool and clean (as the stored strata take / not_take)
    strata["verb_not_take"] = np.isin(tab.meta["verb"], ("move", "heat", "cool", "clean"))
    out["strata"] = {}
    for sname, sm in strata.items():
        if not sm.any():
            continue
        st = {"n": int(sm.sum()), "G": R.nats(*REF, subset=sm)}
        for e, ((a, b), sub) in SHARES.items():
            if R.has(a, b):
                st[e] = R.share((a, b), sm & ctrl if sub == "control" else sm, SECONDARY_LEVEL)
        out["strata"][sname] = st
    xf = tab.meta["x_first"] == 1
    out["role_by_order"] = {k: R.share(SHARES["role"][0], m, SECONDARY_LEVEL) for k, m in
                            (("x_first", xf), ("y_first", ~xf))}
    if bracket:
        br = {e: one_share(e, s, SECONDARY_LEVEL, False) for e, s in BRACKET_SHARES.items()}
        for name, (s1, s2) in BRACKET_SPLITS.items():
            if R.has(*s1, *s2):
                n1, n2 = R.nats(*s1, perm=True), R.nats(*s2, perm=True)
                br[name] = {"first": n1, "second": n2,
                            "first_share_of_G": n1["estimate"] / G["estimate"],
                            "second_share_of_G": n2["estimate"] / G["estimate"],
                            "reading": ("not assessable" if bad & set(s1 + s2)
                                        else split_reading(n1["ci"], n2["ci"]))}
        rp, sp = out["primaries"]["role"]["reading"], br["single_assertion_pair"]["reading"]
        br["differs_in_zone_from_balanced"] = (rp["kind"] == sp["kind"] == "decided" and rp["zones"] != sp["zones"])
        out["bracket"] = br
    return out


# ---------------- one model, both readouts ----------------

def not_assessable_block(reason: str, model: str) -> dict:
    return {"status": "not assessable", "reason": reason,
            "primaries": {e: {"reading": status_reading("not assessable", reason)} for e in PRIMARIES[model]}}


def analyse_model(rows: list[dict], model: str, params: Params, gate_info: dict, bracket_tier: bool,
                  meta_by_id: dict | None = None, B: int = BOOTSTRAP_B, seed: int = RNG_SEED) -> dict:
    out: dict[str, Any] = {"status": gate_info.get("status"), "reasons": gate_info.get("reasons", []),
                           "readouts": {}}
    bracket_ok = bracket_tier and gate_info.get("bracket", {}).get("status") == "assessable"
    for r in READOUTS:
        st = gate_info["readouts"][r]
        if st["status"] != "assessable":
            out["readouts"][r] = not_assessable_block("; ".join(st["reasons"]), model)
            continue
        tab = table_from_rows(rows, r, meta_by_id)
        if not bracket_ok:
            for c in BRACKET:
                tab.L.pop(c, None)
        res = analyse_readout(tab, model, r, params, bracket_ok, gate_info.get("yn_not_readable_conditions"), B,
                              seed)
        res["status"] = "assessable"
        if bracket_tier and not bracket_ok:
            res["bracket"] = {"status": "not assessable",
                              "reason": "; ".join(gate_info.get("bracket", {}).get("reasons", []))}
        out["readouts"][r] = res
    out["robustness"] = {}
    out["stated"] = {}
    for e in PRIMARIES[model]:
        rc = out["readouts"]["cand"]["primaries"][e]["reading"]
        ry = out["readouts"]["yn"]["primaries"][e]["reading"]
        rob = robustness(rc, ry)
        out["robustness"][e] = rob
        if PRIMARY_READOUT.get(model) == "cand":
            out["stated"][e] = {"reading": rc["label"], "readout": "two-candidate", "robustness": rob}
        elif rob == "readout-robust":
            out["stated"][e] = {"reading": rc["label"], "readout": "both", "robustness": rob}
        else:
            out["stated"][e] = {"reading": None, "listed": {"two-candidate": rc["label"], "yes/no": ry["label"]},
                                "robustness": rob}
    return out


def multi_model_statement(per_model: dict, estimand: str) -> str | None:
    """A statement covering several models only when every named model has the same decided reading."""
    labels = set()
    for m, res in per_model.items():
        s = res["stated"].get(estimand, {})
        if s.get("reading") is None or res["readouts"]["cand"]["primaries"][estimand]["reading"]["kind"] != "decided":
            return None
        labels.add(s["reading"])
    return labels.pop() if len(labels) == 1 else None


# ---------------- per-item file (input of the independent recompute) ----------------

def per_item_rows(rows: list[dict], model: str) -> list[dict]:
    return [{"model": model, "id": r["id"], "game_id": r["game_id"], "cond": r["cond"], "readout": r["readout"],
             "L": r["L"], "control": bool((r.get("mock_meta") or {}).get("control", True))}
            for r in rows if r["set"] == "failure"]


def run(params: Params, out_root: Path, models: list[str], bracket_tier: bool, failures: list[dict],
        successes: list[dict], stored: dict, meta_by_id: dict | None, expected_sha=None, rq1_rows=None,
        B: int = BOOTSTRAP_B, seed: int = RNG_SEED) -> tuple[dict, list[dict]]:
    from .gates import assess

    A = assess(out_root, models, bracket_tier, failures, successes, stored, expected_sha, rq1_rows)
    metrics: dict[str, Any] = {"study": STUDY, "params": params.source, "zone_bounds": list(params.zone_bounds),
                               "bootstrap": {"B": B, "seed": seed, "clusters": "games"},
                               "G0": A["G0"], "models": {}}
    per_item: list[dict] = []
    for m in models:
        info = A["models"][m]
        gate_view = {k: v for k, v in info.items() if k != "rows"}
        if not A["rows"].get(m):
            metrics["models"][m] = {"gates": gate_view, "rescored": info["rescored"], **{"readouts": {
                r: not_assessable_block("; ".join(info["reasons"]), m) for r in READOUTS}}}
            continue
        res = analyse_model(A["rows"][m], m, params, info, bracket_tier, meta_by_id, B, seed)
        res["gates"] = gate_view
        res["rescored"] = info["rescored"]  # read from the model's _r1 jobs (the one G2 rescore; review M2)
        metrics["models"][m] = res
        if info["status"] == "assessable":
            per_item += per_item_rows(A["rows"][m], m)
    assessable = {m: v for m, v in metrics["models"].items() if v.get("stated")}
    metrics["several_models"] = {e: multi_model_statement(assessable, e) for e in ("role",)} if assessable else {}
    return metrics, per_item


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def main(argv: list[str] | None = None) -> int:
    from . import builder as Bd
    from .params import load_params, load_smoke_record
    from .runner import item_hash, messages_sha256

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True)
    ap.add_argument("--a2", required=True)
    ap.add_argument("--out", required=True, help="the copied-off run root (core_<model>/, bracket_<model>/)")
    ap.add_argument("--stored-root", required=True, help="folder holding <G2 target run>/shard_00_of_01/")
    ap.add_argument("--rq1-score", help="run folder rq1_score (descriptive reproduction check)")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--per-item", help="per-item output (not with --g2-only)")
    ap.add_argument("--g2-only", action="store_true",
                    help="G0 completeness and G2 only, no other contrast (the investigation after a failed G2)")
    a = ap.parse_args(argv)
    if not a.g2_only and not a.per_item:
        ap.error("--per-item is required")
    params = load_params(a.params)
    a2 = load_smoke_record(a.a2, params)
    models, items, conds = params.ladder()[a2.tier]
    primary, succ = Bd.load_population()
    ids = set(Bd.frozen_ids())
    fails = [t for t in primary if items == "all" or t["id"] in ids]
    lex = {t["id"] for t in __import__("wf.lexsem", fromlist=["sample"]).sample(primary)}
    meta = {t["id"]: Bd.item_meta(t, lex) for t in fails}
    by = {t["id"]: t for t in fails + succ}
    fl = [{"id": t["id"], "item_hash": item_hash(t), "control": meta[t["id"]]["control"]} for t in fails]
    sl = [{"id": t["id"], "item_hash": item_hash(t)} for t in succ]

    def expected_sha(i, set_, c, r):
        t = by[i]
        m = Bd.success_messages(t, r) if set_ == "success" else Bd.messages(t, c, r, meta[i]["control"])
        return messages_sha256(m) if m is not None else None

    from .params import MODELS
    stored = {m: Path(a.stored_root) / MODELS[m].stored_run / "shard_00_of_01" / "scoring.jsonl" for m in models}
    rq1 = None
    if a.rq1_score:
        rq1 = [json.loads(x) for f in sorted(Path(a.rq1_score).glob("shard_*/scoring.jsonl"))
               for x in open(f)]
    if a.g2_only:
        from .gates import assess

        A = assess(Path(a.out), list(models), conds == "bracket", fl, sl, stored, expected_sha, g2_only=True)
        g2v = {"study": STUDY, "g2_only": True, "G0": A["G0"],
               "models": {m: {k: v for k, v in i.items() if k in ("core_job", "bracket_job", "rescored", "reasons",
                                                                  "status", "gates")} for m, i in A["models"].items()}}
        Path(a.metrics).write_text(json.dumps(g2v, indent=1, sort_keys=True, default=_json_default))
        return 0
    metrics, per_item = run(params, Path(a.out), list(models), conds == "bracket", fl, sl, stored, meta,
                            expected_sha, rq1)
    for r in per_item:
        r["control"] = meta[r["id"]]["control"] is not None
    Path(a.metrics).write_text(json.dumps(metrics, indent=1, sort_keys=True, default=_json_default))
    Path(a.per_item).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in per_item))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
