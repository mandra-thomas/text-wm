"""W3 analysis (notes/research/W3_oracle_info_design.md, sections 6 and 7). CPU only.

    python -m wf.research.w3.analysis --items F --items-sha S --root W3DIR --x2-root X2DIR --commit TAGCOMMIT
        --out W3DIR/analysis [--boot 10000]

Writes metrics.json, report.md and SHA256SUMS into --out. Every number in report.md is read from metrics.json.

Names, for a model and condition c, on the mention-matched failures:
  E_c, PS_c   the goal effect (aligned minus swapped line) in nats and as a shift of P(Yes) = sigmoid(log-odds)
  kappa_T     E_T / E_control, the effect left when the treatment block T states the deciding value, relative to its
              control block; kappap_T the same on the probability scale. kappa_Fi uses the matched "no" line.
  beta_C      E_C / E_L0, the share of the raw-history effect left by a control block; betap_C on the probability scale
  A_c, Pr_c   neutral-line AUC, twins against failures, of the prediction and of the location probe
  GP_r_c      aligned minus swapped line on the probe r ("probe" = location, "placebo") at condition c, failures
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from wf.research.w3 import prompts as P

SEED = 20261211
B_DEFAULT = 10000
ZONES = (-0.25, 0.25, 0.75, 1.25)
ZONE_NAMES = ("reversed", "removed", "partly kept", "kept", "larger")
PRIMARY_LEVEL = 1 - 0.05 / 6   # three primary readings for each of X2's two claim models; fixed, whatever completes
PS_MARGIN = 0.02               # residual probability shift called negligible when its interval lies within +-0.02
GATE_AUC, DEGEN, MASS_MIN = 0.70, (0.95, 0.05), 0.5   # X2's competence gate
READ_F = 0.90                  # failures' location probe at F answered "No" (95% lower bound): the stated value is read
RECOVER, GAP_EQ = 0.80, 0.05
FOLLOW, IGNORE = 0.10, 0.50    # share of failures answered "Yes" at F
WORD_DROP = 0.25
SUBSET_MIN = 30
CONTRASTS = {"K": ("K", "Km"), "Q": ("Q", "Qm"), "F": ("F", "Fm"), "Fi": ("F", "Fi")}
L0_X2 = {"yn_aligned": "aligned", "yn_swapped": "swapped", "yn_absent": "absent"}


# ---------------- loading ----------------

def _rows(p: Path) -> list[dict]:
    if not Path(p).exists():
        return []
    out = []
    for x in Path(p).read_text().splitlines():
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return out


def load_l0(x2_root: Path, model: str, hashes: dict) -> tuple[dict, dict, list[str]]:
    """X2's stored raw-history yes/no scores: (values, masses, problems)."""
    v, m, pr = {}, {}, []
    for r in _rows(Path(x2_root) / "textworld" / "runs" / "chat" / model / "scores.jsonl"):
        if r["condition"] in L0_X2 and r["transition_id"] in hashes:
            if hashes[r["transition_id"]] != r["item_hash"]:
                pr.append(f"{r['transition_id']}: X2 item hash")
                continue
            k = (r["transition_id"], "L0", "pred", L0_X2[r["condition"]])
            if k in v:
                pr.append(f"{k}: duplicate X2 score")
            v[k], m[k] = r["L"], r.get("first_mass")
    return v, m, pr


def check_meta(meta: dict, model: str, want: dict) -> list[str]:
    """The run's own record against what it must be (review W3 implementation, finding 3)."""
    from wf.research import x1

    if not meta:
        return ["no run_meta.json"]
    rev = x1.chat_models()[model].revision
    exp = {"commit": want["commit"], "clean": True, "items_sha256": want["items_sha"], "model": model, "revision": rev,
           "limit": 0, "synthetic": False}
    pr = [f"run_meta {k} {meta.get(k)!r} != {x!r}" for k, x in exp.items() if meta.get(k) != x]
    if "L40S" not in str(meta.get("gpu")):
        pr.append(f"run_meta gpu {meta.get('gpu')!r}")
    if (meta.get("design") or {}).get("sha256") != P.design_record()["sha256"]:
        pr.append("run_meta design record differs")
    return pr


def load_model(root: Path, x2_root: Path, model: str, items: list[dict], want: dict | None = None) -> dict:
    """Values v[(id, cond, readout, line)] = log-odds, masses, prompt tokens and the completeness record. `want`
    ({"commit", "items_sha"}) turns on the provenance check."""
    hashes = {t["id"]: t["item_hash"] for t in items}
    v, m, problems = load_l0(x2_root, model, hashes)
    n: dict = {}
    d = Path(root) / "runs" / model
    for r in _rows(d / "scores.jsonl"):
        k = (r["transition_id"], r["cond"], r["readout"], r["line"])
        if hashes.get(r["transition_id"]) != r["item_hash"]:
            problems.append(f"{k}: item hash")
            continue
        if k in v:
            problems.append(f"{k}: duplicate")
        if not (isinstance(r["L"], (int, float)) and math.isfinite(r["L"])):
            problems.append(f"{k}: not finite")
            continue
        v[k], m[k], n[k] = r["L"], r.get("first_mass"), r.get("n_prompt_tokens")
    expected = {(t["id"], c, rd, ln) for t in items for (c, rd, ln) in P.units(t, model)}
    expected |= {(t["id"], "L0", "pred", ln) for t in items for ln in P.LINES}
    missing = sorted(expected - set(v))
    meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
    if want is not None:
        problems += check_meta(meta, model, want)
    return {"v": v, "mass": m, "ntok": n, "complete": not missing and not problems, "n_missing": len(missing),
            "missing_examples": [list(x) for x in missing[:5]], "problems": problems[:20], "n_problems": len(problems),
            "run_meta": {k: meta.get(k) for k in ("commit", "gpu", "revision", "jobs", "host", "env", "python")}}


# ---------------- numerics ----------------

def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _wauc(pos, wp, neg, wn):
    order = np.argsort(neg, kind="stable")
    sneg, cw = neg[order], np.concatenate([[0.0], np.cumsum(wn[order])])
    lo, hi = np.searchsorted(sneg, pos, "left"), np.searchsorted(sneg, pos, "right")
    den = wp.sum() * wn.sum()
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / den) if den > 0 else float("nan")


def _ratio(a, b):
    return a / b if b != 0 else float("nan")


class Model:
    """Arrays over the pairs (failure i, twin i) for one model."""

    def __init__(self, model: str, v: dict, pairs: list[tuple[dict, dict]], gi: dict[str, int]):
        F, T = [f["id"] for f, _ in pairs], [t["id"] for _, t in pairs]
        col = lambda ids, c, r, ln: np.array([v[(i, c, r, ln)] for i in ids], float)
        self.g = np.array([gi[f["game_id"]] for f, _ in pairs])
        self.conds = ("L0",) + P.pred_conds(model)
        self.fa = {c: col(F, c, "pred", "aligned") for c in self.conds}
        self.fs = {c: col(F, c, "pred", "swapped") for c in self.conds}
        self.fn = {c: col(F, c, "pred", "absent") for c in self.conds}
        self.tn = {c: col(T, c, "pred", "absent") for c in self.conds}
        self.pf = {c: col(F, c, "probe", "absent") for c in P.PROBE_CONDS}
        self.pt = {c: col(T, c, "probe", "absent") for c in P.PROBE_CONDS}
        self.gp = {}
        if model not in P.SECONDARY_MODELS:
            for c in P.GOAL_PROBE_CONDS:
                for r in ("probe", "placebo"):
                    self.gp[(c, r)] = (col(F, c, r, "aligned"), col(F, c, r, "swapped"))
        self.known = self.pf["L0"] < 0      # the failure's raw-history location probe answers "No" (correct)
        self.mid = (np.abs(self.fn["F"]) <= 10) & (np.abs(self.fn["Fm"]) <= 10)  # away from saturation at F and Fm

    def stats(self, wg: np.ndarray) -> dict:
        w = wg[self.g].astype(float)
        n = w.sum()
        avg = lambda x: float((w * x).sum() / n)
        out: dict[str, float] = {}
        E, PS = {}, {}
        for c in self.conds:
            a, s = self.fa[c], self.fs[c]
            gd = a - s
            E[c], PS[c] = avg(gd), avg(_sig(a) - _sig(s))
            sd = math.sqrt(max(avg((gd - E[c]) ** 2) * n / (n - 1), 0.0))
            up, down = (a > 0) & (s <= 0), (s > 0) & (a <= 0)
            out.update({f"E_{c}": E[c], f"PS_{c}": PS[c], f"dz_{c}": E[c] / sd if sd > 0 else float("nan"),
                        f"to_success_{c}": avg(up), f"to_failure_{c}": avg(down),
                        f"A_{c}": _wauc(self.tn[c], w, self.fn[c], w), f"posF_{c}": avg(self.fn[c] > 0),
                        f"posT_{c}": avg(self.tn[c] > 0), f"neutral_{c}": avg(self.fn[c]),
                        f"total_{c}": _ratio(E[c], E["L0"]), f"totalp_{c}": _ratio(PS[c], PS["L0"])})
        for k, (tr, ct) in CONTRASTS.items():
            if tr in E and ct in E:
                out[f"kappa_{k}"], out[f"kappap_{k}"] = _ratio(E[tr], E[ct]), _ratio(PS[tr], PS[ct])
                out[f"beta_{ct}"], out[f"betap_{ct}"] = _ratio(E[ct], E["L0"]), _ratio(PS[ct], PS["L0"])
                out[f"info_{k}"], out[f"infop_{k}"] = E[ct] - E[tr], PS[ct] - PS[tr]
        for c in ("FR", "Fonly"):
            if c in E:
                out[f"rho_{c}"], out[f"rhop_{c}"] = _ratio(E[c], E["F"]), _ratio(PS[c], PS["F"])
        for c in P.PROBE_CONDS:
            out[f"Pr_{c}"] = _wauc(self.pt[c], w, self.pf[c], w)
            out[f"probe_acc_fail_{c}"], out[f"probe_acc_twin_{c}"] = avg(self.pf[c] < 0), avg(self.pt[c] > 0)
        out["probe_drop_F"] = avg(self.pf["Fm"] - self.pf["F"])  # stating the value lowers failures' location log-odds
        for (c, r), (a, s) in self.gp.items():
            gd, pd_ = avg(a - s), avg(_sig(a) - _sig(s))
            out[f"GP_{r}_{c}"], out[f"GPp_{r}_{c}"], out[f"GPl_{r}_{c}"] = gd, pd_, avg((a + s) / 2)
            out[f"GPr_{r}_{c}"], out[f"GPrp_{r}_{c}"] = _ratio(gd, E[c]), _ratio(pd_, PS[c])
        out["gap_probe_pred_L0"] = out["Pr_L0"] - out["A_L0"]
        for c in ("Q", "F"):
            out[f"gain_A_{c}"] = out[f"A_{c}"] - out["A_L0"]
        out["gain_A_FR"] = out["A_FR"] - out["A_F"]
        out["gain_posF_FR"] = out["posF_F"] - out["posF_FR"]
        if "Fi" in E:
            out["word_drop"] = out["posT_F"] - out["posT_Fi"]
        for lab, msk in (("known", self.known), ("unknown", ~self.known)):
            for c in ("L0", "F"):
                out[f"E_{c}_{lab}"] = self._sub(w, msk, self.fa[c] - self.fs[c])
        out["kappa_F_mid"] = _ratio(self._sub(w, self.mid, self.fa["F"] - self.fs["F"]),
                                    self._sub(w, self.mid, self.fa["Fm"] - self.fs["Fm"]))
        return out

    @staticmethod
    def _sub(w, msk, x):
        wk = w * msk
        return float((wk * x).sum() / wk.sum()) if msk.sum() >= SUBSET_MIN and wk.sum() > 0 else float("nan")


def bootstrap(models: dict[str, Model], n_games: int, b: int, seed: int = SEED) -> dict:
    """One world-cluster bootstrap, the same resampled worlds for every model and quantity."""
    est = {k: m.stats(np.ones(n_games)) for k, m in models.items()}
    rng = np.random.default_rng(seed)
    draws = {k: {q: np.empty(b) for q in est[k]} for k in models}
    for i in range(b):
        wg = rng.multinomial(n_games, np.full(n_games, 1 / n_games)).astype(float)
        for k, m in models.items():
            for q, x in m.stats(wg).items():
                draws[k][q][i] = x
    return {k: {q: {"est": est[k][q], "draws": draws[k][q]} for q in est[k]} for k in models}


def ci(d: np.ndarray, level: float) -> list[float]:
    """Percentile interval; undefined (NaN) when more than 1% of the draws are."""
    f = d[np.isfinite(d)]
    if len(f) < 0.99 * len(d) or len(f) < 10:
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(f, a)), float(np.quantile(f, 1 - a))]


# ---------------- readings ----------------

def zone(iv) -> str:
    lo, hi = iv
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not read: undefined interval"
    i, j = (sum(x >= z for z in ZONES) for x in (lo, hi))
    return ZONE_NAMES[i] if i == j else "undecided (" + " / ".join(ZONE_NAMES[i:j + 1]) + ")"


def both(z_nats: str, z_prob: str) -> str:
    """One label only when the log-odds and probability scales agree; otherwise both are shown."""
    if z_nats.startswith("not read"):
        return z_nats
    if z_prob.startswith("not read"):
        return z_prob
    return z_nats if z_nats == z_prob and z_nats in ZONE_NAMES else f"not determined (nats: {z_nats}; probability: {z_prob})"


def share_reading(q: dict, key: str, den: str, key_iv: str) -> str:
    """Reading of kappa_/beta_ key on both scales. `den` is the denominator condition; its effect must be above zero."""
    if not (q[f"E_{den}"][key_iv][0] > 0 and q[f"PS_{den}"][key_iv][0] > 0):
        return f"not read: no goal effect above zero in the denominator ({den})"
    name, c = key.split("_", 1)
    return both(zone(q[key][key_iv]), zone(q[f"{name}p_{c}"][key_iv]))


def block_reading(q: dict, ctrl: str, key_iv: str) -> str:
    """What a control block alone leaves of the raw-history effect, on both scales: "removed", "shrunk" (less than
    three quarters left), "kept" (at least three quarters left) or not determined."""
    if not (q["E_L0"][key_iv][0] > 0 and q["PS_L0"][key_iv][0] > 0):
        return "not read: no goal effect at the raw history"
    ivs = (q[f"beta_{ctrl}"][key_iv], q[f"betap_{ctrl}"][key_iv])
    if not all(math.isfinite(x) for iv in ivs for x in iv):
        return "not read: undefined interval"
    if all(zone(iv) == "removed" for iv in ivs):
        return "removed"
    if all(hi < 0.75 for _, hi in ivs):
        return "shrunk"
    if all(lo >= 0.75 for lo, _ in ivs):
        return "kept"
    return "not determined"


def resid_reading(iv) -> str:
    lo, hi = iv
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not read: undefined interval"
    if -PS_MARGIN <= lo and hi <= PS_MARGIN:
        return "negligible (within 0.02)"
    if lo > 0:
        return "present"
    if hi < 0:
        return "reversed"
    return "not determined"


def specificity(q: dict, r: str, key_iv: str) -> str:
    """Does the task line also move the probe r ("probe" location, "placebo") at F? As a share of the goal effect."""
    ivs = (q[f"GPr_{r}_F"][key_iv], q[f"GPrp_{r}_F"][key_iv])
    if not (q["E_F"][key_iv][0] > 0 and q["PS_F"][key_iv][0] > 0):
        return "not read"
    if all(math.isfinite(x) for iv in ivs for x in iv):
        if all(-0.25 < lo and hi < 0.25 for lo, hi in ivs):
            return "does not move with the line"
        if any(lo > 0.25 for lo, _ in ivs):
            return "moves with the line"
    return "not determined"


def account(kappa: str, beta: str, placebo: str, probe: str, resid: str, kfi: str) -> str:
    """Design section 6, the outcome-to-interpretation table, exhaustively."""
    if kappa.startswith("not read: no goal effect"):
        return ("the block alone removes the goal effect; the deciding value cannot be read" if beta == "removed"
                else "not determined (" + kappa + ")")
    caveat = (("; but against the matched 'no' line the effect is " + kfi + ", so a 'no' in the list, not the location, "
               "may produce the change") if kfi in ("kept", "larger") else "")
    if kappa == "removed":
        return "stating the deciding value removes the goal effect" + caveat
    if kappa == "reversed":
        return "stating the deciding value reverses the goal effect"
    if kappa == "partly kept":
        return ("stating the deciding value removes part of the goal effect (a uniform drop in the answers can also "
                "produce this: compare the neutral log-odds with and without the value)" + caveat)
    if kappa.startswith("not determined") and resid.startswith("negligible"):
        return ("the task line no longer moves the predicted probability (within 0.02); whether it still moves the "
                "log-odds is shown separately; the kept share is " + kappa)
    if kappa.startswith("not determined") and resid == "present":
        return "a residual effect remains; its share depends on the scale or is not determined: " + kappa
    if kappa not in ("kept", "larger"):
        return "not determined (" + kappa + ")"
    if beta in ("removed", "shrunk"):
        return "the block shrinks the goal effect by itself; the deciding value removes nothing further"
    if beta != "kept":
        return "the deciding value removes nothing beyond the block; the block's own share is not determined"
    out = "neither the block nor the deciding value removes the goal effect"
    moves = [n for n, x in (("the placebo answer", placebo), ("the location answer", probe)) if x.startswith("moves")]
    if moves:
        return out + "; the line also moves " + " and ".join(moves) + ", so it is not specific to the outcome question"
    if placebo.startswith("does not") and probe.startswith("does not"):
        return out + "; no shift above a quarter of it was detected on two other questions"
    return out + "; whether the line moves other answers as well is not determined"


def failure_modes(q: dict, mass: dict) -> dict:
    """Exploratory, per model, from 95% intervals (design section 7). The location probe is cue-confounded."""
    iv = lambda k: q[k]["ci95"]
    pm = all(mass[f"{c}|probe"]["ok"] for c in ("L0", "F"))
    read_f = pm and iv("probe_acc_fail_F")[0] >= READ_F
    if not pm:
        state = "not read: probe mass"
    elif iv("Pr_L0")[0] >= RECOVER:
        state = "the location answer discriminates at the raw history (cue-confounded: the state is available, by whatever route)"
    elif iv("Pr_L0")[1] < RECOVER and read_f:
        state = "information loss: the location answer does not discriminate at the raw history, and is right when stated"
    else:
        state = "not determined"
    gap = iv("gap_probe_pred_L0")
    if not state.startswith("the location answer"):
        retr = "not read: needs the location answer to discriminate at the raw history"
    elif gap[0] > 0 and (iv("gain_A_Q")[0] > 0 or iv("gain_A_F")[0] > 0):
        retr = "retrieval failure: the location answer is better than the prediction, and a focused block improves the prediction"
    elif gap[1] <= GAP_EQ:
        retr = "no retrieval gap: the prediction discriminates as well as the location answer, within 0.05 AUC"
    else:
        retr = "not determined"
    if not read_f:
        app = "not read: the stated value is not reliably read back"
    elif iv("posF_F")[0] > IGNORE:
        app = "application failure: the stated value is read back but most failures are still answered Yes"
        app += "; stating the rule lowers that share" if iv("gain_posF_FR")[0] > 0 else ""
    elif iv("posF_F")[1] <= FOLLOW and iv("posT_F")[0] >= IGNORE:
        app = "the prediction follows the stated values"
    else:
        app = "not determined"
    out = {"state": state, "retrieval": retr, "application": app}
    if "word_drop" in q:
        out["word_reading"] = ("any unmet listed line lowers predicted success on twins, the location or not"
                               if iv("word_drop")[0] > WORD_DROP else
                               "a 'no' on another listed line does not lower predicted success on twins by more than 0.25"
                               if iv("word_drop")[1] <= WORD_DROP else "not determined")
    return out


def mass_check(mass: dict, items: list[dict], model: str) -> dict:
    """Median yes-plus-no mass, at least 0.5 under every scored line (X2's rule for L0: aligned and neutral)."""
    ids = {t["id"] for t in items}
    by: dict = {}
    for (i, c, r, ln), x in mass.items():
        if i in ids and x is not None and not (c == "L0" and r == "pred" and ln == "swapped"):
            by.setdefault(f"{c}|{r}", {}).setdefault(ln, []).append(x)
    return {k: {"median_by_line": (md := {ln: float(np.median(v)) for ln, v in d.items()}),
                "ok": all(x >= MASS_MIN for x in md.values())} for k, d in sorted(by.items())}


def competence(bs: dict, c: str, mass_ok: bool) -> dict:
    a, pf, pt = (bs[f"{k}_{c}"]["est"] for k in ("A", "posF", "posT"))
    return {"auc_neutral": a, "pos_on_failures": pf, "pos_on_twins": pt,
            "pass": bool(a >= GATE_AUC and pf <= DEGEN[0] and pt >= DEGEN[1] and mass_ok)}


def claim_set(x2_l0: dict[str, tuple], pairs) -> dict:
    """X2's yes/no gate on X2's stored raw-history scores, for every model whether or not its W3 run finished."""
    from wf.research import x1

    out = {}
    for m, (v, ms, _) in x2_l0.items():
        vals = {"yn": {(i, ln): x for (i, _c, _r, ln), x in v.items()},
                "yn_mass": {(i, ln): x for (i, _c, _r, ln), x in ms.items()}}
        c = x1.competence(vals, pairs).get("yn")
        out[m] = c if c else {"pass": False}
    return out


def analyse(items: list[dict], data: dict[str, dict], gate_l0: dict[str, dict], b: int = B_DEFAULT,
            seed: int = SEED) -> dict:
    """`gate_l0`: model -> X2's competence record (claim_set). Primary readings are for X2's two claim models; the
    simultaneous level is fixed at six readings."""
    pairs = P.pairs(items)
    games = sorted({f["game_id"] for f, _ in pairs})
    gi = {g: i for i, g in enumerate(games)}
    models = {m: Model(m, d["v"], pairs, gi) for m, d in data.items() if d["complete"]}
    claim = [m for m, c in gate_l0.items() if c.get("pass")]
    out: dict = {"n_pairs": len(pairs), "n_worlds": len(games), "primary_level": PRIMARY_LEVEL, "claim_set": claim,
                 "claim_gate": gate_l0, "claim_set_as_designed": set(claim) == set(P.PRIMARY_MODELS),
                 "completeness": {m: {k: x for k, x in d.items() if k not in ("v", "mass", "ntok")} for m, d in data.items()},
                 "models_complete": list(models), "cue_only_auc": cue_auc(pairs), "boot": b, "seed": seed}
    if not models:
        return {**out, "per_model": {}, "outcome": "no complete model"}
    bs = bootstrap(models, len(games), b, seed)
    per = {}
    for m in models:
        mass = mass_check(data[m]["mass"], items, m)
        q = {k: {"est": d["est"], "ci95": ci(d["draws"], 0.95), "ci_primary": ci(d["draws"], PRIMARY_LEVEL)}
             for k, d in bs[m].items()}
        conds = models[m].conds
        comp = {c: competence(bs[m], c, mass[f"{c}|pred"]["ok"]) for c in conds}
        ok = lambda *cs: all(mass[f"{c}|pred"]["ok"] for c in cs)
        rec = {"quantities": q, "mass": mass, "competence": comp, "in_claim_set": m in claim,
               "failure_modes": failure_modes(q, mass)}
        rd: dict = {}
        if m in claim and m in P.PRIMARY_MODELS:
            lv = "ci_primary"
            if not ok("F", "Fm"):
                rd["kappa_F"] = "not read: readout mass"
            elif not (mass["F|probe"]["ok"] and q["probe_acc_fail_F"]["ci95"][0] >= READ_F):
                rd["kappa_F"] = "not read: the stated value is not reliably read back (location probe at F)"
            else:
                rd["kappa_F"] = share_reading(q, "kappa_F", "Fm", lv)
            rd["kappa_K"] = share_reading(q, "kappa_K", "Km", lv) if ok("K", "Km") else "not read: readout mass"
            rd["PS_F"] = resid_reading(q["PS_F"][lv]) if ok("F") else "not read: readout mass"
            beta = block_reading(q, "Fm", lv) if ok("Fm", "L0") else "not read: readout mass"
            spec = {r: (specificity(q, r, lv) if mass[f"F|{r}"]["ok"] else "not determined") for r in ("placebo", "probe")}
            kfi = share_reading(q, "kappa_Fi", "Fi", lv) if ok("F", "Fi") else "not read: readout mass"
            kq = share_reading(q, "kappa_Q", "Qm", lv) if ok("Q", "Qm") else "not read: readout mass"
            rec["interpretation"] = {"block_share_beta_Fm": beta, "placebo": spec["placebo"], "location": spec["probe"],
                                     "matched_no_line": kfi, "sufficient_statistics_kappa_Q": kq,
                                     "controls_agree": ("not informative" if kfi.startswith("not read") or
                                                        rd["kappa_F"].startswith("not read") else kfi == rd["kappa_F"]),
                                     "account": account(rd["kappa_F"], beta, spec["placebo"], spec["probe"], rd["PS_F"],
                                                        kfi)}
        rec["readings_primary"] = rd
        sec = {}
        for key, den, num in (("kappa_Q", "Qm", "Q"), ("kappa_Fi", "Fi", "F"), ("beta_Km", "L0", "Km"),
                              ("beta_Qm", "L0", "Qm"), ("beta_Fm", "L0", "Fm"), ("beta_Fi", "L0", "Fi"),
                              ("rho_FR", "F", "FR"), ("rho_Fonly", "F", "Fonly")):
            if key in q:
                sec[key] = share_reading(q, key, den, "ci95") if ok(den, num) else "not read: readout mass"
        rec["readings_secondary"] = sec
        rec["prompt_tokens_mean"] = {c: _mean([x for (_i, cc, r, _l), x in data[m]["ntok"].items()
                                               if cc == c and r == "pred" and x is not None]) for c in P.pred_conds(m)}
        rec["n_known"], rec["n_mid"] = int(models[m].known.sum()), int(models[m].mid.sum())
        per[m] = rec
    out["per_model"] = per
    out["outcome"] = "read" if any(r["readings_primary"] for r in per.values()) else "no complete claim model"
    return out


def _mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def cue_auc(pairs) -> dict:
    """Cue-only baseline: does the last observation name the receptacle H? Twins against failures."""
    from wf.research.w3.state import parse_action, turns

    def cue(t):
        h = parse_action(t["action"])[2]
        tu = turns(t["history_text"])
        last = "\n".join(tu[-1][1]) if tu else t["history_text"]
        return 1.0 if re.search(rf"\b{re.escape(h)}\b", last) else 0.0

    f, t = np.array([cue(a) for a, _ in pairs]), np.array([cue(b) for _, b in pairs])
    one = np.ones(len(f))
    return {"auc": _wauc(t, one, f, one), "share_twins_cued": float(t.mean()), "share_failures_cued": float(f.mean())}


def reproduction(root: Path, x2_root: Path, model: str) -> dict:
    """The smoke's raw-history scores against X2's stored ones."""
    sm = {(r["transition_id"], r["line"]): r["L"] for r in _rows(Path(root) / "smoke" / model / "scores.jsonl")
          if r.get("cond") == "L0" and r.get("readout") == "pred"}
    x2 = {(r["transition_id"], L0_X2[r["condition"]]): r["L"]
          for r in _rows(Path(x2_root) / "textworld" / "runs" / "chat" / model / "scores.jsonl") if r["condition"] in L0_X2}
    diffs = [abs(sm[k] - x2[k]) for k in sm if k in x2]
    return {"n": len(diffs), "n_smoke": len(sm), "max_abs": max(diffs) if diffs else float("nan")}


# ---------------- report ----------------

COND_WORDS = {"L0": "raw history", "K": "history + structured known state",
              "Km": "... with the agent's room not stated", "Q": "history + sufficient statistics",
              "Qm": "... with the agent's room not stated", "F": "history + deciding conditions",
              "Fm": "... with the location answer not stated", "Fi": "... with a matched 'no' line in its place",
              "FR": "history + deciding conditions + the rule", "Fonly": "deciding conditions, no history"}
PRIMARY_WORDS = {"kappa_F": "share of the goal effect left when the deciding conditions are stated, against the same "
                            "block with the location answer not stated",
                 "kappa_K": "share left when the structured state is given, against the same block with the agent's room "
                            "not stated"}


def _f(x, nd=2):
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


def _iv(d, k="ci95", nd=2):
    return f"{_f(d['est'], nd)} ({_f(d[k][0], nd)} to {_f(d[k][1], nd)})"


def report(met: dict) -> str:
    L = ["# W3 report: oracle information and the task-line effect (generated from metrics.json)", "",
         f"Exploratory study with a pre-specified primary family. {met['n_pairs']} pairs (mention-matched failure and "
         f"success twin) from {met['n_worlds']} worlds; world bootstrap, {met['boot']} resamples. Claim set (X2's gate): "
         f"{', '.join(met['claim_set']) or 'none'}. Outcome: {met['outcome']}.", ""]
    if met.get("synthetic"):
        L += ["**SYNTHETIC DATA. Not a result.**", ""]
    if not met["claim_set_as_designed"]:
        L += ["**The claim set differs from the design's; readings need checking.**", ""]
    gate = met.get("gate") or {}
    for m, d in met["completeness"].items():
        if not d["complete"]:
            why = ("not run (the smoke gate did not release the secondary models)"
                   if m in P.SECONDARY_MODELS and gate.get("run_secondary") is False else
                   f"incomplete: {d['n_missing']} scores missing, {d['n_problems']} problems {d['problems'][:3]}")
            L.append(f"- {m}: {why}; not analysed.")
    c = met["cue_only_auc"]
    L += ["", f"Cue-only baseline (the last observation names the receptacle): AUC {_f(c['auc'])}. Competence and "
          "location-probe AUCs therefore show what the answers do, not that the model tracks state.", ""]
    for m, r in met["per_model"].items():
        q = r["quantities"]
        L += [f"## {m}" + ("" if r["in_claim_set"] else " (secondary: fails X2's gate on the raw history)"), ""]
        if r["readings_primary"]:
            rd = r["readings_primary"]
            L += [f"Primary readings (simultaneous {met['primary_level'] * 100:.2f}% intervals; a share gets a label only if "
                  "the log-odds and probability scales agree):", ""]
            for k, txt in PRIMARY_WORDS.items():
                kp = k.replace("kappa_", "kappap_")
                L.append(f"- {txt}: {_iv(q[k], 'ci_primary')} in nats, {_iv(q[kp], 'ci_primary')} in probability: **{rd[k]}**")
            L.append(f"- residual shift in P(Yes) with the deciding conditions stated: {_iv(q['PS_F'], 'ci_primary', 3)}: "
                     f"**{rd['PS_F']}**")
            ip = r["interpretation"]
            L += ["", f"Interpretation by the fixed table: **{ip['account']}**. (Block alone against the raw history: "
                  f"{ip['block_share_beta_Fm']}, {_iv(q['beta_Fm'], 'ci_primary')} in nats; placebo answer: {ip['placebo']}; "
                  f"location answer: {ip['location']}; against the matched 'no' line: {ip['matched_no_line']}; kept share "
                  f"for the sufficient statistics: {ip['sufficient_statistics_kappa_Q']}.) The structured-state reading is "
                  "reported on its own.", "",
                  f"Mean neutral log-odds on failures: {_f(q['neutral_F']['est'])} with the location answer stated, "
                  f"{_f(q['neutral_Fm']['est'])} not stated.", ""]
        L += ["| Condition | Goal effect, nats | Standardized | Shift in P(Yes) | Failures flipped to success / to failure | "
              "Mean neutral log-odds on failures | Neutral AUC | Failures / twins answered Yes | Location probe AUC; "
              "failures, twins right | Tokens |", "|" + "---|" * 10]
        for c in P.CONDS:
            if f"E_{c}" not in q:
                continue
            pr = (f"{_iv(q[f'Pr_{c}'])}; {_f(q[f'probe_acc_fail_{c}']['est'])}, {_f(q[f'probe_acc_twin_{c}']['est'])}"
                  if f"Pr_{c}" in q else "")
            L.append(f"| {COND_WORDS[c]} | {_iv(q[f'E_{c}'])} | {_iv(q[f'dz_{c}'])} | {_iv(q[f'PS_{c}'], nd=3)} | "
                     f"{_iv(q[f'to_success_{c}'], nd=3)} / {_iv(q[f'to_failure_{c}'], nd=3)} | {_f(q[f'neutral_{c}']['est'])} | "
                     f"{_iv(q[f'A_{c}'])} | {_f(q[f'posF_{c}']['est'])} / {_f(q[f'posT_{c}']['est'])} | {pr} | "
                     f"{_f(r['prompt_tokens_mean'].get(c), 0)} |")
        L += ["", "Exploratory shares (95% intervals, nats; the label needs both scales):", ""]
        L += [f"- {k}: {_iv(q[k])}: {v}" for k, v in r["readings_secondary"].items()]
        if "GP_placebo_F" in q:
            L += ["", "Task-line shift on other questions, failures (nats): location answer "
                  f"{_iv(q['GP_probe_F'])} with the location stated, {_iv(q['GP_probe_Fm'])} not stated; placebo answer "
                  f"{_iv(q['GP_placebo_F'])} and {_iv(q['GP_placebo_Fm'])}. Mean log-odds of those answers with the location "
                  f"stated (a strongly negative one can hide a shift): {_f(q['GPl_probe_F']['est'])} and "
                  f"{_f(q['GPl_placebo_F']['est'])}."]
        L += ["", f"Away from saturation (neutral log-odds within 10 at both; {r['n_mid']} failures): share "
              f"{_iv(q['kappa_F_mid'])}. By whether the model's own raw-history location answer is right ({r['n_known']} "
              f"failures): raw-history effect {_iv(q['E_L0_known'])} against {_iv(q['E_L0_unknown'])} elsewhere.", "",
              f"Stating the location lowers failures' neutral location log-odds by {_iv(q['probe_drop_F'])} nats.", "",
              "Failure modes (exploratory):", ""] + [f"- {k}: {v}" for k, v in r["failure_modes"].items()] + [""]
        bad = [k for k, x in r["mass"].items() if not x["ok"]]
        if bad:
            L += [f"Yes/no mass below 0.5 in: {', '.join(bad)}.", ""]
    return "\n".join(L) + "\n"


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "draws"}
    if isinstance(o, (list, tuple)):
        return [_strip(x) for x in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    return int(o) if isinstance(o, np.integer) else o


def write(out_dir: Path, met: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    met = _strip(met)
    (out_dir / "metrics.json").write_text(json.dumps(met, indent=1) + "\n")
    (out_dir / "report.md").write_text(report(met))
    (out_dir / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out_dir / f).read_bytes()).hexdigest()}  {f}\n"
                                                for f in ("metrics.json", "report.md")))


def main(argv=None) -> int:
    from wf.research import x1
    from wf.research.w3.frozen import check

    ap = argparse.ArgumentParser(prog="wf.research.w3.analysis")
    for k in ("--items", "--items-sha", "--root", "--x2-root", "--commit", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--boot", type=int, default=B_DEFAULT)
    a = ap.parse_args(argv)
    check(Path(a.items), Path(a.x2_root))
    all_items = x1.load_items(a.items, a.items_sha)
    items = P.scored(all_items)
    hashes = {t["id"]: t["item_hash"] for t in items}
    l0 = {m: load_l0(Path(a.x2_root), m, hashes) for m in P.MODELS}
    data = {m: load_model(Path(a.root), Path(a.x2_root), m, items, {"commit": a.commit, "items_sha": a.items_sha})
            for m in P.MODELS}
    met = analyse(items, data, claim_set(l0, P.pairs(items)), a.boot)
    gp = Path(a.root) / "gates" / "gate.json"
    met["gate"] = json.loads(gp.read_text()) if gp.exists() else None
    met["reproduction_smoke"] = {m: reproduction(Path(a.root), Path(a.x2_root), m) for m in P.MODELS}
    met["provenance"] = {**x1.provenance(), "tag_commit": a.commit, "items_sha256": a.items_sha, "design": P.design_record()}
    write(Path(a.out), met)
    print(f"W3 analysis written to {a.out}: outcome {met['outcome']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
