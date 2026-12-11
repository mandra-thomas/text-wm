"""W3 analysis (notes/research/W3_oracle_info_design.md, sections 5 to 8). CPU only.

    python -m wf.research.w3.analysis --items F --items-sha S --root W3DIR --x2-root X2DIR --out W3DIR/analysis
        [--boot 2000]

Writes metrics.json, report.md and SHA256SUMS into --out. Every number in report.md is read from metrics.json.

Names (design section 5). For a model and condition c, on the mention-matched failures:
  g_c      per item, yes/no log-odds (nats) under the aligned line minus under the swapped line (the goal effect)
  E_c      mean of g_c; dz_c = E_c / SD(g_c)
  kappa_F  E_F / E_Fm   share of the goal effect left when the deciding facts are stated, relative to the same block
                        without the deciding value (primary); kappa_K = E_K / E_Km (primary); kappa_Q (secondary)
  beta_c   E_cm / E_L0  share left by the block without its deciding value (length, layout, re-mention)
  A_c      neutral-line AUC of the prediction, twins against failures; Pr_c the same for the retrieval probe
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from wf.research.w3 import prompts as P

SEED = 20261211
B_DEFAULT = 2000
ZONES = (0.25, 0.75, 1.25)
ZONE_NAMES = ("removed", "partly kept", "kept", "larger")
DZ_MARGIN = 0.10           # residual "present" when the interval's lower end exceeds +0.10 (X1's C1 margin)
GATE_AUC, DEGEN = 0.70, (0.95, 0.05)   # X2's competence gate (x1.COMPETENCE_AUC, x1.DEGENERATE)
MASS_MIN = 0.5             # X2's median yes-plus-no mass
READ_PROBE_F = 0.90        # the stated fact is read: probe AUC at F at least 0.90
RECOVER, APPLY = 0.80, 0.90
GAP_EQ = 0.05
KNOWN_MIN = 30
PRIMARY = ("kappa_F", "kappa_K", "resid_dz_F")
L0_X2 = {"yn_aligned": "aligned", "yn_swapped": "swapped", "yn_absent": "absent"}


# ---------------- loading ----------------

def _rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for x in p.read_text().splitlines():
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    return out


def load_model(root: Path, x2_root: Path, model: str, items: list[dict]) -> dict:
    """Values v[(id, cond, readout, line)] = L, mass m[...] and prompt tokens n[...]; L0 predictions from X2's stored
    scores. Returns also the completeness record."""
    hashes = {t["id"]: t["item_hash"] for t in items}
    v, m, n, problems = {}, {}, {}, []
    for r in _rows(Path(root) / "runs" / model / "scores.jsonl"):
        if hashes.get(r["transition_id"]) != r["item_hash"]:
            problems.append(f"{r['transition_id']}: hash")
            continue
        k = (r["transition_id"], r["cond"], r["readout"], r["line"])
        if k in v:
            problems.append(f"{k}: duplicate")
        if not (isinstance(r["L"], (int, float)) and math.isfinite(r["L"])):
            problems.append(f"{k}: not finite")
            continue
        v[k], m[k], n[k] = r["L"], r.get("first_mass"), r.get("n_prompt_tokens")
    for r in _rows(Path(x2_root) / "textworld" / "runs" / "chat" / model / "scores.jsonl"):
        if r["condition"] in L0_X2 and r["transition_id"] in hashes:
            if hashes[r["transition_id"]] != r["item_hash"]:
                problems.append(f"{r['transition_id']}: X2 hash")
                continue
            k = (r["transition_id"], "L0", "pred", L0_X2[r["condition"]])
            v[k], m[k] = r["L"], r.get("first_mass")
    want = {(t["id"], c, rd, ln) for t in items for (c, rd, ln) in P.units(t)}
    want |= {(t["id"], "L0", "pred", ln) for t in items for ln in (P.LINES if t["item_set"] == "mfail" else ("absent",))}
    missing = sorted(want - set(v))
    return {"v": v, "mass": m, "ntok": n, "complete": not missing and not problems, "n_missing": len(missing),
            "missing_examples": [list(x) for x in missing[:5]], "problems": problems[:20], "n_problems": len(problems)}


# ---------------- per-pair arrays ----------------

class Model:
    """Arrays over the pairs (failure i, twin i) for one model."""

    def __init__(self, data: dict, pairs: list[tuple[dict, dict]], gi: dict[str, int]):
        v = data["v"]
        self.g = np.array([gi[f["game_id"]] for f, _ in pairs])
        self.fa, self.fs, self.fn, self.tn, self.pf, self.pt = {}, {}, {}, {}, {}, {}
        for c in P.CONDS:
            self.fa[c] = np.array([v[(f["id"], c, "pred", "aligned")] for f, _ in pairs])
            self.fs[c] = np.array([v[(f["id"], c, "pred", "swapped")] for f, _ in pairs])
            self.fn[c] = np.array([v[(f["id"], c, "pred", "absent")] for f, _ in pairs])
            self.tn[c] = np.array([v[(t["id"], c, "pred", "absent")] for _, t in pairs])
        for c in P.PROBE_CONDS:
            self.pf[c] = np.array([v[(f["id"], c, "probe", "absent")] for f, _ in pairs])
            self.pt[c] = np.array([v[(t["id"], c, "probe", "absent")] for _, t in pairs])
        self.known = self.pf["L0"] < 0  # the failure's own L0 probe answers "No" (correct) under the neutral line

    def stats(self, wg: np.ndarray) -> dict:
        w = wg[self.g].astype(float)
        out: dict[str, float] = {}
        sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
        n = w.sum()
        E = {}
        for c in P.CONDS:
            gd = self.fa[c] - self.fs[c]
            mu, sd = _wstats(gd, w)
            E[c] = mu
            out[f"E_{c}"] = mu
            out[f"dz_{c}"] = mu / sd if sd > 0 else float("nan")
            out[f"ps_{c}"] = float((w * (sig(self.fa[c]) - sig(self.fs[c]))).sum() / n)
            up = (self.fa[c] > 0) & (self.fs[c] <= 0)
            down = (self.fs[c] > 0) & (self.fa[c] <= 0)
            out[f"sign_change_{c}"] = float((w * (up | down)).sum() / n)
            out[f"to_success_{c}"] = float((w * up).sum() / n)
            out[f"to_failure_{c}"] = float((w * down).sum() / n)
            out[f"A_{c}"] = _wauc(self.tn[c], w, self.fn[c], w)
            out[f"posF_{c}"] = float((w * (self.fn[c] > 0)).sum() / n)
            out[f"posT_{c}"] = float((w * (self.tn[c] > 0)).sum() / n)
        for c in P.PROBE_CONDS:
            out[f"Pr_{c}"] = _wauc(self.pt[c], w, self.pf[c], w)
            acc_f = float((w * (self.pf[c] < 0)).sum() / n)
            acc_t = float((w * (self.pt[c] > 0)).sum() / n)
            out[f"probe_acc_fail_{c}"], out[f"probe_acc_twin_{c}"] = acc_f, acc_t
            out[f"probe_bal_acc_{c}"] = 0.5 * (acc_f + acc_t)
        r = lambda a, b: a / b if b != 0 else float("nan")
        for c in ("K", "Q", "F"):
            out[f"kappa_{c}"] = r(E[c], E[c + "m"])
            out[f"beta_{c}"] = r(E[c + "m"], E["L0"])
            out[f"block_{c}"] = E["L0"] - E[c + "m"]
            out[f"info_{c}"] = E[c + "m"] - E[c]
        for c in P.CONDS:
            out[f"total_{c}"] = r(E[c], E["L0"])
        out["rho_FR"] = r(E["FR"], E["F"])
        out["rho_Fonly"] = r(E["Fonly"], E["F"])
        out["rho_P"] = r(E["P"], E["K"])
        out["resid_dz_F"] = out["dz_F"]
        out["gap_probe_pred_L0"] = out["Pr_L0"] - out["A_L0"]
        out["gain_A_Q"] = out["A_Q"] - out["A_L0"]
        out["gain_A_F"] = out["A_F"] - out["A_L0"]
        out["gain_A_FR"] = out["A_FR"] - out["A_F"]
        for lab, msk in (("known", self.known), ("unknown", ~self.known)):
            wk = w * msk
            for c in ("L0", "F"):
                gd = self.fa[c] - self.fs[c]
                out[f"E_{c}_{lab}"] = float((wk * gd).sum() / wk.sum()) if (msk.sum() >= KNOWN_MIN and wk.sum() > 0) \
                    else float("nan")
        return out


def _wstats(x, w):
    n = w.sum()
    if n < 2:
        return float("nan"), float("nan")
    m = float((w * x).sum() / n)
    return m, float(np.sqrt((w * (x - m) ** 2).sum() / (n - 1)))


def _wauc(pos, wp, neg, wn):
    order = np.argsort(neg, kind="stable")
    sneg, cw = neg[order], np.concatenate([[0.0], np.cumsum(wn[order])])
    lo, hi = np.searchsorted(sneg, pos, "left"), np.searchsorted(sneg, pos, "right")
    den = wp.sum() * wn.sum()
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / den) if den > 0 else float("nan")


def bootstrap(models: dict[str, Model], n_games: int, b: int, seed: int = SEED) -> dict:
    """One world-cluster bootstrap, the same draws for every model and quantity. Returns
    model -> quantity -> {"est", "draws"}."""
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
    f = d[np.isfinite(d)]
    if len(f) < 10:
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(f, a)), float(np.quantile(f, 1 - a))]


def p_le(d: np.ndarray, m: float) -> float:
    """One-sided bootstrap p for "the quantity exceeds m": share of finite draws at or below m."""
    f = d[np.isfinite(d)]
    return float((f <= m).mean()) if len(f) else 1.0


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return out


# ---------------- readings ----------------

def zone(iv: list[float]) -> str:
    lo, hi = iv
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not read: undefined interval"
    zs = [ZONE_NAMES[sum(x >= z for z in ZONES)] for x in (lo, hi)]
    if zs[0] == zs[1]:
        return zs[0]
    i, j = ZONE_NAMES.index(zs[0]), ZONE_NAMES.index(zs[1])
    return "undecided (" + " / ".join(ZONE_NAMES[i:j + 1]) + ")"


def resid_reading(iv: list[float]) -> str:
    lo, hi = iv
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not read: undefined interval"
    if lo > DZ_MARGIN:
        return "present"
    if hi < -DZ_MARGIN:
        return "negative"
    return "not determined"


def competence(bs: dict, c: str, mass_ok: bool) -> dict:
    a, pf, pt = bs[f"A_{c}"]["est"], bs[f"posF_{c}"]["est"], bs[f"posT_{c}"]["est"]
    nd = pf <= DEGEN[0] and pt >= DEGEN[1]
    return {"auc_neutral": a, "pos_on_failures": pf, "pos_on_twins": pt, "not_degenerate": bool(nd),
            "mass_ok": bool(mass_ok), "pass": bool(a >= GATE_AUC and nd and mass_ok)}


def mass_check(data: dict, items: list[dict]) -> dict:
    """Median yes-plus-no mass per condition and readout (X2's rule: at least 0.5), lines aligned and absent for the
    prediction, absent for the probe."""
    out = {}
    ids = {t["id"] for t in items}
    for c in P.CONDS:
        for rd, lines in (("pred", ("aligned", "absent")), ("probe", ("absent",))):
            if rd == "probe" and c not in P.PROBE_CONDS:
                continue
            meds = {}
            for ln in lines:
                ms = [x for (i, cc, r, l_), x in data["mass"].items() if cc == c and r == rd and l_ == ln and i in ids
                      and x is not None]
                meds[ln] = float(np.median(ms)) if ms else 0.0
            out[f"{c}|{rd}"] = {"median_by_line": meds, "ok": all(x >= MASS_MIN for x in meds.values())}
    return out


def failure_modes(q: dict, comp_F: dict) -> dict:
    """Exploratory per-model classification (design section 7), from 95% intervals."""
    iv = lambda k: q[k]["ci95"]
    e = lambda k: q[k]["est"]
    pr0, prF = iv("Pr_L0"), iv("Pr_F")
    read_F = prF[0] >= READ_PROBE_F
    if pr0[1] < RECOVER and read_F:
        state = "information loss: the state is not recovered from the raw history, but is read when stated"
    elif pr0[0] >= RECOVER:
        state = "state recovered on request from the raw history"
    else:
        state = "not determined"
    gap = iv("gap_probe_pred_L0")
    if state.startswith("state recovered") and gap[0] > 0 and (iv("gain_A_Q")[0] > 0 or iv("gain_A_F")[0] > 0):
        retr = ("retrieval failure: the state is recovered on request but the prediction does not use it unprompted; "
                "a focused presentation improves the prediction")
    elif state.startswith("state recovered") and gap[1] <= GAP_EQ:
        retr = "no retrieval gap above 0.05 AUC: the prediction discriminates about as well as the probe"
    else:
        retr = "not determined"
    if not read_F:
        app = "not assessable: the stated fact is not read (probe AUC at F below 0.90)"
    elif iv("A_F")[1] < APPLY or e("posF_F") > 0.5:
        app = "application failure: the stated fact is read but the prediction does not follow it"
        if iv("gain_A_FR")[0] > 0:
            app += "; stating the rule improves the prediction"
    elif iv("A_F")[0] >= APPLY and e("posF_F") <= 0.5:
        app = "applied: the prediction follows the stated fact"
    else:
        app = "not determined"
    return {"state": state, "retrieval": retr, "application": app, "competent_at_F": comp_F["pass"]}


def analyse(items: list[dict], data: dict[str, dict], b: int = B_DEFAULT, seed: int = SEED) -> dict:
    pairs = P.pairs(items)
    games = sorted({f["game_id"] for f, _ in pairs})
    gi = {g: i for i, g in enumerate(games)}
    complete = {m: d["complete"] for m, d in data.items()}
    models = {m: Model(d, pairs, gi) for m, d in data.items() if d["complete"]}
    out: dict = {"n_pairs": len(pairs), "n_worlds": len(games), "completeness": {
        m: {k: d[k] for k in ("complete", "n_missing", "missing_examples", "problems", "n_problems")}
        for m, d in data.items()}, "models_complete": [m for m in data if complete[m]]}
    if not models:
        out["outcome"] = "no complete model"
        return out
    bs = bootstrap(models, len(games), b, seed)
    mass = {m: mass_check(data[m], items) for m in models}
    comp = {m: {c: competence(bs[m], c, mass[m][f"{c}|pred"]["ok"]) for c in P.CONDS} for m in models}
    claim = [m for m in models if comp[m]["L0"]["pass"]]
    out["claim_set"] = claim
    out["claim_rule"] = "models passing X2's yes/no gate at L0 (X2's stored scores): neutral AUC >= 0.70, not degenerate, mass"
    level = 1 - 0.05 / (len(PRIMARY) * max(1, len(claim)))
    out["primary_level"] = level
    per = {}
    ps = {}
    for m in models:
        q = {}
        for k, d in bs[m].items():
            q[k] = {"est": d["est"], "ci95": ci(d["draws"], 0.95)}
            if m in claim and k in PRIMARY + ("E_Fm", "E_Km"):
                q[k]["ci_primary"] = ci(d["draws"], level)
        rec = {"quantities": q, "mass": mass[m], "competence": comp[m], "in_claim_set": m in claim}
        rec["failure_modes"] = failure_modes(q, comp[m]["F"])
        # readings
        rd = {}
        mass_rd = lambda c: mass[m][f"{c}|pred"]["ok"]
        if m in claim:
            for kk, c in (("kappa_F", "F"), ("kappa_K", "K")):
                den = q[f"E_{c}m"]["ci_primary"]
                if not (mass_rd(c) and mass_rd(c + "m")):
                    rd[kk] = "not read: readout mass"
                elif not den[0] > 0:
                    rd[kk] = "not read: no goal effect under the matched block without the deciding value"
                elif c == "F" and not q["Pr_F"]["ci95"][0] >= READ_PROBE_F:
                    rd[kk] = "not read: the stated fact is not read (probe AUC at F below 0.90)"
                else:
                    rd[kk] = zone(q[kk]["ci_primary"])
            rd["resid_dz_F"] = resid_reading(q["resid_dz_F"]["ci_primary"]) if mass_rd("F") else "not read: readout mass"
            if not comp[m]["F"]["pass"] and not rd["resid_dz_F"].startswith("not read"):
                rd["resid_dz_F"] += " (flag: not competent at F)"
            ps[f"{m}|info_F"] = p_le(bs[m]["info_F"]["draws"], 0.0)
            ps[f"{m}|info_K"] = p_le(bs[m]["info_K"]["draws"], 0.0)
            ps[f"{m}|resid_F"] = p_le(bs[m]["resid_dz_F"]["draws"], DZ_MARGIN)
        # secondary (95%)
        sec = {}
        for kk, num, den in (("kappa_Q", "Q", "Qm"), ("beta_K", "Km", "L0"), ("beta_Q", "Qm", "L0"),
                             ("beta_F", "Fm", "L0"), ("rho_FR", "FR", "F"), ("rho_Fonly", "Fonly", "F"),
                             ("rho_P", "P", "K")):
            dci = q[f"E_{den}"]["ci95"]
            if not (mass_rd(num) and mass_rd(den)):
                sec[kk] = "not read: readout mass"
            elif not dci[0] > 0:
                sec[kk] = "not read: denominator interval not above zero"
            else:
                sec[kk] = zone(q[kk]["ci95"])
        if m not in claim:
            sec["resid_dz_F"] = (resid_reading(q["dz_F"]["ci95"]) + " (secondary: model fails X2's gate at L0)"
                                 if comp[m]["F"]["pass"] else "not read: not competent at F")
        rec["readings_primary"] = rd
        rec["readings_secondary"] = sec
        # prompt lengths
        nt = data[m]["ntok"]
        rec["prompt_tokens_mean"] = {c: _mean([x for (i, cc, r, l_), x in nt.items() if cc == c and r == "pred"
                                               and l_ == "aligned" and x is not None]) for c in P.PRED_CONDS}
        per[m] = rec
    adj = holm(ps) if ps else {}
    for m in claim:
        per[m]["holm_p"] = {k.split("|")[1]: v for k, v in adj.items() if k.startswith(m + "|")}
        per[m]["raw_p"] = {k.split("|")[1]: v for k, v in ps.items() if k.startswith(m + "|")}
    out["per_model"] = per
    out["cue_only_auc"] = cue_auc(pairs)
    out["outcome"] = "no competent model" if not claim else "read"
    return out


def _mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def cue_auc(pairs) -> dict:
    """Cue-only baseline (C5's trap): does the last observation name the receptacle H? AUC twins against failures."""
    def cue(t):
        from wf.research.w3.state import parse_action, turns
        _, _x, h = parse_action(t["action"])
        tu = turns(t["history_text"])
        last = "\n".join(tu[-1][1]) if tu else t["history_text"]
        import re
        return 1.0 if re.search(rf"\b{re.escape(h)}\b", last) else 0.0
    f = np.array([cue(a) for a, _ in pairs]); t = np.array([cue(b) for _, b in pairs])
    one = np.ones(len(f))
    return {"auc": _wauc(t, one, f, one), "share_twins_cued": float(t.mean()), "share_failures_cued": float(f.mean())}


# ---------------- reproduction check (smoke L0 against X2) ----------------

def reproduction(root: Path, x2_root: Path, model: str) -> dict:
    sm = {(r["transition_id"], r["line"]): r["L"] for r in _rows(Path(root) / "smoke" / model / "scores.jsonl")
          if r.get("cond") == "L0" and r.get("readout") == "pred"}
    x2 = {(r["transition_id"], L0_X2[r["condition"]]): r["L"]
          for r in _rows(Path(x2_root) / "textworld" / "runs" / "chat" / model / "scores.jsonl")
          if r["condition"] in L0_X2}
    diffs = [abs(sm[k] - x2[k]) for k in sm if k in x2]
    return {"n": len(diffs), "n_smoke": len(sm), "max_abs": max(diffs) if diffs else float("nan"),
            "median_abs": float(np.median(diffs)) if diffs else float("nan")}


# ---------------- report ----------------

def _f(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _iv(d, k="ci95", nd=2):
    return f"{_f(d['est'], nd)} ({_f(d[k][0], nd)} to {_f(d[k][1], nd)})"


COND_WORDS = {"L0": "raw history (X2's prompt)", "K": "history + structured known state",
              "Km": "history + structured known state, agent's room not stated",
              "Q": "history + sufficient statistics", "Qm": "history + sufficient statistics, agent's room not stated",
              "F": "history + deciding conditions", "Fm": "history + deciding conditions, location value not stated",
              "FR": "history + deciding conditions + the rule", "Fonly": "deciding conditions only, no history",
              "P": "history + privileged full state"}


def report(met: dict) -> str:
    L = ["# W3 report: oracle information and the task-line effect (generated from metrics.json)", "",
         f"Pairs: {met.get('n_pairs')} (twin and mention-matched failure) from {met.get('n_worlds')} worlds. "
         f"Complete models: {', '.join(met.get('models_complete', [])) or 'none'}. "
         f"Claim set (X2's gate at L0): {', '.join(met.get('claim_set', [])) or 'none'}. Outcome: {met.get('outcome')}.",
         ""]
    if met.get("synthetic"):
        L += ["**SYNTHETIC DATA (planted-effect self-test). Not a result.**", ""]
    for m, d in met.get("completeness", {}).items():
        if not d["complete"]:
            L.append(f"- {m}: incomplete ({d['n_missing']} units missing, {d['n_problems']} problems); not analysed.")
    cue = met.get("cue_only_auc")
    if cue:
        L += ["", f"Cue-only baseline (the last observation names the receptacle): AUC {_f(cue['auc'])}; it separates "
              "twins from failures, so the competence and probe AUCs below do not show state tracking by themselves.", ""]
    for m, r in met.get("per_model", {}).items():
        q = r["quantities"]
        L += [f"## {m}" + (" (claim set)" if r["in_claim_set"] else " (secondary: fails X2's gate at L0)"), ""]
        if r["in_claim_set"]:
            L += [f"Primary readings (simultaneous {met['primary_level'] * 100:.2f}% intervals):", ""]
            for k, txt in (("kappa_F", "share of the goal effect left when the deciding conditions are stated, "
                                       "relative to the same block without the location value"),
                           ("kappa_K", "share left when the structured known state is added, relative to the same "
                                       "block without the agent's room"),
                           ("resid_dz_F", "standardized goal effect with the deciding conditions stated")):
                L.append(f"- {txt}: {_iv(q[k], 'ci_primary')}: **{r['readings_primary'][k]}** "
                         f"(Holm p {_f(r.get('holm_p', {}).get({'kappa_F': 'info_F', 'kappa_K': 'info_K', 'resid_dz_F': 'resid_F'}[k]), 4)})")
            L.append("")
        L += ["| Condition | Goal effect, nats | d_z | Probability shift | Sign changes (to success / to failure) | "
              "Neutral AUC | Failures answered Yes | Probe AUC | Mean prompt tokens |", "|" + "---|" * 9]
        for c in P.CONDS:
            pr = _iv(q[f"Pr_{c}"]) if f"Pr_{c}" in q else "–"
            L.append(f"| {COND_WORDS[c]} | {_iv(q[f'E_{c}'])} | {_f(q[f'dz_{c}']['est'])} | {_f(q[f'ps_{c}']['est'], 3)} | "
                     f"{_f(q[f'sign_change_{c}']['est'], 3)} ({_f(q[f'to_success_{c}']['est'], 3)} / "
                     f"{_f(q[f'to_failure_{c}']['est'], 3)}) | {_iv(q[f'A_{c}'])} | {_f(q[f'posF_{c}']['est'], 3)} | {pr} | "
                     f"{_f(r['prompt_tokens_mean'].get(c), 0) if c in r['prompt_tokens_mean'] else '–'} |")
        L += ["", "Secondary readings (95% intervals): " + "; ".join(f"{k} {_iv(q[k]) if k in q else ''} {v}"
                                                                     for k, v in r["readings_secondary"].items()), ""]
        L += ["Decomposition of the raw-history effect (nats): block without the deciding value "
              f"{_iv(q['block_F'])}, deciding information {_iv(q['info_F'])}, residual {_iv(q['E_F'])}.", ""]
        L += ["Known subset (failures whose raw-history probe answers No): goal effect at L0 "
              f"{_iv(q['E_L0_known'])} against {_iv(q['E_L0_unknown'])} elsewhere; at F {_iv(q['E_F_known'])} "
              f"against {_iv(q['E_F_unknown'])}.", ""]
        fm = r["failure_modes"]
        L += ["Failure modes (exploratory):", f"- state: {fm['state']}", f"- retrieval: {fm['retrieval']}",
              f"- application: {fm['application']}", ""]
        bad = [k for k, x in r["mass"].items() if not x["ok"]]
        if bad:
            L += [f"Readout mass below 0.5 in: {', '.join(bad)}.", ""]
    return "\n".join(L) + "\n"


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "draws"}
    if isinstance(o, list):
        return [_strip(x) for x in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (np.floating,)):
        return _strip(float(o))
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write(out_dir: Path, met: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(_strip(met), indent=1) + "\n")
    (out_dir / "report.md").write_text(report(_strip(met)))
    sums = "".join(f"{hashlib.sha256((out_dir / f).read_bytes()).hexdigest()}  {f}\n"
                   for f in ("metrics.json", "report.md"))
    (out_dir / "SHA256SUMS").write_text(sums)


def main(argv=None) -> int:
    from wf.research import x1
    from wf.research.w3.frozen import check
    from wf.research.w3.score import MODELS

    ap = argparse.ArgumentParser(prog="wf.research.w3.analysis")
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
    ap.add_argument("--root", required=True); ap.add_argument("--x2-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=B_DEFAULT)
    a = ap.parse_args(argv)
    check(Path(a.items), Path(a.x2_root))
    items = P.scored(x1.load_items(a.items, a.items_sha))
    data = {m: load_model(Path(a.root), Path(a.x2_root), m, items) for m in MODELS}
    met = analyse(items, data, a.boot)
    met["reproduction_smoke"] = {m: reproduction(Path(a.root), Path(a.x2_root), m) for m in MODELS}
    met["provenance"] = {**x1.provenance(), "items_sha256": a.items_sha, "design": P.design_record(),
                         "boot": a.boot, "seed": SEED}
    write(Path(a.out), met)
    print(f"W3 analysis written to {a.out}: outcome {met['outcome']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
