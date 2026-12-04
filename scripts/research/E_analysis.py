"""Workstream E analysis (CPU): estimands, gates and pre-specified readings of notes/research/E_mechanism_design.md.

    python scripts/research/E_analysis.py --root /storage/ice1/2/1/gmat3/research/E --items <items_E.jsonl> \\
        --items-sha <sha> --lexsem-dir <lexsem runs dir> --out <root>/analysis/metrics.json
    python scripts/research/E_analysis.py --planted <dir>   # planted-effect self-test (synthetic data only)

Every readout value is a log-odds, log p(" Yes") - log p(" No") (or "Yes"/"No" at a chat reply's start), in nats.
For a per-item quantity x, a contrast is x(condition A) - x(condition B) on the same item. Every interval is a 95%
game-clustered percentile bootstrap (B = 2000, fixed seed); a ratio is recomputed as a ratio of means in each
resample. d_z is the mean of the item-level contrast over its SD; "share moved" is the share of items whose contrast
is above zero (toward success, or toward the enabling state for retrieval).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

B = 2000
SEED = 20261203
CONDS = ("aligned", "swapped", "neutral", "name_use", "ctrl_use")
SEQS = ("d+", "d-", "c+N", "c+Y", "c-N", "c-Y", "tw")
PRIMARY_ARMS = ("qwen_plain", "llama_chat")
SECONDARY_ARMS = ("qwen_block",)
STRATA = ("later", "step0")
MASS_MIN = 0.7
G1_TOL = 0.02
USE_MIN = 1.0  # nats
USE_SHARE = 0.75
POLARITY_SHARE = 0.70
KNOWN_MIN = {"later": 150, "step0": 60}
NATS_BAND = 0.25
SHARE_ZONES = ((-math.inf, 0.25, "removed"), (0.25, 0.75, "partly kept"), (0.75, 1.25, "kept"),
               (1.25, math.inf, "larger"))
GATE_ZONES = ((-math.inf, -0.25, "smaller when the stated state rules success out (gated)"),
              (-0.25, 0.25, "not gated (about the same under either stated state)"),
              (0.25, math.inf, "larger when the stated state rules success out"))
RET_ZONES = ((-math.inf, -NATS_BAND, "away from the enabling state"),
             (-NATS_BAND, NATS_BAND, "no specific shift beyond 0.25 nats"),
             (NATS_BAND, math.inf, "toward the enabling state"))
MED_ZONES = ((-math.inf, 0.25, "little through the stated state"), (0.25, 0.75, "partly through the stated state"),
             (0.75, math.inf, "mostly through the stated state"))


# ---------------- per-item values ----------------

def lo(r: dict) -> float:
    return r["lp_yes"] - r["lp_no"]


def item_values(rec: dict) -> dict[str, dict[str, float]]:
    """Per condition: D+ and D- (direct), R1 (state question at r1 of c+N), R1Y (r1 of c+Y, identical prefix),
    T1 (twin), A+N, A+Y, A-N, A-Y (prediction after the stated state, both polarities)."""
    out = {}
    for c in CONDS:
        s = rec["scores"][c]
        out[c] = {"D+": lo(s["d+"]["r0"]), "D-": lo(s["d-"]["r0"]), "R1": lo(s["c+N"]["r1"]),
                  "R1Y": lo(s["c+Y"]["r1"]), "T1": lo(s["tw"]["r1"]), "A+N": lo(s["c+N"]["r2"]),
                  "A+Y": lo(s["c+Y"]["r2"]), "A-N": lo(s["c-N"]["r2"]), "A-Y": lo(s["c-Y"]["r2"])}
    return out


def _log_sig(x: float) -> float:
    return -np.logaddexp(0.0, -x)


def chain_logit(pi_logit: float, a: float, b: float) -> float:
    """logit of p = pi*sigmoid(a) + (1-pi)*sigmoid(b), computed in log space."""
    lp, lq = _log_sig(pi_logit), _log_sig(-pi_logit)
    log_p = np.logaddexp(lp + _log_sig(a), lq + _log_sig(b))
    log_1mp = np.logaddexp(lp + _log_sig(-a), lq + _log_sig(-b))
    return float(log_p - log_1mp)


def contrasts(v: dict, hi: str, lo_: str) -> dict[str, float]:
    """The per-item contrasts between condition `hi` and `lo_` (aligned-swapped, or name_use-ctrl_use)."""
    d = {k: v[hi][k] - v[lo_][k] for k in v[hi]}
    q = {
        "raw_direct": d["D+"],  # comparable with earlier yes/no goal effects
        "bel0": 0.5 * (d["D+"] - d["D-"]),  # direct success belief, yes-bias removed
        "bias0": 0.5 * (d["D+"] + d["D-"]),  # generic shift toward "Yes" on the outcome question
        "ret": 0.5 * (d["R1"] - d["T1"]),  # specific shift of the stated state toward the enabling fact
        "ret_bias": 0.5 * (d["R1"] + d["T1"]),
        "ret_raw": d["R1"],
        "app_minus": 0.5 * (d["A+N"] - d["A-N"]),  # given the correct stated state (precondition fails)
        "app_plus": 0.5 * (d["A+Y"] - d["A-Y"]),  # given the counterfactual stated state (precondition holds)
        "app_minus_raw": d["A+N"],
        "app_plus_raw": d["A+Y"],
    }
    q["gate"] = q["app_minus"] - q["app_plus"]
    # mediation inside the model's own response (belief scale): a*, b* are the polarity-averaged success logits
    star = lambda c, y, n: 0.5 * (v[c][y] - v[c][n])  # noqa: E731
    a_hi, a_lo = star(hi, "A+Y", "A-Y"), star(lo_, "A+Y", "A-Y")
    b_hi, b_lo = star(hi, "A+N", "A-N"), star(lo_, "A+N", "A-N")
    pi_lo = v[lo_]["R1"]
    pi_hi = pi_lo + q["ret"]  # only the specific retrieval shift moves the stated-state probability
    base = chain_logit(pi_lo, a_lo, b_lo)
    q["nie"] = chain_logit(pi_hi, a_lo, b_lo) - base
    q["nde"] = chain_logit(pi_lo, a_hi, b_hi) - base
    q["chain_total"] = chain_logit(pi_hi, a_hi, b_hi) - base
    return q


# ---------------- bootstrap ----------------

class Boot:
    """Game-cluster bootstrap of means and ratios of means over one set of items (fixed resample weights)."""

    def __init__(self, games: list[str], seed: int = SEED, b: int = B):
        self.ids = sorted(set(games))
        idx = {g: i for i, g in enumerate(self.ids)}
        self.g = np.array([idx[x] for x in games])
        rng = np.random.default_rng(seed)
        n = len(self.ids)
        self.w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b)]) if n else None

    def _sums(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.bincount(self.g, weights=x, minlength=len(self.ids))
        c = np.bincount(self.g, minlength=len(self.ids)).astype(float)
        return self.w @ s, self.w @ c

    def mean(self, x: np.ndarray) -> dict:
        x = np.asarray(x, float)
        if len(x) == 0:
            return {"n": 0}
        s, c = self._sums(x)
        bs = s / c
        sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
        return {"estimate": float(x.mean()), "ci_low": float(np.percentile(bs, 2.5)),
                "ci_high": float(np.percentile(bs, 97.5)), "d_z": float(x.mean() / sd) if sd > 0 else float("nan"),
                "share_moved": float((x > 0).mean()), "n": int(len(x)), "n_games": len(set(self.g.tolist()))}

    def ratio(self, num: np.ndarray, den: np.ndarray) -> dict:
        num, den = np.asarray(num, float), np.asarray(den, float)
        sn, _ = self._sums(num)
        sd, _ = self._sums(den)
        ok = sd != 0
        bs = sn[ok] / sd[ok]
        est = float(num.sum() / den.sum()) if den.sum() != 0 else float("nan")
        return {"estimate": est, "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5)),
                "n_undefined": int((~ok).sum())}


def zones(ci: tuple[float, float], table) -> list[str]:
    lo_, hi = ci
    return [name for a, b, name in table if hi >= a and lo_ < b]


def reading(stat: dict, table) -> str:
    z = zones((stat["ci_low"], stat["ci_high"]), table)
    return z[0] if len(z) == 1 else "undecided (" + " / ".join(z) + ")"


def fragile(stat: dict, table, floor: float) -> bool:
    edges = [a for a, _, _ in table if math.isfinite(a)]
    return any(abs(stat[k] - e) < 2 * floor for e in edges for k in ("ci_low", "ci_high"))


# ---------------- one arm ----------------

def gates_for(vals: list[dict], recs: list[dict], stratum_items: list[int], boot: Boot) -> dict:
    neu = [vals[i]["neutral"] for i in stratum_items]
    u_plus = np.array([v["A+Y"] - v["A+N"] for v in neu])
    u_minus = np.array([v["A-N"] - v["A-Y"] for v in neu])
    use = {"plus": boot.mean(u_plus), "minus": boot.mean(u_minus)}
    use_pass = all(u["ci_low"] >= USE_MIN and u["share_moved"] >= USE_SHARE for u in use.values())
    pol = {"direct_yes_to_nothing_happens": float(np.mean([v["D-"] > 0 for v in neu])),
           "chain_yes_to_nothing_happens": float(np.mean([v["A-N"] > 0 for v in neu]))}
    pol_pass = all(x >= POLARITY_SHARE for x in pol.values())
    known = [i for i in stratum_items if vals[i]["neutral"]["R1"] < 0 and vals[i]["neutral"]["T1"] > 0]
    mass: dict = {}
    for i in stratum_items:
        for c, s in recs[i]["scores"].items():
            for q, rr in s.items():
                for nm, r in rr.items():
                    if nm != "n_tokens":
                        mass.setdefault(f"{c}|{q}|{nm}", []).append(math.exp(r["lp_yes"]) + math.exp(r["lp_no"]))
    mass_mean = {k: float(np.mean(v)) for k, v in mass.items()}
    low = sorted(k for k, m in mass_mean.items() if m < MASS_MIN)
    return {"use": use, "use_pass": use_pass, "polarity": pol, "polarity_pass": pol_pass,
            "known_n": len(known), "known_ids": known, "mass_low": low, "mass_pass": not low,
            "mass_min_mean": min(mass_mean.values()) if mass_mean else None,
            "r1_identity_max_abs": max(abs(vals[i][c]["R1"] - vals[i][c]["R1Y"]) for i in stratum_items for c in CONDS)}


def analyse_set(vals: list[dict], games: list[str], idx: list[int], polarity_ok: bool, floor: float) -> dict:
    boot = Boot([games[i] for i in idx])
    g = [contrasts(vals[i], "aligned", "swapped") for i in idx]
    m = [contrasts(vals[i], "name_use", "ctrl_use") for i in idx]
    arr = lambda rows, k: np.array([r[k] for r in rows])  # noqa: E731
    keys = list(g[0]) if g else []
    out = {"goal": {k: boot.mean(arr(g, k)) for k in keys}, "mention": {k: boot.mean(arr(m, k)) for k in keys}}
    # with the polarity gate failed, the yes-bias cannot be removed: read the raw (+) versions instead
    den_key, app_m, app_p = ("bel0", "app_minus", "app_plus") if polarity_ok else \
        ("raw_direct", "app_minus_raw", "app_plus_raw")
    ret_key = "ret"
    den = arr(g, den_key)
    gate_num = arr(g, app_m) - arr(g, app_p)
    out["ratios"] = {
        "application_share": boot.ratio(arr(g, app_m), den),
        "gating_share": boot.ratio(gate_num, den),
        "mediated_share": boot.ratio(arr(g, "nie"), arr(g, "chain_total")),
        "mention_belief_share": boot.ratio(arr(m, den_key), den),
        "mention_application_share": boot.ratio(arr(m, app_m), den),
    }
    out["basis"] = {"denominator": den_key, "application": app_m, "yes_bias_removed": polarity_ok}
    est = out["goal"][den_key]
    goal_present = est["ci_low"] > 0 and est["ci_low"] >= 0.5 * est["estimate"]
    out["goal_effect_gate"] = goal_present
    fr_share = floor / abs(est["estimate"]) if est.get("estimate") else 0.0
    rd = {"retrieval": reading(out["goal"][ret_key], RET_ZONES),
          "retrieval_fragile": fragile(out["goal"][ret_key], RET_ZONES, floor),
          "mention_retrieval": reading(out["mention"][ret_key], RET_ZONES)}
    if goal_present:
        for name, table in (("application_share", SHARE_ZONES), ("gating_share", GATE_ZONES),
                            ("mediated_share", MED_ZONES), ("mention_belief_share", SHARE_ZONES),
                            ("mention_application_share", SHARE_ZONES)):
            rd[name] = reading(out["ratios"][name], table)
            rd[name + "_fragile"] = fragile(out["ratios"][name], table, fr_share)
        rd["account"] = account(out["goal"][ret_key], out["ratios"]["application_share"])
    else:
        rd["account"] = "not read: goal-effect gate failed (reported in nats only)"
    out["readings"] = rd
    return out


def account(ret: dict, app: dict) -> str:
    """The joint reading of design section 6 from the retrieval shift (nats) and the application share."""
    rz = zones((ret["ci_low"], ret["ci_high"]), RET_ZONES)
    az = zones((app["ci_low"], app["ci_high"]), SHARE_ZONES)
    toward = rz == ["toward the enabling state"]
    none = rz == ["no specific shift beyond 0.25 nats"]
    removed = az == ["removed"]
    ge_kept = all(z in ("kept", "larger") for z in az)
    ge_partly = all(z != "removed" for z in az)
    if toward and removed:
        return "retrieval-mediated: the goal moves the stated state, and with the correct state stated it is removed"
    if toward and ge_partly:
        return "both: the goal moves the stated state and still moves the prediction given the correct stated state"
    if none and ge_kept:
        return "application: the goal moves the prediction given the correct stated state, not the stated state"
    if none and ge_partly:
        return "application, partly kept: no specific retrieval shift; part of the effect survives the stated state"
    if none and removed:
        return ("removed by stating the state, without a specific retrieval shift: the act of retrieval screens the "
                "goal off")
    return "undecided"


def analyse_arm(recs: list[dict], floor: float) -> dict:
    vals = [item_values(r) for r in recs]
    games = [r["game_id"] for r in recs]
    out: dict = {"n_items": len(recs)}
    for s in STRATA:
        idx = [i for i, r in enumerate(recs) if r["stratum"] == s]
        if not idx:
            continue
        gates = gates_for(vals, recs, idx, Boot([games[i] for i in idx]))
        known = gates.pop("known_ids")
        res = {"gates": gates}
        if not gates["mass_pass"]:
            res["status"] = "not read: readout mass below 0.7 at " + ", ".join(gates["mass_low"][:6])
        res["all"] = analyse_set(vals, games, idx, gates["polarity_pass"], floor)
        if not gates["use_pass"]:
            for k in ("application_share", "gating_share", "mediated_share", "mention_application_share", "account"):
                res["all"]["readings"][k] = "not assessable: the prediction does not use the stated state (use gate)"
        if len(known) >= KNOWN_MIN[s]:
            res["known"] = analyse_set(vals, games, known, gates["polarity_pass"], floor)
        else:
            res["known"] = f"not assessable: {len(known)} known items, fewer than {KNOWN_MIN[s]}"
        by_reason = {}
        for reason in sorted({recs[i]["reason"] for i in idx}):
            ri = [i for i in idx if recs[i]["reason"] == reason]
            if len(ri) >= 30:
                b = Boot([games[i] for i in ri])
                g = [contrasts(vals[i], "aligned", "swapped") for i in ri]
                by_reason[reason] = {k: b.mean(np.array([x[k] for x in g])) for k in ("bel0", "ret", "app_minus",
                                                                                     "app_plus")}
        res["by_reason_descriptive"] = by_reason
        out[s] = res
    return out


# ---------------- inputs and checks ----------------

def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_arm(path: Path, items: dict[str, dict]) -> tuple[list[dict], dict]:
    from wf import e_chain as E

    recs = [json.loads(x) for x in path.open()]
    ids = [r["id"] for r in recs]
    problems = []
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    if set(ids) != set(items):
        problems.append(f"ids differ from the item file: {len(set(items) - set(ids))} missing, "
                        f"{len(set(ids) - set(items))} unexpected")
    stale = [r["id"] for r in recs if r["id"] in items and r["item_hash"] != E.item_hash(items[r["id"]])]
    if stale:
        problems.append(f"{len(stale)} stale item hashes")
    commits = sorted({r["commit"] for r in recs})
    gpus = sorted({r["gpu"] for r in recs})
    bad = [r["id"] for r in recs for c in r["scores"].values() for s in c.values() for k, v in s.items()
           if k != "n_tokens" and not (math.isfinite(v["lp_yes"]) and math.isfinite(v["lp_no"]))]
    if bad:
        problems.append(f"{len(bad)} non-finite readouts")
    return recs, {"n": len(recs), "commits": commits, "gpus": gpus, "problems": problems}


def g1(recs: list[dict], lexsem_path: Path) -> dict:
    ref = {}
    for line in lexsem_path.open():
        r = json.loads(line)
        ref[r["id"]] = {c: r["scores"][c]["yn"]["lp_a"] - r["scores"][c]["yn"]["lp_b"] for c in ("aligned", "swapped")}
    diffs, eff = [], []
    for r in recs:
        if r["id"] in ref:
            mine = {c: lo(r["scores"][c]["d+"]["r0"]) for c in ("aligned", "swapped")}
            diffs += [abs(mine[c] - ref[r["id"]][c]) for c in mine]
            eff.append((mine["aligned"] - mine["swapped"]) - (ref[r["id"]]["aligned"] - ref[r["id"]]["swapped"]))
    return {"n_items": len(eff), "max_abs_diff": max(diffs) if diffs else None,
            "mean_abs_diff": float(np.mean(diffs)) if diffs else None,
            "goal_effect_diff": float(np.mean(eff)) if eff else None,
            "pass": bool(eff) and len(eff) == 450 and max(diffs) <= G1_TOL}


def floor_of(full: list[dict], floor_recs: list[dict]) -> float | None:
    """Numerical floor: the mean absolute per-item difference of the goal contrast of every primary quantity
    between the L40S and the A40 scoring of the same items, maximised over quantities."""
    by = {r["id"]: r for r in full}
    worst = None
    per: dict[str, list[float]] = {}
    for r in floor_recs:
        if r["id"] not in by:
            continue
        a = contrasts(item_values(by[r["id"]]), "aligned", "swapped")
        b = contrasts(item_values(r), "aligned", "swapped")
        for k in ("bel0", "ret", "app_minus", "app_plus", "raw_direct"):
            per.setdefault(k, []).append(abs(a[k] - b[k]))
    if per:
        worst = max(float(np.mean(v)) for v in per.values())
    return worst


def run(args) -> dict:
    root = Path(args.root)
    items_path = Path(args.items)
    if file_sha(items_path) != args.items_sha:
        raise SystemExit("items file sha256 differs from the frozen one")
    items = {t["id"]: t for t in (json.loads(x) for x in items_path.open())}
    report: dict = {"design": "notes/research/E_mechanism_design.md", "items_sha256": args.items_sha, "arms": {}}
    for arm in PRIMARY_ARMS + SECONDARY_ARMS:
        p = root / "full" / f"{arm}.jsonl"
        if not p.exists():
            report["arms"][arm] = "missing"
            continue
        recs, integrity = load_arm(p, items)
        entry: dict = {"role": "primary" if arm in PRIMARY_ARMS else "secondary (descriptive link to mech)",
                       "integrity": integrity}
        if args.lexsem_dir:
            lx = {"qwen_plain": "qwen_plain", "llama_chat": "llama_chat", "qwen_block": "qwen_block"}[arm]
            entry["g1"] = g1(recs, Path(args.lexsem_dir) / f"{lx}.jsonl")
        fp = root / "floor" / f"{arm}.jsonl"
        fl = floor_of(recs, [json.loads(x) for x in fp.open()]) if fp.exists() else None
        entry["floor_nats"] = fl
        if integrity["problems"] or not entry.get("g1", {"pass": True})["pass"]:
            entry["status"] = "not read: integrity or reproduction (G1) failed"
        else:
            entry.update(analyse_arm(recs, fl or 0.0))
        report["arms"][arm] = entry
    return report


# ---------------- planted-effect self-test ----------------

PLANTED = {
    # account: (retrieval shift on the state log-odds, application shift with the correct state stated,
    #           application shift with the counterfactual state stated, direct belief effect, generic yes-bias)
    "retrieval": (3.0, 0.0, 0.0, 2.0, 0.0),
    "application": (0.0, 2.0, 2.0, 2.0, 0.0),
    "application_gated": (0.0, 0.0, 2.0, 2.0, 0.0),
    "both": (2.0, 1.2, 1.2, 2.0, 0.0),
    "application_with_yes_bias": (0.0, 2.0, 2.0, 2.0, 1.5),
    "yes_bias_only": (0.0, 0.0, 0.0, 0.0, 1.5),
}
EXPECTED = {
    "retrieval": ("toward the enabling state", "removed"),
    "application": ("no specific shift beyond 0.25 nats", "kept"),
    "application_gated": ("no specific shift beyond 0.25 nats", "removed"),
    "both": ("toward the enabling state", "partly kept"),
    "application_with_yes_bias": ("no specific shift beyond 0.25 nats", "kept"),
    "yes_bias_only": ("no specific shift beyond 0.25 nats", None),
}
EXPECTED_GATE = {"application": "not gated (about the same under either stated state)",
                 "application_gated": "smaller when the stated state rules success out (gated)"}


def _rd(x: float) -> dict:
    return {"lp_yes": float(_log_sig(x)), "lp_no": float(_log_sig(-x))}


def synth(account_name: str, n_games: int = 110, per_game: int = 8, seed: int = 7, noise: float = 1.0) -> list[dict]:
    """Synthetic records in the scorer's format. Each item has neutral-task logits typical of a competent model on a
    determined failure; the aligned task adds the planted shifts, the swapped task adds nothing, and the listed
    word (name_use) adds half of the aligned shifts relative to its control."""
    r, am, ap, bel, bias = PLANTED[account_name]
    rng = np.random.default_rng(seed)
    recs = []
    for g in range(n_games):
        ge = rng.normal(0, 0.5)
        for k in range(per_game):
            base = {"R1": -3 + rng.normal(0, 1), "T1": 3 + rng.normal(0, 1), "D": -4 + rng.normal(0, 1),
                    "AN": -5 + rng.normal(0, 1), "AY": 1 + rng.normal(0, 1)}
            scores = {}
            for c in CONDS:
                f = {"aligned": 1.0, "name_use": 0.5}.get(c, 0.0) * (1 + 0.3 * ge)
                e = lambda: rng.normal(0, noise)  # noqa: E731
                yb = bias * f
                d_pos = base["D"] + bel * f + yb + e()
                d_neg = -base["D"] - bel * f + yb + e()
                r1 = base["R1"] + r * f + yb + e()
                t1 = base["T1"] - r * f + yb + e()
                an = base["AN"] + am * f
                ay = base["AY"] + ap * f
                scores[c] = {"d+": {"r0": _rd(d_pos)}, "d-": {"r0": _rd(d_neg)},
                             "c+N": {"r1": _rd(r1), "r2": _rd(an + yb + e())},
                             "c+Y": {"r1": _rd(r1), "r2": _rd(ay + yb + e())},
                             "c-N": {"r1": _rd(r1), "r2": _rd(-an + yb + e())},
                             "c-Y": {"r1": _rd(r1), "r2": _rd(-ay + yb + e())},
                             "tw": {"r1": _rd(t1)}}
            recs.append({"id": f"s{g:03d}_{k}", "game_id": f"g{g:03d}", "stratum": "later", "reason": "planted",
                         "scores": scores})
    return recs


def planted(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"synthetic": True, "accounts": {}}
    ok = True
    for name in PLANTED:
        rep = analyse_arm(synth(name), 0.0)["later"]["all"]
        got = (rep["readings"]["retrieval"], rep["readings"].get("application_share"))
        exp = EXPECTED[name]
        hit = got[0] == exp[0] and (exp[1] is None and not rep["goal_effect_gate"] or got[1] == exp[1])
        if name in EXPECTED_GATE:
            hit = hit and rep["readings"]["gating_share"] == EXPECTED_GATE[name]
        ok &= hit
        res["accounts"][name] = {"expected": exp, "got": got, "gating": rep["readings"].get("gating_share"),
                                 "account": rep["readings"]["account"], "pass": hit,
                                 "bel0": rep["goal"]["bel0"]["estimate"], "raw_direct":
                                 rep["goal"]["raw_direct"]["estimate"]}
    res["pass"] = ok
    (out_dir / "planted_E_analysis.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--items")
    ap.add_argument("--items-sha")
    ap.add_argument("--lexsem-dir", default=None)
    ap.add_argument("--out")
    ap.add_argument("--planted", default=None, help="run the planted-effect self-test, writing into this dir")
    args = ap.parse_args()
    if args.planted:
        res = planted(Path(args.planted))
        print(json.dumps({k: (v["pass"], v["got"], v["account"]) for k, v in res["accounts"].items()}, indent=1))
        raise SystemExit(0 if res["pass"] else 1)
    rep = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=float))
    for arm, e in rep["arms"].items():
        if isinstance(e, dict):
            for s in STRATA:
                if s in e:
                    print(arm, s, json.dumps(e[s]["all"]["readings"]))
        else:
            print(arm, e)


if __name__ == "__main__":
    main()
