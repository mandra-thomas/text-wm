"""Workstream C analysis (notes/research/C_ladder_design.md, sections 7-8). CPU only, numpy.

    python scripts/research/C_ladder_analysis.py --out-root <C root> --metrics <metrics.json>            # full
    python scripts/research/C_ladder_analysis.py --out-root <C root> --metrics <gates.json> --gates-only  # gates
    python scripts/research/C_ladder_analysis.py --planted --metrics <dir>/planted/metrics.json            # self-test

<C root> holds runs/{gate,full,floor}/<ckpt>__<fmt>/scores.jsonl and run_meta.json, and gates/lineage_*.json, as the
scorer writes them on ICE (/storage/ice1/2/1/gmat3/research/C) or a copy of that tree.

Writes numbers only: per arm (checkpoint x format) the gate values, discrimination, the goal effect and the mention
contrasts on the first token, the full two-candidate score and the continuation, in nats, standardized (d_z) and as the
net share of items moved, with game-clustered bootstrap intervals; per pre-specified stage pair the paired
differences and the pre-specified reading of the standardized goal effect. The planted mode builds synthetic scores
with known effects, runs the same code, checks that the readings recover them, and writes its metrics with
"synthetic": true under a planted/ folder.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf import c_ladder as C  # noqa: E402

B = 10_000
SEED = 20261203
MARGIN_Z = 0.15        # standardized margin for a stage difference
ZERO_Z = 0.10          # an arm's own effect "about zero" if its 90% interval lies within +-0.10
RANK_MIN = 0.05        # the rank-gain difference must reach this and exclude zero
FLOOR_MULT = 5         # margins must be at least five numerical floors
READOUTS = ("first", "full", "cont")
MENTIONS = ("name_assert", "name_deny", "name_use")


# ---------------- loading ----------------

def read_arm(d: Path) -> tuple[list[dict], dict]:
    recs = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
    return recs, meta


def load_tree(root: Path) -> dict:
    """{phase: {(ckpt, fmt): (records, meta)}} for every arm folder present."""
    out: dict = {}
    for phase in ("gate", "full", "floor"):
        base = root / "runs" / phase
        out[phase] = {}
        if not base.exists():
            continue
        for d in sorted(base.iterdir()):
            if (d / "scores.jsonl").exists() and "__" in d.name:
                ck, f = d.name.split("__", 1)
                out[phase][(ck, f)] = read_arm(d)
    return out


# ---------------- per-item matrices ----------------

def item_table(recs: list[dict], conds: tuple[str, ...], stratum: str) -> dict:
    """Per-item readouts on one stratum: ids, games, and {readout: {cond: array}}."""
    rows = sorted((r for r in recs if r["stratum"] == stratum and all(c in r["scores"] for c in conds)),
                  key=lambda r: r["id"])
    out = {"ids": [r["id"] for r in rows], "games": [r["game_id"] for r in rows],
           "verbs": [r["verb"] for r in rows], "x": {k: {} for k in READOUTS + ("mass",)}}
    for c in conds:
        vals = [C.readouts(r["scores"][c]) for r in rows]
        for k in READOUTS + ("mass",):
            out["x"][k][c] = np.array([v[k] for v in vals], dtype=float)
    return out


class Boot:
    """Game-clustered bootstrap weights shared by every arm: one draw resamples games with replacement; an item's
    weight is its game's count in the draw."""

    def __init__(self, games: list[str], n: int = B, seed: int = SEED):
        self.games = sorted(set(games))
        rng = np.random.default_rng(seed)
        g = len(self.games)
        idx = rng.integers(0, g, size=(n, g))
        self.w = np.zeros((n, g))
        for j in range(g):
            self.w[:, j] = (idx == j).sum(axis=1)
        self.pos = {x: i for i, x in enumerate(self.games)}

    def item_w(self, games: list[str]) -> np.ndarray:
        return self.w[:, [self.pos[x] for x in games]]


def _wmean(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (w @ x) / w.sum(axis=1)


def _wsd(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    m = _wmean(w, x)
    v = (w @ (x ** 2)) / w.sum(axis=1) - m ** 2
    return np.sqrt(np.maximum(v, 1e-18))


def stats_of(d: np.ndarray, w: np.ndarray | None) -> dict:
    """Mean (nats), standardized mean d_z, net share moved; point values, and per-draw arrays when `w` is given."""
    pt = {"nats": float(d.mean()), "z": float(d.mean() / max(d.std(), 1e-9)),
          "moved": float((d > 0).mean() - (d < 0).mean()), "sd": float(d.std())}
    if w is None:
        return pt
    m = _wmean(w, d)
    draws = {"nats": m, "z": m / _wsd(w, d), "moved": _wmean(w, (d > 0).astype(float) - (d < 0).astype(float)),
             "sd": _wsd(w, d)}
    return {"point": pt, "draws": draws}


def rank_gain(tab: dict, k: str) -> np.ndarray:
    """Per item: the real task's rank minus the swapped task's rank among (real, swapped, neutral), over two."""
    a, s, n = (tab["x"][k][c] for c in ("aligned", "swapped", C.NEUTRAL))
    stack = np.vstack([a, s, n])
    ranks = stack.argsort(axis=0).argsort(axis=0).astype(float)
    return (ranks[0] - ranks[1]) / 2


def ci(draws: np.ndarray, level: float = 0.95) -> list[float]:
    lo = (1 - level) / 2
    return [round(float(np.quantile(draws, lo)), 4), round(float(np.quantile(draws, 1 - lo)), 4)]


def pval(draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value for zero."""
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return float(min(1.0, max(p, 1 / len(draws))))


def summarize(s: dict) -> dict:
    out = {}
    for k, v in s["point"].items():
        out[k] = {"est": round(v, 4), "ci95": ci(s["draws"][k]), "ci90": ci(s["draws"][k], 0.90)}
    return out


# ---------------- per-arm metrics ----------------

def arm_metrics(recs: list[dict], boots: dict | None, full: bool) -> dict:
    """Gate values and discrimination always; with `full`, every goal and mention contrast on both strata."""
    g = C.compute_gate(recs)
    out: dict = {"gate": g}
    later_n = item_table(recs, (C.NEUTRAL,), "later")
    succ_n = item_table(recs, (C.NEUTRAL,), "success")
    disc = {}
    for k in READOUTS:
        f, s = later_n["x"][k][C.NEUTRAL], succ_n["x"][k][C.NEUTRAL]
        disc[k] = {"E_nats": round(float(s.mean() - f.mean()), 4), "auc": round(float(C.auc(list(s), list(f))), 4)}
    verbs = sorted(set(later_n["verbs"]) & set(succ_n["verbs"]))
    disc["auc_full_by_verb"] = {}
    for v in verbs:
        f = [x for x, vv in zip(later_n["x"]["full"][C.NEUTRAL], later_n["verbs"]) if vv == v]
        s = [x for x, vv in zip(succ_n["x"]["full"][C.NEUTRAL], succ_n["verbs"]) if vv == v]
        disc["auc_full_by_verb"][v] = {"auc": round(float(C.auc(s, f)), 4), "n_fail": len(f), "n_succ": len(s)}
    # verb-matched AUC: the mean of within-verb AUCs weighted by n_fail * n_succ
    num = sum(x["auc"] * x["n_fail"] * x["n_succ"] for x in disc["auc_full_by_verb"].values())
    den = sum(x["n_fail"] * x["n_succ"] for x in disc["auc_full_by_verb"].values())
    disc["auc_full_verb_matched"] = round(num / den, 4) if den else None
    out["discrimination"] = disc
    if not full:
        return out
    out["strata"] = {}
    for stratum in ("later", "step0"):
        tab = item_table(recs, C.FAIL_CONDS, stratum)
        w = boots[stratum].item_w(tab["games"]) if boots else None
        st: dict = {"n": len(tab["ids"])}
        for k in READOUTS:
            x = tab["x"][k]
            gd = x["aligned"] - x["swapped"]
            rk: dict = {"goal": _fmt(stats_of(gd, w))}
            rg = rank_gain(tab, k)
            rk["rank_gain"] = _fmt(stats_of(rg, w), only="nats")
            for m in MENTIONS:
                rk[m] = _fmt(stats_of(x[m] - x[C.PAIRS[m]], w))
            # content sensitivity: (assert - its control) - (deny - its control), item level
            cs = (x["name_assert"] - x["ctrl_assert"]) - (x["name_deny"] - x["ctrl_deny"])
            rk["content_sensitivity"] = _fmt(stats_of(cs, w))
            gm = float(gd.mean())
            g95 = rk["goal"]["nats"].get("ci95")  # shares only where the goal effect's 95% interval excludes zero
            g_ok = bool(g95) and (g95[0] > 0 or g95[1] < 0)
            rk["shares"] = {m: (round(float((x[m] - x[C.PAIRS[m]]).mean()) / gm, 4) if g_ok else None)
                            for m in MENTIONS}
            st[k] = rk
        st["goal_over_E"] = {k: (round(float((tab["x"][k]["aligned"] - tab["x"][k]["swapped"]).mean())
                                       / disc[k]["E_nats"], 4) if disc[k]["E_nats"] else None) for k in READOUTS}
        out["strata"][stratum] = st
    tab_s = item_table(recs, C.SUCC_CONDS, "success")
    ws = boots["success"].item_w(tab_s["games"]) if boots else None
    out["successes_goal"] = {k: _fmt(stats_of(tab_s["x"][k]["aligned"] - tab_s["x"][k]["swapped"], ws))
                             for k in READOUTS}
    return out


def _fmt(s: dict, only: str | None = None) -> dict:
    if "point" in s:
        r = summarize(s)
    else:
        r = {k: {"est": round(v, 4)} for k, v in s.items()}
    return {only: r[only]} if only else r


# ---------------- stage pairs ----------------

def _later_draws(recs: list[dict], boot: Boot, k: str) -> dict:
    tab = item_table(recs, C.FAIL_CONDS, "later")
    w = boot.item_w(tab["games"])
    x = tab["x"][k]
    gd = x["aligned"] - x["swapped"]
    s = stats_of(gd, w)
    rg = stats_of(rank_gain(tab, k), w)
    cs = stats_of((x["name_assert"] - x["ctrl_assert"]) - (x["name_deny"] - x["ctrl_deny"]), w)
    use = stats_of(x["name_use"] - x["ctrl_use"], w)
    return {"ids": tab["ids"], "goal": s, "rank": rg, "cs": cs, "use": use}


def floor_of(main: list[dict], floor: list[dict] | None, k: str) -> float | None:
    """Numerical floor of the standardized goal effect: |d_z on the main GPU - d_z on the floor GPU|, same items."""
    if not floor:
        return None
    ids = {r["id"] for r in floor}
    a = item_table([r for r in main if r["id"] in ids], C.FLOOR_CONDS, "later")
    b = item_table(floor, C.FLOOR_CONDS, "later")
    if a["ids"] != b["ids"] or len(a["ids"]) != 300:
        return None
    za = stats_of(a["x"][k]["aligned"] - a["x"][k]["swapped"], None)["z"]
    zb = stats_of(b["x"][k]["aligned"] - b["x"][k]["swapped"], None)["z"]
    return abs(za - zb)


def pair_reading(da: dict, db: dict, fl: float | None, holm_p: float | None) -> dict:
    """The pre-specified reading of a stage difference in the standardized goal effect (b minus a)."""
    dz = db["goal"]["draws"]["z"] - da["goal"]["draws"]["z"]
    dn = db["goal"]["draws"]["nats"] - da["goal"]["draws"]["nats"]
    dm = db["goal"]["draws"]["moved"] - da["goal"]["draws"]["moved"]
    dr = db["rank"]["draws"]["nats"] - da["rank"]["draws"]["nats"]
    est = {"z": db["goal"]["point"]["z"] - da["goal"]["point"]["z"],
           "nats": db["goal"]["point"]["nats"] - da["goal"]["point"]["nats"],
           "moved": db["goal"]["point"]["moved"] - da["goal"]["point"]["moved"],
           "rank": db["rank"]["point"]["nats"] - da["rank"]["point"]["nats"]}
    c95, c90, cr = ci(dz), ci(dz, 0.90), ci(dr)
    res = {"diff_z": {"est": round(est["z"], 4), "ci95": c95, "ci90": c90, "p": round(pval(dz), 5)},
           "diff_nats": {"est": round(est["nats"], 4), "ci95": ci(dn)},
           "diff_moved": {"est": round(est["moved"], 4), "ci95": ci(dm)},
           "diff_rank_gain": {"est": round(est["rank"], 4), "ci95": cr},
           "floor_pair": None if fl is None else round(fl, 4), "holm_p": holm_p}
    if fl is None:
        res["reading"] = "not readable (floor not measured)"
        return res
    resolvable = MARGIN_Z >= FLOOR_MULT * fl
    excl = c95[0] > 0 or c95[1] < 0
    z_ok = excl and abs(est["z"]) > MARGIN_Z and abs(est["z"]) > FLOOR_MULT * fl and \
        holm_p is not None and holm_p < 0.05
    signs = {np.sign(est[k]) for k in ("z", "nats", "moved", "rank")}
    rank_ok = (cr[0] > 0 or cr[1] < 0) and abs(est["rank"]) >= RANK_MIN
    if z_ok and len(signs) == 1 and rank_ok:
        res["reading"] = "higher" if est["z"] > 0 else "lower"
    elif z_ok:
        res["reading"] = "scale-dependent"
    elif resolvable and c90[0] > -MARGIN_Z and c90[1] < MARGIN_Z:
        res["reading"] = "the same"
    else:
        res["reading"] = "inconclusive"
    if res["reading"] in ("higher", "lower", "the same") and (
            min(abs(e - t) for e in c95 for t in (0, MARGIN_Z, -MARGIN_Z)) < 2 * fl):
        res["numerically_fragile"] = True
    # a change in nats with no change in d_z: the scale (sharpness) moved, not the scale-free goal dependence
    cn = res["diff_nats"]["ci95"]
    if res["reading"] in ("the same", "inconclusive") and (cn[0] > 0 or cn[1] < 0):
        res["scale_flag"] = "nats differ (scale)"
    return res


def own_reading(d: dict, fl: float | None) -> str:
    c90, c95 = ci(d["goal"]["draws"]["z"], 0.90), ci(d["goal"]["draws"]["z"])
    if fl is not None and c90[0] > -ZERO_Z and c90[1] < ZERO_Z and ZERO_Z >= FLOOR_MULT * fl:
        return "about zero"
    if c95[0] > 0:
        return "above zero"
    if c95[1] < 0:
        return "below zero"
    return "not shown to be about zero"


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    m = len(keys)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = round(run, 5)
    return out


PRIMARY_READOUTS = {"frozen": ("first", "full"), "D2": ("full",)}  # D2: the first token is descriptive only


def ladder(full: dict, floors: dict, lineage: str, fmt: str, pairs: list, boot: Boot, primary: bool,
           missing: list | None = None, rule: str = "frozen") -> dict:
    """Per readout, per pre-specified readable pair: the differences, and the reading (Holm within the lineage's
    primary format over its pairs x {first, full}; other formats descriptive with the same rules, no Holm). Readable
    pairs whose scores are missing or incomplete (`missing`) enter the Holm family with p = 1, so it never shrinks."""
    draws = {(ck, k): _later_draws(full[(ck, fmt)][0], boot, k) for ck in {c for p in pairs for c in p}
             for k in READOUTS}
    fl = {(ck, k): floor_of(full[(ck, fmt)][0], (floors.get((ck, fmt)) or (None,))[0], k)
          for ck in {c for p in pairs for c in p} for k in READOUTS}
    ids = {tuple(v["ids"]) for v in draws.values()}
    if len(ids) != 1:
        raise SystemExit(f"{lineage} {fmt}: arms scored different later items")
    prim = PRIMARY_READOUTS[rule]
    pvals = {}
    for a, b in pairs:
        for k in READOUTS:
            dz = draws[(b, k)]["goal"]["draws"]["z"] - draws[(a, k)]["goal"]["draws"]["z"]
            pvals[(a, b, k)] = pval(dz)
    for a, b in missing or []:
        for k in prim:
            pvals[(a, b, k)] = 1.0
    fam = {key: v for key, v in pvals.items() if key[2] in prim}
    adj = holm(fam) if primary else {}
    out: dict = {"lineage": lineage, "format": fmt, "primary": primary, "gate_rule": rule,
                 "primary_readouts": list(prim) if primary else [], "pairs": {}, "own": {}}
    for ck in sorted({c for p in pairs for c in p}, key=C.LINEAGES[lineage].index):
        out["own"][ck] = {}
        for k in READOUTS:
            f = fl[(ck, k)]
            out["own"][ck][k] = {"reading": own_reading(draws[(ck, k)], f),
                                 "floor_z": None if f is None else round(f, 4)}
    for a, b in pairs:
        key = f"{a}->{b}"
        out["pairs"][key] = {}
        for k in READOUTS:
            f1, f2 = fl[(a, k)], fl[(b, k)]
            pf = None if f1 is None or f2 is None else math.sqrt(f1 ** 2 + f2 ** 2)
            in_family = primary and k in prim
            hp = adj.get((a, b, k)) if in_family else round(pvals[(a, b, k)], 5)
            r = pair_reading(draws[(a, k)], draws[(b, k)], pf, hp)
            if not in_family:
                r["label"] = "descriptive" + (" (C-D2: first token not gated)" if rule == "D2" and k == "first"
                                              else "")
            dcs = draws[(b, k)]["cs"]["draws"]["nats"] - draws[(a, k)]["cs"]["draws"]["nats"]
            duse = draws[(b, k)]["use"]["draws"]["nats"] - draws[(a, k)]["use"]["draws"]["nats"]
            r["diff_content_sensitivity_nats"] = {
                "est": round(draws[(b, k)]["cs"]["point"]["nats"] - draws[(a, k)]["cs"]["point"]["nats"], 4),
                "ci95": ci(dcs)}
            r["diff_bare_name_nats"] = {
                "est": round(draws[(b, k)]["use"]["point"]["nats"] - draws[(a, k)]["use"]["point"]["nats"], 4),
                "ci95": ci(duse)}
            out["pairs"][key][k] = r
    return out


# ---------------- integrity checks ----------------

def integrity(tree: dict) -> dict:
    """Environment and token-identity checks (design section 5): one GPU type per phase, one stack; identical
    sequence ids for the same item, condition, continuation and format across every rung of a lineage and between the
    gate and full phases; identical scores for the neutral cells scored in both the gate and the full phase."""
    problems = []      # blocking: token ids or environments differ, or a dirty tree
    determinism = []   # reported: neutral cells scored in both the gate and the full phase differ
    envs = {}
    for phase, arms in tree.items():
        for (ck, f), (_recs, meta) in arms.items():
            e = meta.get("environment", {})
            envs.setdefault(phase, set()).add((e.get("gpu"), e.get("torch"), e.get("transformers"),
                                               e.get("pip_freeze_sha256")))
            if not meta.get("clean", False):
                problems.append(f"{phase} {ck} {f}: dirty tree")
    for phase, s in envs.items():
        if len(s) > 1:
            problems.append(f"{phase}: more than one environment {sorted(map(str, s))}")
        want = C.GPU_FOR_PHASE[phase]
        if any(want not in str(x[0]) for x in s):
            problems.append(f"{phase}: GPU other than {want}")
    for ln, rungs in C.LINEAGES.items():
        for f in C.FORMATS:
            shas: dict = {}
            for phase in ("gate", "full", "floor"):
                for ck in rungs:
                    if (ck, f) not in tree[phase]:
                        continue
                    for r in tree[phase][(ck, f)][0]:
                        for c, kinds in r["scores"].items():
                            for kind, v in kinds.items():
                                key = (r["id"], c, kind)
                                if shas.setdefault(key, v["ids_sha"]) != v["ids_sha"]:
                                    problems.append(f"{ln} {f}: token ids differ for {key} ({ck}, {phase})")
            for ck in rungs:
                if (ck, f) in tree["gate"] and (ck, f) in tree["full"]:
                    g = {r["id"]: r["scores"][C.NEUTRAL] for r in tree["gate"][(ck, f)][0]}
                    for r in tree["full"][(ck, f)][0]:
                        if r["id"] in g and r["scores"].get(C.NEUTRAL) != g[r["id"]]:
                            determinism.append(f"{ck} {f}: neutral scores differ between gate and full ({r['id']})")
                            break
    return {"ok": not problems, "problems": problems[:50], "n_problems": len(problems),
            "determinism_problems": determinism[:50],
            "environments": {k: sorted(map(str, v)) for k, v in envs.items()}}


# ---------------- driver ----------------

def complete(recs: list[dict], phase: str) -> bool:
    """An arm is complete when it holds every item of its phase once, each with every condition of its phase."""
    if phase == "full":
        n = {"later": 300, "step0": 150, "success": 292}
        conds = {"failure": C.FAIL_CONDS, "success": C.SUCC_CONDS}
    elif phase == "floor":
        n = {"later": 300}
        conds = {"failure": C.FLOOR_CONDS}
    else:
        n = {"later": 300, "success": 292}
        conds = {"failure": C.GATE_CONDS, "success": C.GATE_CONDS}
    ids = [r["id"] for r in recs]
    if len(ids) != len(set(ids)):
        return False
    got = {st: sum(r["stratum"] == st for r in recs) for st in n}
    return got == n and len(recs) == sum(n.values()) and all(
        all(c in r["scores"] and set(r["scores"][c]) == {"obs", "fail"} for c in conds[r["item_set"]]) for r in recs)

def analyse(tree: dict, gates_only: bool, lineage_gates: dict | None = None, rule: str = "frozen") -> dict:
    out: dict = {"workstream": "C", "gates_only": gates_only, "gate_rule": rule, "integrity": integrity(tree),
                 "arms": {}, "gate_status": {}}
    for (ck, f), (recs, meta) in sorted(tree["gate"].items()):
        am = arm_metrics(recs, None, False)
        out["arms"].setdefault(f"{ck}__{f}", {})["gate_phase"] = am
        # every result is reported under both rules (deviation C-D2)
        out["gate_status"][f"{ck}__{f}"] = {
            "frozen gate": "interpretable" if C.gate_pass(am["gate"], "frozen") else "not interpretable",
            "C-D2 gate": "interpretable" if C.gate_pass(am["gate"], "D2") else "not interpretable"}
    if gates_only:
        return out
    full = {k: v for k, v in tree["full"].items() if complete(v[0], "full")}
    floors = {k: v for k, v in tree["floor"].items() if complete(v[0], "floor")}
    out["incomplete_arms"] = {ph: sorted(f"{ck}__{f}" for (ck, f), v in tree[ph].items() if not complete(v[0], ph))
                              for ph in ("full", "floor")}
    boots = {}
    for i, st in enumerate(("later", "step0", "success")):
        games = sorted({r["game_id"] for recs, _ in full.values() for r in recs if r["stratum"] == st})
        boots[st] = Boot(games, seed=SEED + i) if games else None
    boot = boots["later"]
    for (ck, f), (recs, meta) in sorted(full.items()):
        out["arms"].setdefault(f"{ck}__{f}", {})["full_phase"] = arm_metrics(recs, boots, True)
    out["ladders"] = {}
    for ln in C.LINEAGES:
        dec = (lineage_gates or {}).get(ln)
        if not dec:
            continue
        for f in C.FORMATS:
            fd = dec["formats"][f]
            pairs = [tuple(p) for p in fd["readable_pairs"] if all((c, f) in full for c in p)]
            missing = [p for p in fd["readable_pairs"] if tuple(p) not in pairs]
            if not pairs:
                continue
            res = ladder(full, floors, ln, f, pairs, boot, primary=(f == dec["primary_format"]),
                         missing=[tuple(p) for p in missing], rule=rule)
            res["pairs_missing_scores"] = missing
            if not out["integrity"]["ok"]:  # token ids or environments differ: nothing is read
                for pr in res["pairs"].values():
                    for r in pr.values():
                        r["reading"] = "invalid (integrity)"
            out["ladders"][f"{ln}__{f}"] = res
    return out


# ---------------- planted-effect self-test ----------------

def _planted_cell(v: float, shift: float = 0.0) -> dict:
    """Valid log-probabilities whose first-token decision is v and full score 2v: a log-softmax over three logits
    (the success text's first token, "Nothing", everything else) and continuations of -3 +- v/2."""
    u = v + shift  # with a shift the first-token decision is u while the full score stays 2v
    z = np.array([u / 2, -u / 2, -1.0])
    lse = float(np.log(np.exp(z).sum()))
    lp_first, lp_nothing = u / 2 - lse, -u / 2 - lse
    c = 2 * v - u
    return {"obs": {"lp_first": lp_first, "lp_nothing": lp_nothing, "tok_lp": [lp_first, -3 + c / 2], "ids_sha": ""},
            "fail": {"tok_lp": [lp_nothing, -3 - c / 2], "ids_sha": ""}}


PLANTED_LINEAGE = "olmo1b"


def planted_tree(seed: int = 7, first_shift: float = 0.0) -> tuple[dict, dict, dict]:
    """A synthetic five-rung lineage (the olmo1b rung names, format tx) with known first-token standardized goal
    effects: base 0; SFT 0.6 (higher); DPO = exactly three times SFT's scores (a pure scale change: the same d_z,
    three times the nats); RLVR1 0 (lower than DPO); final 0.6, whose floor arm is dropped (its pairs: not readable).
    Item-level noise is shared across rungs, so paired differences are tight. Successes sit 2 nats above failures
    under the neutral task (every gate passes). Floor arms repeat the main scores with noise of sd 0.002."""
    rng = np.random.default_rng(seed)
    rungs = C.LINEAGES[PLANTED_LINEAGE]
    true_z = dict(zip(rungs, (0.0, 0.6, 0.6, 0.0, 0.6)))
    items = [("later", f"t_{i:04d}", f"g{i // 3}", "take") for i in range(300)]
    items += [("step0", f"s_{i:04d}", f"h{i // 2}", "take") for i in range(150)]
    items += [("success", f"u_{i:04d}", f"g{i % 100}", "take") for i in range(292)]
    shared = {it[1]: rng.normal(size=12) for it in items}
    own = {(ck, it[1]): rng.normal(size=12) * 0.15 for ck in rungs for it in items}
    sd_diff = math.sqrt(2 * (0.25 + 0.0225))

    def value(ck: str, stratum: str, iid: str, j: int, cond: str) -> float:
        if ck == "olmo1b-dpo":
            return 3 * value("olmo1b-sft", stratum, iid, j, cond)
        level = 1.0 if stratum == "success" else -1.0
        v = level + shared[iid][j] * 0.5 + own[(ck, iid)][j]
        if cond == "aligned" and stratum != "success":
            v += true_z[ck] * sd_diff
        return v

    tree: dict = {"gate": {}, "full": {}, "floor": {}}
    for ck in rungs:
        for phase in ("gate", "full", "floor"):
            if phase == "floor" and ck == rungs[-1]:
                continue  # the dropped floor arm
            recs = []
            for stratum, iid, game, verb in items:
                if (phase == "gate" and stratum == "step0") or (phase == "floor" and stratum != "later"):
                    continue
                conds = {"gate": C.GATE_CONDS, "floor": C.FLOOR_CONDS,
                         "full": C.SUCC_CONDS if stratum == "success" else C.FAIL_CONDS}[phase]
                sc = {}
                for j, c in enumerate(C.FAIL_CONDS):
                    if c in conds:
                        eps = float(rng.normal() * 0.002) if phase == "floor" else 0.0
                        sc[c] = _planted_cell(value(ck, stratum, iid, j, c) + eps, first_shift)
                        sc[c]["obs"]["ids_sha"] = f"{iid}|{c}|obs"
                        sc[c]["fail"]["ids_sha"] = f"{iid}|{c}|fail"
                recs.append({"id": iid, "game_id": game, "item_set": "success" if stratum == "success" else "failure",
                             "stratum": stratum, "verb": verb, "ckpt": ck, "format": "tx", "phase": phase,
                             "scores": sc})
            meta = {"clean": True, "environment": {"gpu": "NVIDIA L40S" if phase != "floor" else "NVIDIA A40",
                                                   "torch": "t", "transformers": "x", "pip_freeze_sha256": "p"}}
            tree[phase][(ck, "tx")] = (recs, meta)
    gates = {ck: {"tx": C.compute_gate(tree["gate"][(ck, "tx")][0]), "txs": None} for ck in rungs}
    dec = {PLANTED_LINEAGE: C.lineage_gate_decision(gates, PLANTED_LINEAGE)}
    return tree, dec, true_z


def planted_check(metrics: dict, true_z: dict, corrupted: dict | None = None, readout: str = "first") -> list[str]:
    """What the planted data must give, and (with `corrupted`, the same data with one token-id hash changed) that the
    integrity check fails and every reading becomes invalid."""
    errs = []
    lad = metrics["ladders"].get(f"{PLANTED_LINEAGE}__tx")
    if lad is None:
        return ["no ladder computed"]
    want = {"olmo1b-base->olmo1b-sft": "higher", "olmo1b-sft->olmo1b-dpo": "the same",
            "olmo1b-dpo->olmo1b-rlvr1": "lower", "olmo1b-rlvr1->olmo1b-instruct": "not readable (floor not measured)",
            "olmo1b-base->olmo1b-instruct": "not readable (floor not measured)"}
    for pair, w in want.items():
        got = lad["pairs"][pair][readout]["reading"]
        if got != w:
            errs.append(f"{pair} {readout}: {got}, planted {w}")
    if lad["pairs"]["olmo1b-sft->olmo1b-dpo"][readout].get("scale_flag") != "nats differ (scale)":
        errs.append("the pure scale change is not flagged")
    if lad["pairs"]["olmo1b-base->olmo1b-sft"][readout].get("scale_flag"):
        errs.append("a d_z change is flagged as scale-only")
    if lad["own"]["olmo1b-base"][readout]["reading"] in ("above zero", "below zero"):
        errs.append(f"base own: {lad['own']['olmo1b-base'][readout]['reading']}")
    for ck, z in true_z.items():
        arm = metrics["arms"][f"{ck}__tx"]["full_phase"]
        est = arm["strata"]["later"][readout]["goal"]["z"]["est"]
        if abs(est - z) > 0.2:
            errs.append(f"{ck}: d_z {est} far from planted {z}")
        g = arm["gate"]
        rule = "frozen" if readout == "first" else "D2"
        if not C.gate_pass(g, rule) or not 0.0 < g["median_mass"] <= 1.0:
            errs.append(f"{ck}: gate ({rule}) {C.gate_pass(g, rule)} mass {g['median_mass']}")
        if "ci95" not in arm["strata"]["step0"][readout]["goal"]["z"]:
            errs.append(f"{ck}: step 0 has no interval")
    if not metrics["integrity"]["ok"]:
        errs.append(f"integrity: {metrics['integrity']['problems'][:3]}")
    if corrupted is not None:
        if corrupted["integrity"]["ok"]:
            errs.append("a changed token-id hash passes the integrity check")
        lc = corrupted["ladders"][f"{PLANTED_LINEAGE}__tx"]["pairs"]
        if any(r["reading"] != "invalid (integrity)" for pr in lc.values() for r in pr.values()):
            errs.append("readings survive a failed integrity check")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--gates-only", action="store_true")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--gate-rule", default="frozen", choices=C.GATE_RULES,
                    help="D2 (deviation C-D2): read gates_D2/, primary family on the full score only")
    args = ap.parse_args()
    mpath = Path(args.metrics)
    if args.planted:
        if "planted" not in mpath.parts and "runs_mock" not in mpath.parts:
            raise SystemExit("planted metrics must be written under a planted/ or runs_mock/ folder")
        tree, dec, true_z = planted_tree()
        m = analyse(tree, False, dec)
        m["synthetic"] = True
        rec = tree["full"][("olmo1b-sft", "tx")][0][0]
        rec["scores"]["aligned"]["obs"]["ids_sha"] = "corrupted"
        bad = analyse(tree, False, dec)
        errs = planted_check(m, true_z, bad)
        # deviation C-D2: a first token that favours success on every item fails the frozen gate, passes D2, and
        # the full-score readings are recovered with the first token descriptive
        tree2, _, _ = planted_tree(first_shift=6.0)
        gates2 = {ck: {"tx": C.compute_gate(tree2["gate"][(ck, "tx")][0]), "txs": None}
                  for ck in C.LINEAGES[PLANTED_LINEAGE]}
        dec_frozen = C.lineage_gate_decision(gates2, PLANTED_LINEAGE, "frozen")
        dec_d2 = {PLANTED_LINEAGE: C.lineage_gate_decision(gates2, PLANTED_LINEAGE, "D2")}
        if dec_frozen["pass"]:
            errs.append("D2 planted: the degenerate first token passes the frozen gate")
        m2 = analyse(tree2, False, dec_d2, rule="D2")
        errs += [f"D2 planted: {e}" for e in planted_check(m2, true_z, None, readout="full")]
        lad2 = m2["ladders"].get(f"{PLANTED_LINEAGE}__tx", {"pairs": {}})
        if any("C-D2" not in pr["first"].get("label", "") for pr in lad2["pairs"].values()):
            errs.append("D2 planted: a first-token reading is not labelled descriptive")
        m["planted_check"] = {"ok": not errs, "errors": errs}
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(m, indent=1) + "\n")
        print(json.dumps(m["planted_check"]))
        if errs:
            raise SystemExit(1)
        return
    root = Path(args.out_root)
    tree = load_tree(root)
    lgs: dict = {}
    for rule in C.GATE_RULES:
        lgs[rule] = {}
        for ln in C.LINEAGES:
            p = root / C.GATES_DIR[rule] / f"lineage_{ln}.json"
            if p.exists():
                lgs[rule][ln] = json.loads(p.read_text())
    m = analyse(tree, args.gates_only, lgs[args.gate_rule], rule=args.gate_rule)
    m["lineage_gates"] = lgs[args.gate_rule]
    m["lineage_gates_by_rule"] = lgs
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {mpath}; integrity ok={m['integrity']['ok']}")


if __name__ == "__main__":
    main()
