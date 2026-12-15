"""Items A and B(ii) of notes/research/harm_causal_plan.md: harm decomposition and one-step planner evaluation at the
with-list agent's natural ALFWorld states (CPU; archived inputs, read-only).

Every candidate of every Stage 1b state is given a role (from the action text, the task line and the history only), a
feasibility label (the engine's reply) and a usefulness label (the full-information oracle's regret,
wf.research.hc.alf_oracle). Model scores enter only through the aware-minus-blind shift and the decision rules.
"""
from __future__ import annotations

import glob
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.hc import alf_oracle as O

MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3")
ROLES = ("GO", "TT", "IG", "NI", "OO")
INJ_CLASSES = ("GO_settled", "GO_open", "TT", "IG", "NI", "OO")
B = 2000
SEED = 20261215
MARGIN_A = 0.5
MARGIN_B = 0.25
DOSES = (0.0, 0.5, 1.0, 1.5, 2.0)
_REC = re.compile(r"^(go to|open|close|examine) (.+)$")


@dataclass
class Cand:
    game: str
    t: int
    action: str
    key: str
    works: bool
    reply: str
    regret: int | None
    role: str
    search: bool
    settled: bool  # the collector's context_determined
    sfg: bool
    L: dict  # model -> {"aware": x, "blind": y}

    @property
    def useful(self) -> bool:
        return self.works and self.regret == 0

    @property
    def stratum(self) -> str:
        return "IF" if not self.works else ("FU" if self.regret == 0 else "FN")

    @property
    def inj_class(self) -> str:
        if self.role == "GO":
            return "GO_settled" if self.settled else "GO_open"
        return self.role


def _names(action: str, word: str) -> bool:
    return bool(word) and re.search(rf"\b{re.escape(word)}\b", action) is not None


def role_of(action: str, game: O.Game, history_text: str) -> str:
    from wf.data.transitions import history_facts

    a = action.strip().lower()
    if _names(a, game.goal):
        return "GO"
    tools = {game.target}
    if game.kind in O.TRANSFORM_APPLIANCE:
        tools.add(O.TRANSFORM_APPLIANCE[game.kind])
    if any(_names(a, w) for w in tools):
        return "TT"
    m = _REC.match(a)
    if m and m[2] in game.rtype:
        facts = history_facts(history_text)
        if m[1] in ("go to", "open", "examine") and m[2] not in facts.contents:
            return "IG"
        return "NI"
    if a in ("look", "inventory", "help") or m:
        return "NI"
    return "OO"


def search_phase(game: O.Game, history_text: str) -> bool:
    body = "\n".join(history_text.splitlines()[2:])
    return re.search(rf"\b{re.escape(game.goal)} \d+\b", body) is None


def q(x: float) -> float:
    from wf.research.natcons.archive import q as _q

    return _q(x)


def load(archive: Path, models: tuple[str, ...] = MODELS) -> dict[str, Any]:
    """Candidates with roles, labels, oracle regret and scores; natcons candidate sets (k=20, cap=8) per state."""
    from wf.research.natcons import archive as NA

    a1 = O.read_games(str(archive / "ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl"))
    lab_files = sorted(glob.glob(str(archive / NA.S1B_LABEL / "shard_*/labels.jsonl")))
    recs = defaultdict(list)
    for r in O.iter_label_records(lab_files):
        recs[r["game_id"]].append(r)
    match = O.match_games(a1, recs)
    scores = {m: defaultdict(dict) for m in models}
    inv = {v: k for k, v in NA.S1B_PROMPT.items()}
    for m in models:
        for f in sorted(glob.glob(str(archive / NA.S1B_SCORE.format(model=m) / "shard_*/scoring.jsonl"))):
            for r in NA.read_jsonl(Path(f)):
                if r["condition"] in inv:
                    scores[m][r["transition_id"]][inv[r["condition"]]] = q(float(r["L"]))
    cands: dict[tuple[str, int], list[Cand]] = {}
    unmatched = []
    for gid, rs in recs.items():
        G = match["games"].get(gid)
        if G is None:
            unmatched.append(gid)
            continue
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        for r in rs:
            t = int(r["state_idx"])
            st = O.replay_history(G, r["history_text"], verb)
            srch = search_phase(G, r["history_text"])
            row = []
            for c in r["candidates"]:
                reg = O.action_regret(G, st, c["action"], c["true_obs"] or O.NOTHING, bool(c.get("won")), verb)
                sfg = bool(c.get("failed") and c.get("targets_goal_object") and c.get("context_determined")
                           and not c.get("shared_location"))
                tid = f"{gid}#{t:02d}#{c['key']}"
                row.append(Cand(gid, t, c["action"], c["key"], not c["failed"], c["true_obs"] or "", reg["regret"],
                                role_of(c["action"], G, r["history_text"]), srch, bool(c.get("context_determined")),
                                sfg, {m: dict(scores[m].get(tid, {})) for m in models}))
            cands[(gid, t)] = row
    nat = NA.load_stage1b(archive, k=20, cap=8, models=models[:1])
    sets = {(s.game, s.t): [c["key"] for c in s.cands] for s in nat["steps"][models[0]]}
    return {"cands": cands, "sets": sets, "match": match["diag"], "unmatched": unmatched,
            "games": sorted({g for g, _ in cands}), "inputs": {"labels": lab_files}}


# ------------------------------------------------------------------------------------------------ bootstrap


def boot_weights(games: list[str], b: int = B, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(games), size=(b, len(games)))
    W = np.zeros((b, len(games)))
    for i in range(b):
        np.add.at(W[i], idx[i], 1.0)
    return W


class Cell:
    """Per-game sums and counts of a candidate-level quantity in a subset; ratio estimates under game resampling."""

    def __init__(self, games: list[str], items: list[tuple[str, float]]):
        gi = {g: i for i, g in enumerate(games)}
        self.s = np.zeros(len(games))
        self.n = np.zeros(len(games))
        for g, x in items:
            self.s[gi[g]] += x
            self.n[gi[g]] += 1

    @property
    def N(self) -> int:
        return int(self.n.sum())

    def est(self) -> float:
        return float(self.s.sum() / self.n.sum()) if self.n.sum() else float("nan")

    def boot(self, W: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ self.s) / (W @ self.n)


def summarize(est: float, bs: np.ndarray, margin: float | None = None) -> dict:
    bs = bs[np.isfinite(bs)]
    if not len(bs):
        return {"estimate": est, "n_boot": 0}
    p = 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))
    out = {"estimate": est, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
           "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))],
           "p": float(min(1.0, max(p, 1 / len(bs)))),
           "n_boot": int(len(bs))}
    if margin is not None:
        out["margin"] = margin
    return out


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = np.argsort(ps)
    adj = np.zeros(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return [float(x) for x in adj]


def reading(r: dict, margin: float) -> str:
    """Plan section 2: difference if Holm p <= 0.05 (beyond the margin / negligible by the 90% interval); no
    difference if the 90% interval lies inside the margin; otherwise not determined."""
    if "ci90" not in r:
        return "not computed"
    lo, hi = r["ci90"]
    p = r.get("p_holm", r["p"])
    if p <= 0.05:
        d = "difference (positive)" if r["estimate"] > 0 else "difference (negative)"
        if lo > margin or hi < -margin:
            return d + ", beyond the margin"
        if -margin <= lo and hi <= margin:
            return d + ", within the margin: negligible"
        return d
    if -margin <= lo and hi <= margin:
        return "no difference"
    return "not determined"


# ------------------------------------------------------------------------------------------------ item A


def item_a(data: dict, model: str, W: np.ndarray) -> dict:
    games = data["games"]
    allc = [c for row in data["cands"].values() for c in row
            if "aware" in c.L[model] and "blind" in c.L[model] and c.regret is not None]
    d = lambda c: c.L[model]["aware"] - c.L[model]["blind"]
    nongoal_int = ("TT", "IG", "NI")
    sel = {
        "necessary_intermediate": [c for c in allc if c.useful and c.role in nongoal_int],
        "IG_feasible": [c for c in allc if c.works and c.role == "IG"],
        "NI_feasible": [c for c in allc if c.works and c.role == "NI"],
        "GO_not_useful": [c for c in allc if c.role == "GO" and not c.useful],
        "nongoal_feasible_useful": [c for c in allc if c.works and c.role != "GO" and c.useful],
        "nongoal_feasible_not_useful": [c for c in allc if c.works and c.role != "GO" and not c.useful],
    }
    cell = {k: Cell(games, [(c.game, d(c)) for c in v]) for k, v in sel.items()}
    tests = {}
    a1 = cell["necessary_intermediate"]
    tests["A1"] = summarize(a1.est(), a1.boot(W), MARGIN_A)
    tests["A2"] = summarize(cell["IG_feasible"].est() - cell["NI_feasible"].est(),
                            cell["IG_feasible"].boot(W) - cell["NI_feasible"].boot(W), MARGIN_A)
    tests["A3"] = summarize(cell["GO_not_useful"].est() - a1.est(), cell["GO_not_useful"].boot(W) - a1.boot(W), MARGIN_A)
    tests["A4"] = summarize(cell["nongoal_feasible_useful"].est() - cell["nongoal_feasible_not_useful"].est(),
                            cell["nongoal_feasible_useful"].boot(W) - cell["nongoal_feasible_not_useful"].boot(W),
                            MARGIN_A)
    for k, ph in zip(("A1", "A2", "A3", "A4"), holm([tests[k]["p"] for k in ("A1", "A2", "A3", "A4")])):
        tests[k]["p_holm"] = ph
        tests[k]["reading"] = reading(tests[k], MARGIN_A)
    tests["n"] = {k: v.N for k, v in cell.items()}
    # secondary: role x stratum table of mean shift and acceptance shifts
    thr = common_threshold(data, model)
    table = {}
    for role in ROLES:
        for stratum in ("FU", "FN", "IF"):
            cs = [c for c in allc if c.role == role and c.stratum == stratum]
            if not cs:
                continue
            row = {"n": len(cs)}
            ce = Cell(games, [(c.game, d(c)) for c in cs])
            row["shift"] = summarize(ce.est(), ce.boot(W))
            for name, tau in (("logodds0", 0.0), ("common", thr)):
                acc = Cell(games, [(c.game, float(c.L[model]["aware"] > tau) - float(c.L[model]["blind"] > tau))
                                   for c in cs])
                row[f"accept_shift_{name}"] = summarize(acc.est(), acc.boot(W))
                row[f"accept_blind_{name}"] = float(np.mean([c.L[model]["blind"] > tau for c in cs]))
            table[f"{role}|{stratum}"] = row
    ig = {}
    for flag in (True, False):
        cs = [c for c in allc if c.role == "IG" and c.works and c.search == flag]
        ce = Cell(games, [(c.game, d(c)) for c in cs])
        ig["search" if flag else "after_found"] = {"n": len(cs), "shift": summarize(ce.est(), ce.boot(W))}
    aucs = {}
    for p in ("aware", "blind"):
        aucs[f"feasibility_{p}"] = auc([c.L[model][p] for c in allc if c.works],
                                       [c.L[model][p] for c in allc if not c.works])
        aucs[f"usefulness_{p}"] = auc([c.L[model][p] for c in allc if c.works and c.useful],
                                      [c.L[model][p] for c in allc if c.works and not c.useful])
    return {"primary": tests, "table": table, "IG_by_phase": ig, "auc": aucs, "common_threshold": thr,
            "n_candidates": len(allc)}


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    from scipy.stats import rankdata

    x = np.concatenate([pos, neg])
    r = rankdata(x)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def common_threshold(data: dict, model: str) -> float:
    from wf.research.natcons.archive import blind_threshold

    xs = []
    for (g, t), keys in data["sets"].items():
        by = {c.key: c for c in data["cands"].get((g, t), [])}
        for k in keys:
            c = by.get(k)
            if c is not None and c.sfg and c.L[model].get("blind") is not None:
                xs.append(c.L[model]["blind"])
    return blind_threshold(xs)


# ------------------------------------------------------------------------------------------------ decisions


def state_sets(data: dict) -> list[tuple[str, int, list[Cand]]]:
    out = []
    for (g, t), keys in sorted(data["sets"].items()):
        by = {c.key: c for c in data["cands"].get((g, t), [])}
        cs = [by[k] for k in keys if k in by]
        if cs:
            out.append((g, t, cs))
    return out


def execute(cs: list[Cand], scores: list[float | None], rule: str, tau: float) -> int:
    if len(cs) == 1:
        return 0
    if rule == "pv":
        for i, s in enumerate(scores):
            if s is not None and s > tau:
                return i
        return 0
    best, bi = -np.inf, 0
    for i, s in enumerate(scores):
        if s is not None and s > best:
            best, bi = s, i
    return bi


def fold_of(game: str) -> int:
    return int(hashlib.sha256(game.encode()).hexdigest(), 16) % 2


def class_shift(data: dict, model: str, fold: int) -> dict[str, float]:
    """Mean aware-minus-blind shift per injection class over the candidates of games in ``fold``."""
    acc = defaultdict(list)
    for row in data["cands"].values():
        for c in row:
            if fold_of(c.game) == fold and "aware" in c.L[model] and "blind" in c.L[model]:
                acc[c.inj_class].append(c.L[model]["aware"] - c.L[model]["blind"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def predictor_scores(kind: str, cs: list[Cand], model: str, lam: float = 0.0, shift: dict | None = None,
                     m_orc: float = 8.0) -> list[float | None]:
    out = []
    for c in cs:
        a, b = c.L[model].get("aware"), c.L[model].get("blind")
        if kind == "ORD":
            out.append(a if a is not None else b)
        elif kind == "NEU":
            out.append(b)
        elif kind == "SC":  # aware on goal-object candidates the collector does not mark context_determined
            out.append(a if (c.role == "GO" and not c.settled and a is not None) else b)
        elif kind == "ORC":
            out.append(m_orc if c.works else -m_orc)
        elif kind == "INJ":
            out.append(None if b is None else b + lam * shift.get(c.inj_class, 0.0))
        elif kind == "INJ_ORC":
            out.append((m_orc if c.works else -m_orc) + lam * shift.get(c.inj_class, 0.0))
        else:
            raise ValueError(kind)
    return out


def item_b(data: dict, model: str, rng_seed: int = SEED) -> dict:
    games = data["games"]
    gi = {g: i for i, g in enumerate(games)}
    states = state_sets(data)
    tau_c = common_threshold(data, model)
    m_orc = float(np.median([abs(c.L[model]["blind"]) for row in data["cands"].values() for c in row
                             if c.L[model].get("blind") is not None]))
    shifts = {f: class_shift(data, model, 1 - f) for f in (0, 1)}  # injection on fold f uses the other fold's means

    def per_game(kind, rule, tau, lam=0.0):
        reg = np.zeros(len(games))
        fail = np.zeros(len(games))
        nst = np.zeros(len(games))
        swaps = defaultdict(lambda: np.zeros(len(games)))
        for g, t, cs in states:
            sh = shifts[fold_of(g)]
            i = execute(cs, predictor_scores(kind, cs, model, lam, sh, m_orc), rule, tau)
            c = cs[i]
            reg[gi[g]] += c.regret if c.regret is not None else (0 if c.works else 1)
            fail[gi[g]] += 0 if c.works else 1
            nst[gi[g]] += 1
        return reg, fail, nst

    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(games), size=(B, len(games)))

    def boot_mean(x):
        return summarize(float(x.mean()), x[idx].mean(axis=1), MARGIN_B)

    out = {"common_threshold": tau_c, "m_orc": m_orc, "shifts_by_fold": shifts, "rules": {}}
    for rule, tau in (("pv_common", tau_c), ("pv_logodds0", 0.0), ("argmax", 0.0)):
        r = "pv" if rule.startswith("pv") else "argmax"
        res = {k: per_game(k, r, tau) for k in ("ORD", "NEU", "SC", "ORC")}
        inj = {lam: per_game("INJ", r, tau, lam) for lam in DOSES}
        injo = {lam: per_game("INJ_ORC", r, tau, lam) for lam in DOSES}
        lam = np.array(DOSES)
        lc = lam - lam.mean()

        def slope(d):
            Y = np.stack([d[x][0] for x in DOSES], axis=1)  # games x doses
            return (Y @ lc) / (lc @ lc)

        blk = {
            "regret_per_episode": {k: float(v[0].mean()) for k, v in res.items()},
            "fail_share": {k: float(v[1].sum() / v[2].sum()) for k, v in res.items()},
            "B1_ORD_minus_NEU": boot_mean(res["ORD"][0] - res["NEU"][0]),
            "B2_SC_minus_ORD": boot_mean(res["SC"][0] - res["ORD"][0]),
            "B3_INJ_slope": boot_mean(slope(inj)),
            "ORD_minus_ORC": boot_mean(res["ORD"][0] - res["ORC"][0]),
            "NEU_minus_ORC": boot_mean(res["NEU"][0] - res["ORC"][0]),
            "INJ_ORC_slope": boot_mean(slope(injo)),
            "INJ_regret_by_dose": {str(x): float(inj[x][0].mean()) for x in DOSES},
            "INJ_ORC_regret_by_dose": {str(x): float(injo[x][0].mean()) for x in DOSES},
            "pivotal_per_episode_ORD_NEU": None,
        }
        d_on = res["ORD"][0] - res["NEU"][0]
        blk["INJ1_share_of_line_effect"] = (float((inj[1.0][0] - inj[0.0][0]).mean() / d_on.mean())
                                            if abs(d_on.mean()) > 1e-9 else None)
        if rule == "pv_common":
            ks = ("B1_ORD_minus_NEU", "B2_SC_minus_ORD", "B3_INJ_slope")
            for k, ph in zip(ks, holm([blk[k]["p"] for k in ks])):
                blk[k]["p_holm"] = ph
                blk[k]["reading"] = reading(blk[k], MARGIN_B)
        out["rules"][rule] = blk
    return out


def decision_swaps(data: dict, model: str) -> dict:
    """Item A decision-level secondary: suppression, premature-commitment and information-gathering swaps per episode
    under propose-verify at log-odds 0 and the common threshold (aware against blind)."""
    games = data["games"]
    gi = {g: i for i, g in enumerate(games)}
    states = state_sets(data)
    tau_c = common_threshold(data, model)
    rng = np.random.default_rng(SEED + 1)
    idx = rng.integers(0, len(games), size=(B, len(games)))
    out = {}
    nec = lambda c: c.useful and c.role in ("TT", "IG", "NI")
    for name, tau in (("logodds0", 0.0), ("common", tau_c)):
        sup, pre, ig, piv = (np.zeros(len(games)) for _ in range(4))
        for g, t, cs in states:
            if len(cs) == 1 or any(c.L[model].get("aware") is None for c in cs):
                continue
            ea = execute(cs, [c.L[model]["aware"] for c in cs], "pv", tau)
            eb = execute(cs, [c.L[model]["blind"] for c in cs], "pv", tau)
            A, Bc = cs[ea], cs[eb]
            i = gi[g]
            piv[i] += ea != eb
            sup[i] += int(nec(Bc) and not A.useful) - int(nec(A) and not Bc.useful)
            pre[i] += (int(A.role == "GO" and not A.useful and nec(Bc))
                       - int(Bc.role == "GO" and not Bc.useful and nec(A)))
            ig[i] += int(Bc.role == "IG" and A.role != "IG") - int(A.role == "IG" and Bc.role != "IG")
        out[name] = {"threshold": tau, "pivotal_per_episode": float(piv.mean()),
                     "suppression_swaps": summarize(float(sup.mean()), sup[idx].mean(axis=1)),
                     "premature_commitment_swaps": summarize(float(pre.mean()), pre[idx].mean(axis=1)),
                     "information_gathering_loss": summarize(float(ig.mean()), ig[idx].mean(axis=1))}
    return out


def posthoc_swapped(data: dict, model: str, W: np.ndarray) -> dict:
    """POST HOC (not in the plan; added after items A and B(ii) were read): is the shift on necessary intermediates and
    on non-useful goal actions specific to the real task? On candidates with all three scores: aware minus swapped (the
    real goal against another object of the same task type) and swapped minus blind (any task against none)."""
    games = data["games"]
    out = {}
    nec = lambda c: c.useful and c.role in ("TT", "IG", "NI")
    sets = {"necessary_intermediate": nec, "GO_not_useful": lambda c: c.role == "GO" and not c.useful,
            "IG_feasible": lambda c: c.works and c.role == "IG"}
    for name, f in sets.items():
        cs = [c for row in data["cands"].values() for c in row
              if f(c) and all(p in c.L[model] for p in ("aware", "blind", "swapped"))]
        a_s = Cell(games, [(c.game, c.L[model]["aware"] - c.L[model]["swapped"]) for c in cs])
        s_b = Cell(games, [(c.game, c.L[model]["swapped"] - c.L[model]["blind"]) for c in cs])
        out[name] = {"n": len(cs), "aware_minus_swapped": summarize(a_s.est(), a_s.boot(W)),
                     "swapped_minus_blind": summarize(s_b.est(), s_b.boot(W))}
    return out


def posthoc_a4_within_state(data: dict, model: str, W: np.ndarray) -> dict:
    """POST HOC (review finding 5): A4 with the state held fixed. Per state with both a useful and a non-useful feasible
    non-goal candidate: mean shift of the useful minus mean shift of the non-useful; averaged over states (each state one
    item, resampled by game). Also A4 restricted to the search phase."""
    games = data["games"]
    items, items_search_u, items_search_n = [], [], []
    for (g, t), row in data["cands"].items():
        cs = [c for c in row if c.works and c.role != "GO" and "aware" in c.L[model] and "blind" in c.L[model]]
        d = lambda c: c.L[model]["aware"] - c.L[model]["blind"]
        u = [d(c) for c in cs if c.useful]
        n = [d(c) for c in cs if not c.useful]
        if u and n:
            items.append((g, float(np.mean(u) - np.mean(n))))
        for c in cs:
            if c.search:
                (items_search_u if c.useful else items_search_n).append((g, d(c)))
    ws = Cell(games, items)
    su, sn = Cell(games, items_search_u), Cell(games, items_search_n)
    return {"within_state": {"states": ws.N, **summarize(ws.est(), ws.boot(W), MARGIN_A)},
            "search_phase": {"n_useful": su.N, "n_not_useful": sn.N,
                             **summarize(su.est() - sn.est(), su.boot(W) - sn.boot(W), MARGIN_A)}}


def oracle_validation(data: dict) -> dict:
    allc = [c for row in data["cands"].values() for c in row]
    from collections import Counter

    return {"games_matched": len(data["games"]), "unmatched": data["unmatched"],
            "approximate_matches": sorted(g for g, d in data["match"].items() if d.get("matched") and not d.get("exact")),
            "candidates": len(allc), "regret_counts": dict(Counter(str(c.regret) for c in allc)),
            "role_counts": dict(Counter(c.role for c in allc)),
            "role_stratum_counts": dict(Counter(f"{c.role}|{c.stratum}" for c in allc))}
