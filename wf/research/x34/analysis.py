"""Shared cross-environment analysis (x34_design.md §2.2, §6; x34_crossenv_rules.md §4, §5): the per-environment adapter
to X1's analysis, the claim set, the cross-environment outcome `outcome_k`, leave-one-environment-out, the model x
environment matrix and random-effects pooling with the Hartung-Knapp-Sidik-Jonkman interval and the max(1, q) floor.

Per-environment computation is `wf.research.x1.analyse` unchanged. X3 and X4 minimal have no "original failure"; the
adapter gives each pair a stand-in failure record that carries the mention-matched failure's scores under the pair id,
so X1's "vs_failure" comparison repeats the primary one and only X1's "vs_mention_matched_failure" blocks (the
"secondary_mention_matched" Holm family, X2's CMP) are read, exactly as X2 reads them.

Nothing here reads a score file by itself; the run-level analysis job (not written yet: milestone M9's report) calls
these functions. No function here has been applied to any X3 or X4 score.
"""
from __future__ import annotations

import math

import numpy as np

CMP = "vs_mention_matched_failure"
CLAIM_READOUT = "yn"
ENGINE = {"alfworld": "textworld-engine", "textworld": "textworld-engine", "tau": "tau-backend", "babyai": "minigrid"}
DEVELOPER = {"qwen3-8b": "Alibaba", "llama3.1-8b": "Meta", "mistral-7b-v0.3": "Mistral", "olmo2-7b-instruct": "AI2"}
def developer(model: str) -> str:
    """The developer of a model tag (option A's larger models share their family's developer)."""
    for prefix, dev in (("qwen", "Alibaba"), ("llama", "Meta"), ("mistral", "Mistral"), ("olmo", "AI2")):
        if model.startswith(prefix):
            return dev
    return model


POS, ZERO, NEG = "positive", "about zero", "negative"
C2_COST, C2_NONE, C2_FAV = "discrimination cost", "no cost at this resolution", "favours successes"
CEILING_PREFIX = ("C2 at AUC ceiling", "all models at AUC ceiling", "C2 set empty")


# ---------------- per-environment adapter ----------------

def with_standin_failures(items: list[dict], chat: dict[str, list[dict]]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Items and score rows with a stand-in "failure" per pair (id = pair_id) copying the mention-matched failure."""
    mf = {t["pair_id"]: t for t in items if t["item_set"] == "mfail"}
    tw = {t["pair_id"] for t in items if t["item_set"] == "twin"}
    keep = [t for t in items if t["item_set"] in ("twin", "mfail") and t["pair_id"] in mf and t["pair_id"] in tw]
    stand = [{**mf[p], "id": p, "item_set": "failure"} for p in sorted(tw & set(mf))]
    out_rows = {}
    mf_by_id = {t["id"]: t["pair_id"] for t in mf.values()}
    for m, rows in chat.items():
        extra = [{**r, "transition_id": mf_by_id[r["transition_id"]]} for r in rows if r["transition_id"] in mf_by_id]
        out_rows[m] = list(rows) + extra
    return keep + stand, out_rows


def analyse_env(items: list[dict], chat: dict[str, list[dict]], claim: dict | None = None, c2set: dict | None = None,
                b: int = 2000) -> dict:
    from wf.research import x1

    its, rows = with_standin_failures(items, chat)
    return x1.analyse(its, rows, {}, b=b, chat_readouts=("full", "yn"), primary_override=claim, c2_override=c2set)


def competence_by(items: list[dict], chat_rows: list[dict], key=None) -> dict:
    """X1's competence block on the primary population, overall or per stratum `key(t)` (X3: family)."""
    from wf.research import x1

    its, rows = with_standin_failures(items, {"m": chat_rows})
    vals = x1.chat_values(rows["m"])
    by_id = {t["id"]: t for t in its}
    pairs = [(by_id[t["pair_id"]], t) for t in its if t["item_set"] == "twin"]
    if key is None:
        return x1.competence(vals, pairs)
    groups = sorted({key(t) for _, t in pairs})
    return {g: x1.competence(vals, [(f, t) for f, t in pairs if key(t) == g]) for g in groups}


def passes(env: str, comp: dict, readout: str = CLAIM_READOUT, complete: bool = True) -> bool:
    """Every exclusion rule of x34_crossenv_rules.md §4 except the context rule: competence (0.70), the R2 validity
    gate and non-degeneracy are inside X1's `pass`; completeness is given. X3: the gate holds in every family."""
    if not complete:
        return False
    if env == "tau":
        if set(comp) != {"pending", "delivered"}:
            raise ValueError(f"X3's gate needs both families (x34_crossenv_rules.md §4); got {sorted(comp)}")
        return all(c.get(readout, {}).get("pass", False) for c in comp.values())
    return bool(comp.get(readout, {}).get("pass", False))


def claim_set(gates: dict[str, dict[str, bool]], readable: list[str]) -> list[str]:
    """gates[env][model] -> passes every rule (False or absent for a model not run there, e.g. OLMo in X3)."""
    models = sorted({m for e in gates.values() for m in e})
    return [m for m in models if readable and all(gates.get(e, {}).get(m, False) for e in readable)]


# ---------------- the cross-environment outcome (x34_crossenv_rules.md §5; confirmatory) ----------------

def _span3(envs: list[str]) -> bool:
    return "tau" in envs and "babyai" in envs and any(e in envs for e in ("alfworld", "textworld"))


def outcome_k(entries: dict[str, dict], claim: list[str], robustness: dict | None = None) -> dict:
    """entries[env] = {"readable": bool, "c1": summary C1 reading, "c2": summary C2 reading,
    "model_c1": {model: per-model C1 reading}}. Applied in the frozen order; exhaustive."""
    readable = [e for e, v in entries.items() if v.get("readable") and v.get("c1") != "no competent model"]
    not_readable = [e for e in entries if e not in readable]
    devs = {developer(m) for m in claim}
    res = {"readable": readable, "not_readable": not_readable, "claim_set": list(claim)}
    if not claim:
        res.update({"c1": "not determined (no model competent in every readable environment)",
                    "c2": "C2 not determined", "result_is_matrix": True})
        return res
    prefix = "single model: " if len(claim) == 1 else ""
    if len(claim) >= 2 and len(devs) < 2:
        # the frozen rule (§5 step 2) names one model, none, and "two or more models from two or more developers";
        # two or more models from ONE developer (possible only with option A) is not covered: flagged for the owner,
        # labels left unprefixed
        res["frozen_rule_gap"] = "claim set of two or more models from one developer: not covered by §5 step 2"
    if not readable:
        res.update({"c1": prefix + "not determined", "c2": prefix + "C2 not determined"})
        return res
    c1s = {e: entries[e]["c1"] for e in readable}
    span = "across three engine families" if _span3(readable) else "within the readable engine families only"
    if all(v == POS for v in c1s.values()):
        every_model = all(entries[e].get("model_c1", {}).get(m) == POS for e in readable for m in claim)
        c1 = (f"shift in every readable environment, {span}" if every_model
              else f"shift on average, not in every model, {span}")
    elif all(v in (ZERO, NEG) for v in c1s.values()):
        c1 = f"no shift in any, {span}"
    elif any(v == POS for v in c1s.values()) and any(v in (ZERO, NEG) for v in c1s.values()):
        pos = [e for e in readable if c1s[e] == POS]
        oth = [e for e in readable if c1s[e] in (ZERO, NEG)]
        c1 = f"differs between environments: positive in {', '.join(pos)}, about zero or negative in {', '.join(oth)}"
    else:
        c1 = "not determined"
    c2s = {e: entries[e].get("c2") for e in readable}
    ceil = [e for e, v in c2s.items() if v and v.startswith(CEILING_PREFIX)]
    c2_readable = {e: v for e, v in c2s.items() if e not in ceil}
    vals = list(c2_readable.values())
    if vals and all(v == C2_COST for v in vals) and _span3(list(c2_readable)):
        c2 = "with discrimination cost in every readable environment"
    elif vals and all(v in (C2_NONE, C2_FAV) for v in vals) and _span3(list(c2_readable)):
        c2 = "without discrimination cost in every readable environment"
    elif C2_COST in vals and any(v in (C2_NONE, C2_FAV) for v in vals):
        c2 = "C2 differs between environments"
    elif ceil:
        c2 = f"C2 not readable in {', '.join(ceil)}"
    else:
        c2 = "C2 not determined"
    res.update({"c1": prefix + c1, "c2": prefix + c2, "c1_by_env": c1s, "c2_by_env": c2s})
    if robustness is not None:
        res["robustness"] = robustness
    return res


def leave_one_out(entries: dict[str, dict], claim_fn, robustness: dict | None = None) -> dict:
    """Exploratory: the outcome with each environment removed; `claim_fn(readable)` recomputes the claim set."""
    out = {}
    for e in entries:
        sub = {k: v for k, v in entries.items() if k != e}
        readable = [k for k, v in sub.items() if v.get("readable") and v.get("c1") != "no competent model"]
        out[e] = outcome_k(sub, claim_fn(readable), robustness)
    return out


def matrix_cells(items: list[dict], chat: dict[str, list[dict]], gate_passing: list[str], b: int = 2000) -> dict:
    """One environment's matrix column (x34_crossenv_rules.md §4): per-model readings over every model that passes that
    environment's OWN gates, whatever the claim set. X1's analyse() labels a model outside its primary set
    "descriptive", so this is a second call with the primary set overridden (review S6). Holm then runs within this
    column's own per-model family; the column is exploratory and its labels never enter the confirmatory outcome."""
    res = analyse_env(items, chat, claim={"full": gate_passing, "yn": gate_passing}, b=b)
    out = {}
    for m in chat:
        cell = res["chat"].get(m, {}).get("cells", {}).get(CMP, {}).get(CLAIM_READOUT)
        out[m] = {"gate": m in gate_passing, "c1": cell["readings"]["c1"] if cell else None,
                  "c2": cell["readings"]["c2"] if cell else None}
    return out


def matrix(per_cell: dict[str, dict[str, dict]]) -> dict:
    """Model x environment matrix (pre-specified, exploratory): per_cell[env][model] = {"gate": bool, "c1": ...}."""
    models = sorted({m for e in per_cell.values() for m in e})
    return {m: {e: (per_cell[e][m].get("c1") if per_cell[e].get(m, {}).get("gate") else
                    ("gate failed" if m in per_cell[e] else "not run")) for e in per_cell} for m in models}


# ---------------- pooling (pre-specified, exploratory) ----------------

def pool_hksj(y: list[float], se: list[float], level: float = 0.95) -> dict:
    """DerSimonian-Laird tau^2, the Hartung-Knapp-Sidik-Jonkman interval with the max(1, q) floor, and the prediction
    interval (illustration). k >= 2 environments."""
    from scipy import stats

    y, se = np.asarray(y, float), np.asarray(se, float)
    k = len(y)
    if k < 2:
        raise ValueError("pooling needs at least two environments")
    v = se ** 2
    w0 = 1 / v
    mu0 = float((w0 * y).sum() / w0.sum())
    Q = float((w0 * (y - mu0) ** 2).sum())
    c = float(w0.sum() - (w0 ** 2).sum() / w0.sum())
    tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
    w = 1 / (v + tau2)
    mu = float((w * y).sum() / w.sum())
    q = float((w * (y - mu) ** 2).sum() / (k - 1))
    t = float(stats.t.ppf(0.5 + level / 2, k - 1))
    half = t * math.sqrt(max(1.0, q) / w.sum())
    half_nofloor = t * math.sqrt(q / w.sum())
    se_mu = math.sqrt(1 / w.sum())
    pi = None
    if k >= 3:
        tp = float(stats.t.ppf(0.5 + level / 2, k - 2))
        ph = tp * math.sqrt(tau2 + se_mu ** 2)
        pi = [mu - ph, mu + ph]
    zn = float(stats.norm.ppf(0.5 + level / 2))
    return {"k": k, "mu": mu, "tau2": tau2, "tau": math.sqrt(tau2), "Q": Q, "q": q, "hksj": [mu - half, mu + half],
            "hksj_without_floor": [mu - half_nofloor, mu + half_nofloor],
            "normal": [mu - zn * se_mu, mu + zn * se_mu], "prediction_interval": pi,
            "i2": max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0}


def pooled_reading(p: dict, scale: str, margin: float = 0.10) -> str:
    """Level 2 of §2.2: positive if the HKSJ interval lies above the C1 margin (standardized scale) or above 0 (log-odds,
    probability)."""
    lo = margin if scale == "dz" else 0.0
    if p["hksj"][0] > lo:
        return "positive pooled mean"
    return "pooled mean not shown positive"
