"""Reconcile the public frontier campaign snapshots without credentials or network access.

Run `python3 check_public.py matrix.json accounting.json` in the results directory.
Use files from the same commit. All computation uses the Python standard library.
Checks cover reported token counts, prices, liabilities, stage limits, model identity,
panel coverage and pilot gate arithmetic where the determining counts are published.
This cannot verify provider billing, hidden versions, private transcripts or causal claims.
"""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re

ND = 1_000_000_000
# Frozen 2026-12-25. Each row gives provider, ordinary input, cached input,
# output, and conservative input allowance in integer nanodollars per token.
RATES = {
    "gpt-6-luna": ("openai", 100, 10, 500, 250),
    "gpt-6.1-terra": ("openai", 1000, 50, 5000, 2500),
    "gpt-6.2-sol": ("openai", 2000, 100, 10000, 5000),
    "gpt-6.3-astra": ("openai", 8000, 400, 40000, 20000),
    "deepseek-flash": ("deepseek", 300, 6, 1200, 300),
    "deepseek-v4-pro": ("deepseek", 1320, 44, 3960, 1320),
}
LIMITS = {
    "openai": {"capability": 5, "pilot": 12, "main": 83},
    "deepseek": {"capability": 1, "pilot": 2, "main": 7},
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def count(value):
    require(type(value) is int and value >= 0, "expected a nonnegative integer")
    return value


def money(value):
    require(type(value) in (int, float, Decimal), "expected a dollar amount")
    nd = Decimal(str(value)) * ND
    require(nd.is_finite() and nd >= 0 and nd == nd.to_integral_value(), "invalid dollar precision")
    return int(nd)


def coverage(audit, n):
    require(count(audit["n"]) == n, "wrong audit denominator")
    exact, aligned = count(audit["exact"]), count(audit["aligned"])
    require(exact <= aligned <= n, "impossible score coverage")
    lo, hi = audit["median_mass"]
    require(all(type(x) in (int, float, Decimal) for x in (lo, hi))
            and 0 <= lo <= hi <= 1, "invalid mass bounds")
    return aligned == n and lo >= Decimal("0.5")


def gates(stem, g):
    """Only recompute decisions that have public sufficient statistics."""
    decisions = {}
    if stem == "pilot_score" and "aligned" in g:
        ready = coverage(g, 96)
        nums = [count(g[k]) for k in ("settled_success", "settled_failure", "use_evidence")]
        require(max(nums) <= 12, "house pilot family count")
        ok = ready and min(nums) >= 10
        require(g["pass"] is ok and g["fully_observed"] is (g["exact"] == 96), "house score gate")
        decisions.update(score=ok, fully_observed=g["fully_observed"])
    elif stem == "pilot_behavior":
        for channel in ("prediction", "decision"):
            if channel not in g:
                continue
            x = g[channel]
            pos, neg, valid, truncated = [count(x[k]) for k in
                ("success_correct", "failure_correct", "valid", "truncated")]
            require(count(x["n"]) == 24 and max(pos, neg) <= 8 and pos + neg <= valid
                    and valid + truncated <= 24, "house behavior counts")
            ok = valid >= 23 and not truncated and min(pos, neg) >= 7 and pos + neg >= 15
            require(x["pass"] is ok, "house behavior gate")
            decisions[channel] = ok
    elif stem.endswith("_pilot") and "parsed" in g:
        n = count(g["parsed"])
        pos, neg = map(count, g["correct_by_truth"])
        up, down = map(count, g["guaranteed_by_truth"])
        require(max(pos, neg, up, down) <= 4 and pos + neg <= n <= 8, "world pilot counts")
        behavior = n == 8 and min(pos, neg) >= 3 and pos + neg >= 7
        score = coverage(g["audit"], 8) and min(up, down) >= 3 and up + down >= 7
        require(g["behavior"] is behavior and g["score"] is score, "world pilot gate")
        decisions[stem[:-6] + "_behavior"] = behavior
        decisions[stem[:-6] + "_score"] = score
    return decisions


def check_panels(effort):
    evidence = {}
    for stem, panel in effort["panels"].items():
        n, attempted, done = [count(panel[k]) for k in ("scheduled", "attempted", "completed")]
        require(done <= attempted <= n, "panel coverage")
        require(count(panel.get("exact_answer_scores", 0))
                <= count(panel.get("answer_tokens_observed", 0)) <= done, "panel candidate coverage")
        require(panel["stage"] in ("capability", "pilot", "main"), "panel stage")
        evidence.update(gates(stem, panel.get("gate", {})))
    for key, value in effort["qualified"].items():
        require(type(value) is bool, "invalid qualification indicator")
        if value or key in evidence:
            require(evidence.get(key) is value, "qualification inconsistent with published pilot")
    return len(evidence)


def check(matrix, accounting):
    require(set(matrix) == set(accounting) == set(LIMITS), "provider coverage")
    summary = {}
    for provider, limits in LIMITS.items():
        status, account = matrix[provider], accounting[provider]
        ceiling = status.get("authorization_usd", sum(limits.values()))
        require(type(ceiling) is int and ceiling in ((100,195) if provider=="openai" else (10,60)), "authorization revision")
        if provider=="openai" and ceiling==195:
            limits = {**limits, "main": 178}
        models = status["models"]
        require(set(models) == {m for m, v in RATES.items() if v[0] == provider}, "model coverage")
        stages = dict(capability=count(account["legacy_nd"]), pilot=0, main=count(account["rollout_hold_nd"]))
        attempts = Counter()
        keys, fingerprints = set(), {}
        estimate_total = unknown_total = checked = 0
        for g in account["groups"]:
            m, effort, stage = g["model"], g["effort"], g["stage"]
            k = (m, effort, stage)
            require(k not in keys and m in models and effort in models[m]["efforts"]
                    and stage in limits, "duplicate or invalid accounting group")
            keys.add(k)
            for a, b in (("catalog_created", "catalog_created"), ("returned", "returned_model"),
                         ("catalog_signature", "catalog_signature")):
                require(g.get(a) == models[m].get(b), "catalog or returned identity mismatch")
            for field in ("catalog_signature", "fingerprint_sha256"):
                if field in g:
                    require(re.fullmatch(r"[0-9a-f]{64}", g[field]), "invalid version digest")
            require(fingerprints.setdefault(m, g.get("fingerprint_sha256")) == g.get("fingerprint_sha256"),
                    "inconsistent fingerprint")
            n, done, trunc, unknown = [count(g[field]) for field in ("attempts", "completed", "truncated", "unknown")]
            require(n > 0 and done + trunc + unknown <= n, "group counts")
            attempts[m] += n
            unknown_total += unknown
            charge = count(g["unknown_nd"])
            require((charge > 0) == (unknown > 0), "unknown reservations")
            estimate = 0
            _, base, cached, output, worst = RATES[m]
            for period in ("peak", "offpeak"):
                inp, hits, generated = [count(g[period + "_" + f]) for f in ("input", "cached", "output")]
                require(hits <= inp and (period == "peak" or provider == "deepseek"
                                         or inp + generated == 0), "token or discount eligibility")
                estimate += ((inp - hits) * base + hits * cached + generated * output) // (2 if period == "offpeak" else 1)
                charge += inp * worst + generated * output
            require(estimate == count(g["estimate_nd"]) and charge == count(g["guard_nd"])
                    and charge <= count(g["reservations_nd"]), "group rate or reservation")
            estimate_total += estimate
            stages[stage] += charge
        for m, record in models.items():
            require(record.get("returned_model") in (None, m), "unexpected model identifier")
            if "catalog_created" in record:
                count(record["catalog_created"])
            require(count(record["unique_requests"]) == attempts[m], "per-model request count")
            lower = "low" if m in ("gpt-6.2-sol", "gpt-6.3-astra") else "none"
            require(set(record["efforts"]) == {lower, "high"}, "effort coverage")
            for evidence in record["efforts"].values():
                checked += check_panels(evidence)
        if provider=="deepseek" and ceiling==60:
            require(stages['capability'] <= ND, 'capability ceiling')
            require(stages['capability'] + stages['pilot'] <= 3*ND, 'preflight ceiling')
            require(sum(stages.values()) <= ceiling*ND, 'provider ceiling')
        else:
            for stage, value in stages.items():
                require(value <= limits[stage] * ND, "stage ceiling")
        liability = sum(stages.values())
        for field, expected in (("charges_usd", estimate_total), ("liability_usd", liability),
                                ("remaining_usd", ceiling * ND - liability)):
            require(money(status[field]) == expected, "provider " + field)
        if "rollout_hold_usd" in status:
            require(money(status["rollout_hold_usd"]) == account["rollout_hold_nd"], "rollout reservation")
        for field, expected in (("attempts", sum(attempts.values())), ("unknown", unknown_total)):
            if field in status:
                require(count(status[field]) == expected, "provider " + field)
        summary[provider] = dict(requests=sum(attempts.values()), unknown=unknown_total,
                                 estimate_nd=estimate_total, liability_nd=liability,
                                 pilot_indicators_checked=checked)
    return dict(accounting_reproduced=True, providers=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("accounting", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(*(json.loads(p.read_bytes(), parse_float=Decimal)
                                 for p in (args.matrix, args.accounting))), sort_keys=True, indent=2))
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError) as error:
        parser.error(str(error))
