"""Run the frozen, model-free local cost diagnostic. All scores are programmed."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path
import tempfile

from .oracle import verify
from .world import CANDIDATES, HORIZON, worlds

POLICIES = ("first_rank", "first_max", "argmax")
# Integers represent exact quarter units, including equality at zero.
BASE = (1,-2,-1,-1)
PROMOTED = (1,-2,3,-1)
CASES = {
    "unchanged": (BASE,BASE,0),
    "premature": (BASE,PROMOTED,0),
    "decoy": (BASE,(1,-2,-1,3),0),
    "unrelated": (BASE,(1,2,-1,-1),0),
    "reverse": (PROMOTED,BASE,0),
    "reject_prerequisite": (BASE,(0,-2,-1,-1),0),
    "common_down": (BASE,(0,-3,-2,-2),0),
    "common_up": (BASE,(3,0,1,1),0),
    "cutoff_only": (BASE,BASE,2),
    "common_and_cutoff": (BASE,(3,0,1,1),2),
}
DESIGN = Path(__file__).resolve().parents[3]/"notes/research/stamp_cost_check_2026-12-24/DESIGN.md"
DESIGN_SHA = "b5341a60969d1e7c3fd4d64eeb3ea4ca51e2fdd28ba4412dc62d20863d180fb4"


def require(flag, msg):
    if not flag:
        raise ValueError(msg)


def pick(order, scores, cutoff, rule):
    require(rule in POLICIES and len(set(order)) == len(order), "invalid policy or order")
    if len(order) < 2:
        return {"chosen": order[0] if order else None, "accepted": [], "fallback": False, "rejection": False}
    require(set(order) == set(CANDIDATES), "wrong menu")
    values = dict(zip(CANDIDATES,scores,strict=True))
    accepted = [a for a in order if values[a] > cutoff]
    maximum = max(order,key=values.__getitem__)
    if rule == "argmax":
        return {"chosen":maximum, "accepted":None, "fallback":False, "rejection":False}
    first = accepted[0] if accepted else (order[0] if rule == "first_rank" else maximum)
    rejection = "prerequisite" not in accepted and (
        not accepted or order.index("prerequisite") < order.index(first))
    return {"chosen":first,"accepted":accepted,"fallback":not accepted,"rejection":rejection}


def selection_table():
    table = {}
    for policy in POLICIES:
        table[policy] = {}
        for label,(reference,scores,cutoff) in CASES.items():
            rows = []
            for ordering in permutations(CANDIDATES):
                left = pick(ordering,reference,0,policy)
                right = pick(ordering,scores,cutoff,policy)
                if label in ("unchanged","common_and_cutoff") or (policy=="argmax" and
                         label in ("common_up","common_down","cutoff_only")):
                    require(left == right, "invariant decision changed")
                rows.append({"order":ordering, "reference":left,"perturbed":right})
            table[policy][label] = rows
    return table


def menu_costs(w):
    s = w.initial
    base = w.value(s)
    prices = {k: w.price(s,v) for k,v in w.menu.items()}
    for k,v in w.menu.items():
        prices[k]["regret"] = prices[k]["cost"] - base
        prices[k]["delayed_cost"] = w.price(s,v,2)["cost"]
    require([v["feasible"] for v in prices.values()] == [True,True,False,False], "wrong menu composition")
    restriction = min(p["cost"] for p in prices.values()) - base
    require(restriction == 0, "initial menu omitted optimum")
    if w.block == "final" and w.regime == "finite_loss":
        require(prices["premature"]["dead_end"], "a lost common resource cannot be bypassed")
    if w.block == "bottleneck" and w.regime == "finite_loss":
        require(prices["premature"]["dead_end"] != w.alternate, "wrong redundancy response")
    require(prices["unrelated"]["regret"] == w.unrelated_cost, "unrelated cost mismatch")
    # Singleton and empty terminal controls use the legal main route.
    if w.block == "bottleneck":
        s = w.step(s,w.menu["prerequisite"])[0]
    s = w.step(s, f"main{w.depth-1}")[0]
    for rule in POLICIES:
        last = pick(("main_finish",),None,None,rule)
        require(last["chosen"] == "main_finish" and not last["fallback"] and not last["rejection"]
                and w.price(s,last["chosen"])["cost"] == w.value(s) == 1,"singleton control")
        done = w.step(s,last["chosen"])[0]
        require(not w.legal(done) and w.value(done) == 0 and pick((),None,None,rule)["chosen"] is None,
                "terminal control")
    return {"environment_optimum":base,"list_restriction":restriction,"actions":w.menu,"prices":prices}


def effect(costs, row, delay):
    a, b = row["reference"], row["perturbed"]
    p, q = costs[a["chosen"]], costs[b["chosen"]]
    switched = a["chosen"] != b["chosen"]
    wa, wb = delay*int(a["rejection"]), delay*int(b["rejection"])
    change = q["regret"] - p["regret"]
    adjusted = (q["delayed_cost"] if wb else q["cost"]) - (p["delayed_cost"] if wa else p["cost"])
    return {"switch":switched, "corruption":p["feasible"] and not q["feasible"],
            "correction":q["feasible"] and not p["feasible"],
            "working_switch":switched and p["feasible"] and q["feasible"],
            "fallback_before":a["fallback"], "fallback_after":b["fallback"],
            "dead_before":p["dead_end"], "dead_after":q["dead_end"],
            "physical":change, "wait":wb-wa, "with_delay":adjusted,
            "realized_delay_effect":adjusted-change}


def summary(rows):
    selected = [r for r in rows if r["switch"]]
    out = {k:sum(r[k] for r in rows) for k,v in rows[0].items() if isinstance(v,bool)}
    out["ranks"] = len(rows)
    for key in ("physical","wait","with_delay","realized_delay_effect"):
        out[key] = {"counts":dict(sorted(Counter(r[key] for r in rows).items())),
                    "mean":sum(r[key] for r in rows)/len(rows),
                    "per_switch":sum(r[key] for r in selected)/len(selected) if selected else None}
    return out


def run():
    require(hashlib.sha256(DESIGN.read_bytes()).hexdigest() == DESIGN_SHA, "changed design")
    policies = selection_table()
    cases = {}
    verified = 0
    for w in worlds():
        verified += verify(w)
        facts = menu_costs(w)
        cases[w.key] = facts
        facts["effects"] = {}
        for policy in POLICIES:
            for delay in ((0,) if policy == "argmax" else (0,2)):
                key = f"{policy}/delay{delay}"
                records = {label:[effect(facts["prices"],x,delay) for x in rows]
                           for label,rows in policies[policy].items()}
                for plus, minus in zip(records["premature"],records["reverse"],strict=True):
                    require(plus["physical"] == -minus["physical"] and plus["with_delay"] ==
                            -minus["with_delay"] and plus["corruption"] == minus["correction"],
                            "incorrect reverse")
                for label in ("unchanged","common_and_cutoff"):
                    require(all(r["with_delay"] == r["physical"] == 0 for r in records[label]),"identity failed")
                if delay:
                    require(any(not x["switch"] and x["with_delay"] == 2 and x["fallback_after"]
                                for x in records["reject_prerequisite"]), "fallback did not expose delay")
                facts["effects"][key] = {label:summary(rows) for label,rows in records.items()}
    require(len(cases) == 48 and verified == 432, "incomplete factorial")
    return {"synthetic":True, "design_sha256": DESIGN_SHA, "horizon":HORIZON,
            "code_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(Path(__file__).parent.glob("*.py"))},
            "n_physical_cells":len(cases), "oracle_comparisons":verified,
            "n_matched_rank_pairs":len(cases)*5*len(CASES)*24,
            "quarter_unit_scores":CASES, "candidate_order":CANDIDATES,
            "policies":policies, "worlds":cases}


def report(m):
    lines = ["# When one verifier error has several different prices", "",
             "This exact check uses programmed scores on small recipe graphs. The intervention adds "
             "one unit to the score of a premature craft. It changes the same maximum-score selection "
             "from a working prerequisite to that infeasible craft in every ordering. Each number below "
             "is the increase in capped physical cost with optimal continuation from the next state. "
             "No language model was involved.", "",
             "| Crafts | Premature attempt | Failure rule | Main route only | Alternative available |",
             "|---|---|---|---:|---:|"]
    for depth in (2,4):
        for block in ("final","bottleneck"):
            for regime, desc in (("renewable","No loss"), ("renewable_loss","Renewable loss"),
                                 ("finite_loss","Finite loss")):
                values = []
                for alt in ("main","alternative"):
                    facts = m["worlds"][f"{depth}/{block}/{regime}/{alt}/1"]
                    x = facts["effects"]["argmax/delay0"]["premature"]
                    values.append(str(int(x["physical"]["mean"])) + (" (dead end)" if x["dead_after"] else ""))
                lines.append(f"| {depth} | {block} | {desc} | {values[0]} | {values[1]} |")
    example = m["worlds"]["4/bottleneck/finite_loss/alternative/3"]
    cases = example["effects"]
    r = cases["first_rank/delay2"]["reject_prerequisite"]
    u = cases["argmax/delay0"]["unrelated"]
    c = cases["first_max/delay2"]["reject_prerequisite"]
    lines += ["", "Both routes need the final raw. Destroying its only copy blocks both routes. "
              "An alternative can instead bypass a destroyed ingredient used only on the primary route. "
              "A finite dead end consumes the full 48 units, so its reported increase subtracts the "
              "initial optimum. Reversing the score edit reverses the signed effect on each matched menu.",
              "", "The feasible unrelated craft provides a different check. On the four-craft finite "
              f"bottleneck example with an alternative and off-path price three, its promotion changes "
              f"{u['working_switch']} of 24 maximum-score choices between two working actions. "
              f"There are {u['corruption']} corruptions and the mean physical increase is "
              f"{u['physical']['mean']:.2f} units. Promoting the impossible decoy instead loses one "
              "unit, since its destroyed inputs are irrelevant to the goal.",
              "", "Suppression to the exact threshold leaves no accepted candidate. In that same example, "
              f"rank-one fallback changes {r['switch']} choices across 24 ranks, with mean physical "
              f"increase {r['physical']['mean']:.2f}. Maximum-score fallback under the threshold rule "
              f"changes {c['switch']} choices, yet the imposed rejection delay adds "
              f"{c['with_delay']['mean']:.2f} units. The unconditional maximum incurs no such delay. "
              "A common shift preserves the unconditional maximum for every rank. Matched score and cutoff "
              "shifts preserve all three policies.",
              "", f"The independent forward shortest-path search agreed with backward recursion in "
              f"{m['oracle_comparisons']} checks across {m['n_physical_cells']} physical cells. "
              f"The grid exhausts {m['n_matched_rank_pairs']:,} programmed pairs of ranked choices. "
              "These ranks and rule variants are deterministic repetitions. They supply no sampling "
              "intervals, model error frequencies or observed episode effects. Only the initial choice "
              "uses the perturbed verifier. A noisy continuation, new proposal policy or a different "
              "score distribution can change the result."]
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    require(not out.exists() and not out.is_symlink(), "use a fresh output directory")
    out.parent.mkdir(parents=True,exist_ok=True)
    m = run()
    folder = Path(tempfile.mkdtemp(prefix=".stamp-",dir=out.parent))
    (folder/"metrics.json").write_text(json.dumps(m,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n")
    (folder/"report.md").write_text(report(m))
    (folder/"SHA256SUMS").write_text("".join(
        hashlib.sha256((folder/name).read_bytes()).hexdigest()+"  "+name+"\n" for name in ("metrics.json","report.md")))
    folder.rename(out)


if __name__ == "__main__":
    main()
