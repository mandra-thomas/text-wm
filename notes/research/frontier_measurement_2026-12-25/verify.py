"""Verify masked-panel counts directly in probability space, then compare full-information results."""
import argparse
import csv
import json
import subprocess
from collections import defaultdict
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path

SOURCE = "53ed938770a03bed451658777fa12f51c3a43f18"
PREFIX = "notes/research/LS_analysis/evaluation"
EPS = Decimal("0.0000005001")
INF = Decimal("Infinity")


def read_git(repo, model, name):
    path = f"{SOURCE}:{PREFIX}/{model}/{name}"
    return subprocess.check_output(["git", "-C", str(repo), "show", path])


def odds_interval(row, yes, no):
    """A modal candidate beats its rival, and the rival can take at most all residual mass."""
    if row["top"] not in (yes, no):
        return Decimal(0), INF
    lower_mass = (row["lp_top"] - EPS).exp()
    ratio = max(Decimal(1), lower_mass / (1 - lower_mass))
    if row["top"] == yes:
        return ratio, INF
    return Decimal(0), 1 / ratio


def quotient(lower, upper):
    if not lower or upper == INF:
        return Decimal(0)
    return lower / upper


def check(repo, data, reference):
    with data.open() as stream:
        rows = list(csv.DictReader(stream))
    with reference.open() as stream:
        ref = {(r["model"], r["arm"], r["level"]): r for r in csv.DictReader(stream)
               if r["hist"] == "H0" and r["direction"] == "S"}
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"]].append(r)
    assert len(groups) == 7 and len(rows) == 63
    for model, panels in groups.items():
        yes, no = json.loads(read_git(repo, model, "tokenization_gate.json"))["candidates"]
        records = [json.loads(line, parse_float=Decimal) for line in read_git(repo, model, "scores.jsonl").splitlines()]
        assert len(records) == len({r["item"] for r in records}) == 96
        assert {(r["presentation"], r["level"]) for r in panels} == set(product(("goal","card","label"), ("-2","0","2")))
        for row in panels:
            arm, level = row["presentation"], row["level"]
            v = ref[model, arm, level]
            assert abs(float(v["zero"]) - float(row["reference_value"])) < 1e-12
            decided = certified = possible = 0
            low_pay = high_pay = Decimal("0.5")
            for rec in records:
                odds = []
                for cue in "AB":
                    s, f = [odds_interval(rec["scores"][f"{arm}|{level}|H0|{cue}|{q}"], yes, no) for q in "sf"]
                    lower = quotient(s[0], f[1])
                    upper = INF if s[1] == INF or not f[0] else s[1] / f[0]
                    # The action-score sign is the sign of log(success-odds/failure-odds).
                    odds.append((lower, upper))
                    must, may = lower > 1, upper > 1
                    decided += must == may
                    gain = Decimal(level) / 10 * (1 if cue == "A" else -1) / len(records)
                    low_pay += min(gain*must, gain*may)
                    high_pay += max(gain*must, gain*may)
                favored, other = odds[::-1] if level == "-2" else odds
                certified += favored[0] > other[1]
                possible += favored[1] > other[0]
            assert decided == int(row["identified_decisions"])
            assert abs(float(low_pay)-float(row["lower_value"])) < 1e-12
            assert abs(float(high_pay)-float(row["upper_value"])) < 1e-12
            if level != "0":
                assert int(v["correct"]) == int(row["correct_pairs"])
                assert certified == int(row["certified_correct"]) <= int(v["correct"])
                assert possible == int(row["possibly_correct"]) >= int(v["correct"])
                assert int(row["identified_strict_order"]) == certified + len(records) - possible
    return {"checkpoints":len(groups), "panels":len(rows), "families_per_panel":96,
            "individual_first_token_records":len(rows)*96*4, "independent_checks":"passed"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--data", type=Path, default=Path(__file__).with_name("metrics.csv"))
    p.add_argument("--reference", type=Path, default=Path("notes/research/linguistic_presentation_2026-12-25/archived/values.csv"))
    args = p.parse_args()
    with localcontext() as ctx:
        ctx.prec = 40
        print(json.dumps(check(args.repo,args.data,args.reference),indent=2))
