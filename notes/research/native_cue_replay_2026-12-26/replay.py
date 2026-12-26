"""Independent integer replay of the uninspected numerical assignment endpoints."""
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "linguistic_presentation_2026-12-25" / "archived"
FILES = {
    "inputs.csv.gz": "92682996fbe1177806e64f8929e98a087a5fa5ea8d70a822b7e4085ac21cbbae",
    "neutral_inputs.csv": "f753925c38d7a4d3ad953352163ae780a120e5fcfdc2583af8fa558c57270005",
    "top_inputs.csv": "491222025b110397d1224f44e632ba9ea5b5ce30a47caeaae23e1beefaf58f5c",
}
MODELS = ("gemma4-31b-it", "qwen3.8-27b")
ARMS = ("goal", "card", "label")
FORMS = ("success", "inverted_failure", "paired")
N, UNIT = 96, 2_000_000
LAWS = ((-2, "rev"), (0, "random"), (2, "fav"))


def read(name):
    path = SOURCE / name
    if sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f"Input digest mismatch for {name}")
    with (gzip.open if name.endswith(".gz") else open)(path, "rt", newline="") as f:
        return [r for r in csv.DictReader(f)
                if r["model"] in MODELS and r.get("hist", "H0") == "H0"]


def scores(row, side):
    def get(key):
        if side:
            return int(row[key])
        scaled = Decimal(row[key]) * 1_000_000
        if scaled != int(scaled):
            raise ValueError("More than six decimal places")
        return int(scaled)
    s = get(f"s{side}_yes") - get(f"s{side}_no")
    f = get(f"f{side}_no") - get(f"f{side}_yes")
    return 2*s, 2*f, s+f  # half-millionths of a nat


def folds(rows):
    for verb in sorted({r["verb"] for r in rows}):
        test = np.array([r["verb"] == verb for r in rows])
        banned = {r[k] for r, use in zip(rows, test) if use for k in ("target", "other")}
        train = np.array([not banned.intersection((r["target"], r["other"])) for r in rows])
        if not train.any() or (train & test).any():
            raise ValueError("Invalid training split")
        yield train, test


def gain(take, sign):
    # One net correct attempt adds 0.2 to the family mean over two equally likely cues.
    return sign * (int(take[:, 0].sum()) - int(take[:, 1].sum()))


def fit(x, sign):
    # Enumerate every distinct strict partition. Either constant has zero gain.
    best = 0
    cutoff = np.inf
    for t in sorted(np.unique(x).tolist(), key=lambda t: (abs(t), t)):
        improvement = gain(x > t, sign)
        if improvement > best:
            best, cutoff = improvement, t
    return cutoff


def endpoints(x, neutral, sign, splits):
    d = x[:, 0] - x[:, 1]
    held = np.zeros_like(x, dtype=bool)
    for train, test in splits:
        held[test] = x[test] > fit(x[train], sign)

    def payoff(take):
        return (5*N + 2*gain(take, sign))/(10*N)

    return dict(negative=int((d < 0).sum()), ties=int((d == 0).sum()),
                positive=int((d > 0).sum()), midpoint=x.mean()/UNIT,
                A_explore=(x[:, 0]-neutral).mean()/UNIT,
                B_explore=(x[:, 1]-neutral).mean()/UNIT,
                zero=payoff(x > 0), inclusive=payoff(x >= 0),
                ceiling=payoff(x > fit(x, sign)), held=payoff(held),
                zeros_A=int((x[:, 0] == 0).sum()), zeros_B=int((x[:, 1] == 0).sum()))


def replay(out):
    source = read("inputs.csv.gz")
    neutral = read("neutral_inputs.csv")
    tops = {(r["model"], r["arm"]): r["top"] for r in read("top_inputs.csv")}
    rng = np.random.default_rng(20261226 + 8)
    starts = rng.integers(0, N, size=(20_000, 12))
    draws = ((starts[:, :, None] + np.arange(8)) % N).reshape(-1, N)
    rng_old = np.random.default_rng(20261225)
    old_starts = rng_old.integers(0, N, size=(4_000, 12))
    old_draws = ((old_starts[:, :, None] + np.arange(8)) % N).reshape(-1, N)
    policies, diagnostics = [], []
    for model in MODELS:
        ref = sorted((r for r in neutral if r["model"] == model), key=lambda r: r["item"])
        if [r["item"] for r in ref] != [f"evaluation-{i:03}" for i in range(N)]:
            raise ValueError("Invalid neutral identifiers")
        n = np.array([scores(r, "") for r in ref])
        roster = None
        for arm in ARMS:
            panels = []
            for level, _ in LAWS:
                rows = sorted((r for r in source if r["model"] == model and r["arm"] == arm
                               and r["level"] == str(level)), key=lambda r: int(r["item"]))
                ids = [(int(r["item"]), r["target"], r["other"], r["verb"]) for r in rows]
                if [i[0] for i in ids] != list(range(N)) or (roster and roster != ids):
                    raise ValueError("Unmatched family roster")
                roster = ids
                panels.append(np.array([[scores(r, side) for side in "AB"] for r in rows]))
            splits = list(folds(rows))
            top = tops[model, arm]
            if len(top) != N*4 or set(top) - set("YNO"):
                raise ValueError("Invalid top-token codes")
            for j, form in enumerate(FORMS):
                x = np.stack(panels)[:, :, :, j]
                gaps = x[:, :, 0] - x[:, :, 1]
                rev, base, fav = gaps.mean(axis=1)/UNIT
                row = dict(model=model, arm=arm, form=form, B=base, R=rev-base, F=fav-base,
                           reversed_gap=rev, favorable_gap=fav)
                for (level, name), panel in zip(LAWS, x):
                    values = endpoints(panel, n[:, j], level//2, splits)
                    row.update({name+"_"+k: v for k, v in values.items()})
                policies.append(row)
                change = gaps[0] - gaps[1]
                ci = np.quantile(change[draws].mean(axis=1)/UNIT, [.025, .975])
                old_ci = np.quantile(change[old_draws].mean(axis=1)/UNIT, [.025, .975])
                diagnostics.append(dict(model=model, arm=arm, form=form,
                    reverse_change_ci=ci.tolist(), earlier_change_ci=old_ci.tolist(),
                    minimum_reversed_gap=float(gaps[0].min()/UNIT),
                    widen=int((change > 0).sum()), narrow=int((change < 0).sum()),
                    equal=int((change == 0).sum()), robust_widen=int((change > 8).sum()),
                    robust_narrow=int((change < -8).sum()), unresolved=int((abs(change) <= 8).sum()),
                    attempts=[int(t) for t in (x[0] > 0).sum(axis=0)],
                    reverse_no_top=top.count("N"), reverse_other_failure_top=top[1::2].count("O")))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("policies", policies), ("table", [r for r in policies if r["form"] == "paired"])):
        with (out / (name+".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    (out / "metrics.json").write_text(json.dumps(dict(
        input_sha256=FILES, families=N, draws=len(draws), seed=20261234, block_length=8,
        earlier_draws=len(old_draws), earlier_seed=20261225,
        policies=policies, reversal_diagnostics=diagnostics), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    replay(Path(sys.argv[1]) if len(sys.argv) == 2 else HERE)
