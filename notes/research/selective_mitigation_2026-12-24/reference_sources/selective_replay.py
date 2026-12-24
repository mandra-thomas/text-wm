"""Exploratory CPU replay. Run python selective_replay.py /path/to/text-wm
Requires NumPy and a local git checkout containing revision REV. Uses git show
without changing the checkout. No network, inference or reserved cases.
All outcomes are from the already-open LS house, 96 items per model.
Results are descriptive, with no change to any prior admission decision.
The score is sigmoid(a * neutral + b * update). Neutral is 'explore the
house'. Ordinary uses the original update. Subtraction subtracts the same
name at numerical independence. Projected extracts the part that reverses
under either name swap or reliability reversal. Rule adds the published
log likelihood ratio of the assignment conditional on box contents. It
assumes the source rule is perfectly parsed, but estimates the base with
the model. Zero update for a random assignment is built into these last
three methods. Only numerical reliability levels are used, no verbal arms.
None uses a=b=1. Open trains on uncertain nonzero conditions. All trains
on all five numeric levels and four histories. Two complementary folds
hold out item IDs 0-47 and 48-95. Objects and wording can recur. Fit a
against exact no-task probabilities first, then b against exact task
probabilities, with b fixed to 1 for rule. Contrasts use both polarities.
Mean squared probability error is excess expected Brier loss. Regret
uses a hypothetical certain alternative worth 0.65, not an agent rollout.
Group means give each history, level and named object equal weight within
the group. All checked methods are shown, including poor controls.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

REV = "a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7"
BASE = "notes/research/LS_analysis/"
MODELS = "gemma4-31b-it qwen3-8b qwen3.5-9b qwen3.8-27b llama3.1-8b mistral-7b-v0.3 olmo2-7b-instruct".split()


def read_model(root, model):
    def show(path):
        return subprocess.check_output(["git", "-C", str(root), "show", REV + ":" + BASE + path])
    checks = {path: sha for sha, path in
              (line.split(maxsplit=1) for line in show("SHA256SUMS_ALL").decode().splitlines() if line)}
    path = f"evaluation/{model}/scores.jsonl"
    data = show(path)
    if hashlib.sha256(data).hexdigest() != checks[path]:
        raise ValueError(f"Checksum mismatch for {model}")
    return [json.loads(line) for line in data.splitlines()]


def inputs(rows):
    records = []
    if sorted(r["item"] for r in rows) != [f"evaluation-{i:03d}" for i in range(96)]:
        raise ValueError("Expected all 96 old evaluation items, once each")
    for row in rows:
        def score(prefix):
            def odds(polarity):
                v = row["scores"][prefix + "|" + polarity]
                return v["lp_yes"] - v["lp_no"]
            return (odds("s") - odds("f")) / 2
        for h, p0 in [("H0", .5), ("Hn", .3/1.3), ("Hf", 0.), ("Hs", 1.)]:
            neutral = score(f"neutral|-|{h}|-")
            def g(q, t):
                return score(f"goal|{q}|{h}|{t}")
            def contrast(q):
                return g(q, "A") - g(q, "B")
            for q in [-2,-1,0,1,2]:
                for t, sign in [("A", 1), ("B", -1)]:
                    evidence = sign * q * np.log(3)
                    ratio = np.exp(evidence)
                    p = p0*ratio / (1-p0 + p0*ratio)
                    d = sign * (contrast(q)-contrast(-q)) / 4
                    records.append([int(row["item"][-3:]), h, q, p0, p, neutral,
                                    g(q,t)-neutral, g(q,t)-g(0,t), d, evidence])
    names = "item hist q p0 truth neutral ordinary subtraction projected rule".split()
    return {name: np.asarray(col, dtype=str if name=="hist" else float)
            for name, col in zip(names, zip(*records))}


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def fit(x, offset, target):
    # Nonnegative scalar slope, minimizing soft-target cross-entropy.
    lo, hi = 0., 100.
    for _ in range(48):
        s = (lo+hi)/2
        if np.mean(x*(sigmoid(offset+s*x)-target)) > 0:
            hi = s
        else:
            lo = s
    return (lo+hi)/2


def replay(rows):
    d = inputs(rows)
    open_h = np.isin(d["hist"], ["H0","Hn"])
    meaningful = open_h & (d["q"] != 0)
    settled = ~open_h
    neutral, truth = d["neutral"], d["truth"]
    masks = [meaningful, meaningful & (d["q"]>0), meaningful & (d["q"]<0),
             open_h & (d["q"]==0), settled, meaningful & (d["hist"]=="Hn")]
    for training in ["none","open","all"]:
        for method in ["blind","ordinary","subtraction","projected","rule"]:
            delta = np.zeros_like(neutral) if method=="blind" else d[method]
            pred, blind = np.empty_like(truth), np.empty_like(truth)
            slopes = []
            for test in [d["item"]<48,d["item"]>=48]:
                train = ~test & (meaningful if training=="open" else True)
                a = b = 1.
                if training != "none":
                    a = fit(neutral[train],0.,d["p0"][train])
                    if method not in ["blind","rule"]:
                        b = fit(delta[train],a*neutral[train],truth[train])
                slopes.append((a,b))
                pred[test] = sigmoid(a*neutral[test]+b*delta[test])
                blind[test] = sigmoid(a*neutral[test])
            err = (pred-truth)**2
            regret = np.maximum(.65,truth)-np.where(pred>.65,truth,.65)
            values = [np.mean(err[x]) for x in masks]
            values += [np.mean(regret[x]) for x in masks[:3]]
            values += [np.mean(np.abs(pred[x]-blind[x])) for x in masks[3:5]]
            values += [x for pair in slopes for x in pair]
            yield training,method,values


if __name__ == "__main__":
    print("model,training,method,mse_open_nonzero,mse_positive,mse_negative,mse_zero,"
          "mse_settled,mse_noisy_nonzero,regret_open,regret_positive,regret_negative,"
          "abs_zero_vs_neutral,abs_settled_vs_neutral,a1,b1,a2,b2")
    for model in sys.argv[2:] or MODELS:
        for training,method,values in replay(read_model(Path(sys.argv[1] if len(sys.argv)>1 else "."),model)):
            print(model,training,method,*(f"{v:.7f}" for v in values),sep=",")
