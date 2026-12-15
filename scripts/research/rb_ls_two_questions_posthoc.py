"""POST HOC: how much of LS's thinking-off task-line contrast is content and how much is answer shift, per model, and whether
the answer shift is the same under the informative and the anti-informative rule. Changes no LS reading; reads LS's committed
scores (notes/research/LS_analysis/evaluation/<model>/scores.jsonl, 96 items per model).

    python scripts/research/rb_ls_two_questions_posthoc.py --out notes/research/RB_ls_two_questions_posthoc.json

With p_s and p_f the probabilities of Yes to "will this action succeed?" and "will this action fail?", and D the value with the
task naming the action's object minus the value with it naming the other object: D_s = content + shift, where content is
(D_s - D_f) / 2 and shift is (D_s + D_f) / 2.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "notes" / "research" / "LS_analysis" / "evaluation"
CELLS = {"announced random, open": ("v", "H0"), "informative rule, open": ("2", "H0"),
         "anti-informative rule, open": ("-2", "H0"), "success settled, informative rule": ("2", "Hs"),
         "failure settled, informative rule": ("2", "Hf")}


def ell(v):
    return v["lp_yes"] - v["lp_no"]


def prob(v):
    return 1 / (1 + math.exp(-max(-700.0, min(700.0, ell(v)))))


def mean_ci(x):
    x = np.asarray(x)
    h = 1.985 * x.std(ddof=1) / math.sqrt(len(x))            # t quantile, 95 degrees of freedom
    return [round(float(x.mean()), 4), round(float(x.mean() - h), 4), round(float(x.mean() + h), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"label": "post hoc; [mean, 95% low, 95% high] over 96 items", "models": {}}
    for d in sorted(ROOT.iterdir()):
        items = [json.loads(x)["scores"] for x in (d / "scores.jsonl").open()]
        m = {}
        for scale, f in (("probability", prob), ("nats", ell)):
            sh = {}
            for name, (lv, h) in CELLS.items():
                ds, df = ([f(s[f"goal|{lv}|{h}|A|{q}"]) - f(s[f"goal|{lv}|{h}|B|{q}"]) for s in items] for q in "sf")
                sh[name] = [(x + y) / 2 for x, y in zip(ds, df)]
                m.setdefault(name, {})[scale] = {"success question": mean_ci(ds), "failure question": mean_ci(df),
                                                 "content": mean_ci([(x - y) / 2 for x, y in zip(ds, df)]),
                                                 "answer shift": mean_ci(sh[name])}
            # what an unequal shift would add to RB's legitimate use, (D_s informative - D_s anti-informative) / 2
            m.setdefault("answer shift, informative minus anti-informative, halved", {})[scale] = mean_ci(
                [(x - y) / 2 for x, y in zip(sh["informative rule, open"], sh["anti-informative rule, open"])])
        out["models"][d.name] = m
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for k, m in out["models"].items():
        print(k)
        for n, x in m.items():
            print("  ", n, {s: ({q: v[0] for q, v in y.items()} if isinstance(y, dict) else y) for s, y in x.items()})


if __name__ == "__main__":
    main()
