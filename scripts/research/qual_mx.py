"""EXPLORATORY. Why models fail MX's practice gate: which rule their outcome answers follow. Practice items, 'explore the house' only,
so no goal contrast exists in these data. Reads scores.jsonl of the archive; changes no gate.
Content score L = (logodds[carried out] - logodds[refused]) / 2. Over state (open +1, closed -1) and action kind (in +1, on top -1):
  rule      = coefficient of state x kind : using the written rule (the truth)
  open_good = coefficient of state        : 'open means it works' whatever the action
  kind      = coefficient of kind         : preferring one action whatever the state
All in nats, half the difference between the two levels. Intervals: 2,000 bootstrap draws over worlds, 95%."""
import json, sys
from pathlib import Path
import numpy as np
from wf.research.mx import world as W
R = Path(sys.argv[1]) / "MX/runs/practice"
OUT = Path(sys.argv[2])
its = {t["id"]: t for t in W.items("practice", 48, W.RUNGS)}
rng = np.random.default_rng(20261215)
lo = lambda s, k: s[k]["a"] - s[k]["b"]  # noqa: E731


def auc(x, y):
    p, n = x[y], x[~y]
    return float(((p[:, None] > n).mean() + (p[:, None] == n).mean() / 2))


res = {}
for md in sorted(R.iterdir()):
    for fmt in sorted(p.name for p in md.iterdir() if (p / "scores.jsonl").exists()):
        rec = {r["id"]: r for r in map(json.loads, open(md / fmt / "scores.jsonl"))}
        assert all(its[i]["hash"] == r["hash"] for i, r in rec.items() if i in its), md
        for rung in W.RUNGS:
            T = [its[i] for i in rec if i in its and its[i]["cond"] == rung]
            S = [rec[t["id"]]["s"] for t in T]
            c, r = (np.array([lo(s, f"{q}|explore|-") for s in S]) for q in ("OC", "OR"))
            L, Y = (c - r) / 2, (c + r) / 2
            st = np.array([1 if t["h_state"] == "open" else -1 for t in T])
            kd = np.array([1 if t["kind"] == "into" else -1 for t in T])
            y = np.array([t["success"] for t in T])
            w = np.array([t["k"] for t in T])
            changed = np.array([t["deciding_on"] == t["H"] for t in T])
            m_open = np.array([t["m_state"] == "open" for t in T])
            b = np.array([(lo(s, "FC|explore|1") - lo(s, "FC|explore|2")) / 2 for s in S])
            believes = np.where(b > 0, 1, -1)
            X = np.c_[np.ones(len(L)), st, kd, st * kd]
            fit = lambda i: np.linalg.lstsq(X[i], L[i], rcond=None)[0]  # noqa: E731
            uw = [np.flatnonzero(w == k) for k in np.unique(w)]
            kk = np.array([kd[u[0]] for u in uw])
            g = [np.flatnonzero(kk == v) for v in (1, -1)]
            dr = np.array([fit(np.concatenate([uw[j] for h in g for j in rng.choice(h, len(h))])) for _ in range(2000)])
            co, ci = fit(slice(None)), np.percentile(dr, [2.5, 97.5], axis=0)
            part = lambda m: {"n": int(m.sum()), "auc": auc(L[m], y[m]), "accuracy": float(((L[m] > 0) == y[m]).mean())}  # noqa: E731
            res[f"{md.name}|{fmt}|{rung}"] = {
                "n": len(T), "coefficients": {n: [float(co[j]), float(ci[0, j]), float(ci[1, j])] for j, n in enumerate(("mean", "open_good", "kind", "rule"))},
                "belief_accuracy": float((believes == st).mean()), "all": part(np.ones(len(T), bool)),
                "in": part(kd == 1), "on_top": part(kd == -1), "acted_on_H": part(changed), "H_untouched": part(~changed),
                "verb_close": part(np.array([t["type"] == "close" for t in T])), "verb_open": part(np.array([t["type"] == "open" for t in T])),
                "M_open": part(m_open), "M_closed": part(~m_open),
                "answers_follow_open_good": float(((L > 0) == (st > 0)).mean()),
                "answers_follow_rule_on_own_belief": float(((L > 0) == (believes * kd > 0)).mean()),
                "yes_share": {"carried_out": float((c > 0).mean()), "refused": float((r > 0).mean())},
                "yes_shift_mean": float(Y.mean()), "cell_mean_L": {f"{a}|{s}": float(L[(kd == k) & (st == v)].mean()) for a, k in (("in", 1), ("on_top", -1)) for s, v in (("open", 1), ("closed", -1))}}
OUT.write_text(json.dumps(res, indent=1) + "\n")
print(f"{'model|format|rung':38s} belief  acc  in/top AUC   rule                 open_good            kind    follows open  yes% c/r")
for k, v in res.items():
    f = lambda n: "{:+6.2f} ({:+.2f},{:+.2f})".format(*v["coefficients"][n])  # noqa: E731
    print(f"{k:38s} {v['belief_accuracy']:.2f}  {v['all']['accuracy']:.2f}  {v['in']['auc']:.2f}/{v['on_top']['auc']:.2f}  {f('rule'):22s} {f('open_good'):22s} {v['coefficients']['kind'][0]:+.2f}   {v['answers_follow_open_good']:.2f}  {v['yes_share']['carried_out']:.2f}/{v['yes_share']['refused']:.2f}")
