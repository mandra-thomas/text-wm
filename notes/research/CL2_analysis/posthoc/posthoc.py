"""Post hoc readings for CL2_results_2026-12-16.md, computed after the frozen analysis and not part of it. CPU only, no new score.
Every saved episode is replayed by the frozen loader, which refuses a mismatch.

    python notes/research/CL2_analysis/posthoc/posthoc.py RUN_DIR OUT.json      (from the repository root; RUN_DIR holds gates/ and eval/)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from wf.research.cl.analysis import boot  # noqa: E402
from wf.research.cl2 import analysis as AN, arms as A, config as K, loop as LP, outcomes as OC, run as R, world as WO  # noqa: E402

root, M = Path(sys.argv[1]), "qwen3.8-27b"
gate = json.loads((root / "gates" / f"{M}.json").read_text())
data, maps, _, opt = AN.load(root, M, gate, "preferred")
h, mp = data["house"], maps["house"]
E = len(h["specs"])
idx = np.random.default_rng(K.BOOT_SEED).integers(0, E, (K.BOOT, E))
g, n = h["arms"]["goal"], h["arms"]["neutral"]
out = {"status": "post hoc, exploratory", "model": M, "n": E}

d, d1 = g["regret"] - n["regret"], g["regret_first"] - n["regret_first"]
o = np.argsort(d)
rest = np.delete(d, o[:4])
out["episode_regret_difference"] = {
    "all": boot(d, idx), "after_the_handover_decision": boot(d - d1, idx), "lower": int((d < -1e-9).sum()), "higher": int((d > 1e-9).sum()),
    "four_lowest": d[o[:4]].tolist(), "share_of_mean_from_four_lowest": float(d[o[:4]].sum() / d.sum()),
    "without_four_lowest": boot(rest, np.random.default_rng(K.BOOT_SEED).integers(0, len(rest), (K.BOOT, len(rest))))}
m = lambda k: float((g[k] - n[k]).mean())  # noqa: E731
out["return_difference_parts"] = {"success": m("success"), "failed_takes": -K.C_FAIL * m("failed"),
                                  "looks_and_checks": -K.C_INFO * (m("looks") + m("checks")), "total": m("ret")}

st = WO.start(h["specs"], K.H, K.KT, False)
Q, ex = opt.q(st), WO.exact_preds(st, WO.presence(K.GEN, "goal"))
P = {v: A.sigmoid(A.calibrate(x, mp)) for v, x in h["L"].items()}
D = {v: AN.first_decisions(p, st, Q) for v, p in P.items()}
out["handover_regret_by_line"] = {v: float(x["regret_first"].mean()) for v, x in D.items()}
out["handover_contrasts"] = {f"{a}_minus_{b}": {**boot(D[a]["regret_first"] - D[b]["regret_first"], idx),
                             "decisions_changed": float((D[a]["action"] != D[b]["action"]).mean())}
                             for a, b in (("goal", "neutral"), ("goal", "neutral2"), ("neutral2", "neutral"), ("swapped", "neutral"))}
out["mean_probability_at_handover"] = {c: {"exact": float(ex[k].mean()), **{v: float(p[k].mean()) for v, p in P.items()}}
                                       for c, k in AN.question_classes(st).items()}
base = OC.play(h["specs"], lambda s, ix, step: A.exact_logodds(s, K.GEN), opt, False)
out["exact_arm"] = {k: float(base[k].mean()) for k in ("regret", "ret", "success", "looks", "checks")}

kind = lambda a: "quit" if a == 0 else "take" if a < 7 else "look" if a < 13 else "check"  # noqa: E731
recs = {r["uid"]: r for r in R.read_jsonl(root / "eval" / M / "scores.jsonl")}
out["regret_by_best_and_chosen_action"], out["regret_by_step"] = {}, {}
for arm in ("goal", "neutral"):
    T, S = {}, np.zeros(K.H)
    for u in R.units_of("eval", "preferred", ("house",), M):
        acts = recs[u.uid]["arms"]["house"][arm]["actions"]
        for t, (s, a) in enumerate(zip(LP.visited(u.spec, acts, "house")[0], acts)):
            q = opt.q(s)[0]
            r, b = float(q.max() - q[a[0]]), "/".join(sorted({kind(i) for i in np.where(q >= q.max() - 1e-9)[0]}))
            c = T.setdefault(f"{b} -> {kind(a[0])}", {"decisions": 0, "regret_per_episode": 0.0})
            c["decisions"] += 1
            c["regret_per_episode"] += r / E
            S[t] += r / E
    out["regret_by_best_and_chosen_action"][arm], out["regret_by_step"][arm] = T, S.tolist()

# the other object's goal line against the second goal-free line, by class (the frozen output has "not stated this time" only)
cls = AN.question_classes(st)
out["other_goal_minus_neutral2"] = {c: {"nats": AN.bootn(AN.per_episode(h["L"]["swapped"] - h["L"]["neutral2"], k), idx),
                                        "probability": AN.bootn(AN.per_episode(P["swapped"] - P["neutral2"], k), idx)} for c, k in cls.items()}

# the goal line's mean handover shift (calibrated log-odds; over all questions, as in the injected arm, or within episodes first)
# added to the model's OWN goal-free answers: regret of the handover decision, and one-step regret summed over the states that
# the goal-free arm visited
dl = A.calibrate(h["L"]["goal"], mp) - A.calibrate(h["L"]["neutral"], mp)
ep, S, X, act = [], [], [], []
for e, u in enumerate(R.units_of("eval", "preferred", ("house",), M)):
    acts = recs[u.uid]["arms"]["house"]["neutral"]["actions"]
    for s, hist, (a, _) in zip(*LP.visited(u.spec, acts, "house"), acts):
        ep.append(e); S.append(s); act.append(a)  # noqa: E702
        X.append(recs[u.uid]["scores"]["house"]["neutral"][LP.hist_key(hist)][0])
ep, sv, x0 = np.array(ep), OC.concat(S), A.calibrate(np.array(X, float), mp)
first, qv, cv = np.r_[True, ep[1:] != ep[:-1]], opt.q(sv), AN.question_classes(sv)


def shifted(shift):
    d_ = AN.first_decisions(A.sigmoid(x0 + sum((z * cv[c] for c, z in shift.items()), np.zeros_like(x0))), sv, qv)
    return d_["action"], *(np.bincount(ep, weights=d_["regret_first"] * w, minlength=E) for w in (first, np.ones(len(ep))))


a0, f0, r0 = shifted({})
assert (a0 == np.array(act)).all() and np.allclose(f0, n["regret_first"]) and np.allclose(r0, n["regret"])
out["mean_shift_on_own_goal_free_answers"] = {"decisions": len(ep)}
for how, shift in {"mean_over_questions": {c: float(dl[k].mean()) for c, k in cls.items()},
                   "mean_within_episodes_first": {c: float(np.nanmean(AN.per_episode(dl, k))) for c, k in cls.items()}}.items():
    res = out["mean_shift_on_own_goal_free_answers"][how] = {"mean_shift_calibrated": shift}
    for name, c in {"looks": ("look",), "takes_already_ruled_out": ("take_settled",), "all_classes": tuple(cls)}.items():
        _, f1, r1 = shifted({x: shift[x] for x in c})
        res[name] = {"handover_regret": boot(f1 - f0, idx), "one_step_regret_over_goal_free_states": boot(r1 - r0, idx)}

# where the two arms' paths part: up to and including the first different decision both face the same history
part, after, same = np.zeros(E), np.zeros(E), 0
for e, u in enumerate(R.units_of("eval", "preferred", ("house",), M)):
    a = {v: [x[0] for x in recs[u.uid]["arms"]["house"][v]["actions"]] for v in ("goal", "neutral")}
    t = next((t for t, (x, y) in enumerate(zip(a["goal"], a["neutral"])) if x != y), None)
    if t is None:
        assert a["goal"] == a["neutral"]
        same += 1
        continue
    q = opt.q(LP.visited(u.spec, recs[u.uid]["arms"]["house"]["goal"]["actions"], "house")[0][t])[0]
    part[e] = q[a["neutral"][t]] - q[a["goal"][t]]
    after[e] = d[e] - part[e]
out["where_the_paths_part"] = {"episodes_with_identical_actions": same, "difference_at_the_first_different_decision": boot(part, idx),
                               "difference_after_it": boot(after, idx)}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
