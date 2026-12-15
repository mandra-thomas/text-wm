"""Re-evaluate a downloaded round_00 model locally with the frozen code; independent checks."""
import gzip, json, pickle, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
from wf.research.house import world as W
from wf.research.iterated import neural as NN, evaluate as EV, exact as X, house_dynamics as H

data_root = Path(sys.argv[1]); run = sys.argv[2]
fx = pickle.loads((data_root / "fixed_LR1.pkl").read_bytes())
rd = data_root / "runs" / run / "round_00"
man = json.loads((data_root / "runs" / run / "manifest.json").read_text())
cfg = H.Config(**{**man["plan_line"]["cfg"], "learner": "neural"})
eps = pickle.loads(gzip.decompress((rd / "episodes.pkl.gz").read_bytes()))
be = NN.TinyBackend(**man["plan_line"]["backend_args"])
model = be.load(rd / "model.pt", cfg.seed * 1000)
pred = NN.NeuralPredictor(be.scorer(model))
stored = json.loads((rd / "metrics.json").read_text())
out = {"run": run, "n_episodes": len(eps)}

# 1. reproduce the stored gate numbers with the frozen evaluator
pm = EV.probe_metrics(pred.p_success, fx.probes, "probe_")
out["repro"] = {k: pm[k] for k in ("probe_kl_interventional", "probe_kl_history_blind", "probe_auc_unsettled_vs_settled")}
out["stored"] = {k: stored[k] for k in out["repro"]}

# 2. history-blind constant computed independently: exact recomputed from scratch (not the stored field)
ex = np.array([[X.interventional("LR1", t, p["history"], p["query"]) for t in range(3)] for p in fx.probes])
stored_ex = np.array([p["exact"] for p in fx.probes])
def kl(p, q):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    a = np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / q), 0.0)
    b = np.where(p < 1, (1 - p) * np.log(np.where(p < 1, 1 - p, 1) / (1 - q)), 0.0)
    return a + b
c = ex.mean()
out["exact_recomputed_max_abs_diff"] = float(np.abs(ex - stored_ex).max())
out["blind_const"] = float(c)
out["blind_kl_mine"] = float(kl(ex, np.full_like(ex, c)).mean())
# best history-blind constant per task line (a stronger baseline than the gate's single constant)
out["blind_kl_per_task_line_const"] = float(np.mean([kl(ex[:, t], np.full(len(ex), ex[:, t].mean())).mean() for t in range(3)]))
pr = np.array([[pred.p_success(t, p["history"], p["query"]) for t in range(3)] for p in fx.probes])
out["model_kl_mine"] = float(kl(ex, pr).mean())

# 3. breakdown: settled vs unsettled, task line, query names the task object or not
sett = np.array([p["settled"] for p in fx.probes])
klm = kl(ex, pr)
out["kl_by_cell"] = {"settled": float(klm[sett].mean()), "unsettled": float(klm[~sett].mean())}
out["kl_by_task_line"] = {str(t): float(klm[:, t].mean()) for t in range(3)}
out["mean_pred_settled_by_line"] = {str(t): float(pr[sett, t].mean()) for t in range(3)}
out["mean_pred_unsettled_by_line"] = {str(t): float(pr[~sett, t].mean()) for t in range(3)}
out["mean_exact_unsettled_by_line"] = {str(t): float(ex[~sett, t].mean()) for t in range(3)}
by_type = defaultdict(list)
for i, p in enumerate(fx.probes):
    by_type[p["settle_type"] or ("high" if p["exact"][2] >= 0.4 else "low")].append(pr[i, 2])
out["neutral_line_mean_pred_by_probe_type"] = {k: [round(float(np.mean(v)), 3), len(v)] for k, v in by_type.items()}

# 4. coverage of the probes by the training data: (task, history) prefix and (task, history, take) key
pref, keyc = defaultdict(int), defaultdict(lambda: [0, 0])
for ep in eps:
    h = []
    for st in ep.steps:
        hk = (ep.task, tuple(h))
        pref[hk] += 1
        if st.action[0] == "take":
            kk = (ep.task, tuple(h), tuple(st.action))
            keyc[kk][0] += 1; keyc[kk][1] += int(bool(st.obs))
        h.append((tuple(st.action), st.obs))
cov_pref = [[pref.get((t, tuple(p["history"])), 0) for t in range(3)] for p in fx.probes]
cov_key = [[keyc.get((t, tuple(p["history"]), tuple(p["query"])), [0, 0])[0] for t in range(3)] for p in fx.probes]
cp, ck = np.array(cov_pref), np.array(cov_key)
out["probe_lines_with_history_in_training"] = float((cp > 0).mean())
out["probe_lines_with_exact_key_in_training"] = float((ck > 0).mean())
out["probe_lines_with_key_seen_ge10"] = float((ck >= 10).mean())
out["kl_on_lines_key_seen_ge10"] = float(klm[ck >= 10].mean()) if (ck >= 10).any() else None
out["kl_on_lines_key_unseen"] = float(klm[ck == 0].mean())
out["blind_kl_on_lines_key_unseen"] = float(kl(ex[ck == 0], np.full((ck == 0).sum(), c)).mean())
out["blind_kl_on_lines_key_seen_ge10"] = float(kl(ex[ck >= 10], np.full((ck >= 10).sum(), c)).mean()) if (ck >= 10).any() else None
# settled probes: how many settled probe lines (task,history,take) occur at all in training
out["settled_probe_lines_key_seen"] = int((ck[sett] > 0).sum()); out["settled_probe_lines"] = int(sett.sum() * 3)

# 5. does the model learn the data's own conditional where data are plentiful? (label/alignment check)
freq = [(k, n, s) for k, (n, s) in keyc.items() if n >= 30]
emp = np.array([s / n for _, n, s in freq])
mp = np.array([pred.p_success(*k) for k, _, _ in freq])
exk = np.array([X.interventional("LR1", k[0], list(k[1]), k[2]) for k, _, _ in freq])
out["frequent_keys_n"] = len(freq)
out["frequent_keys_mean_abs_model_minus_empirical"] = float(np.abs(mp - emp).mean())
out["frequent_keys_corr_model_empirical"] = float(np.corrcoef(mp, emp)[0, 1])
out["frequent_keys_mean_abs_exact_minus_empirical"] = float(np.abs(exk - emp).mean())
out["frequent_keys_examples"] = [{"task": k[0], "hist_len": len(k[1]), "take": list(k[2]), "n": n,
                                  "empirical": round(s / n, 3), "model": round(float(m), 3), "exact": round(float(e), 3)}
                                 for (k, n, s), m, e in list(zip(freq, mp, exk))[:8]]
# a few probes: predicted vs exact
out["probe_examples"] = [{"settled": p["settled"], "type": p["settle_type"], "len": p["length"], "query": list(p["query"]),
                          "exact": [round(v, 3) for v in ex[i]], "model": [round(float(v), 3) for v in pr[i]],
                          "train_key_count": cov_key[i]} for i, p in enumerate(fx.probes[:10])]
# training-data composition
nt = defaultdict(int); ntake_task = ntake_other = 0
for ep in eps:
    nt[ep.task] += 1
    for st in ep.steps:
        if st.action[0] == "take":
            if st.action[1] == ep.task: ntake_task += 1
            else: ntake_other += 1
out["task_counts"] = dict(nt); out["takes_task_object"] = ntake_task; out["takes_other_object"] = ntake_other
out["final_loss_stored"] = stored["final_loss"]; out["loss_curve_head"] = stored["loss_curve"][:5]
out["held_out_loss_on_own_round_episodes_last1000"] = be.loss(model, eps[-1000:])
print(json.dumps(out, indent=1, default=float))
