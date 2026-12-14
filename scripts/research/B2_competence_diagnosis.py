"""Why were 53 of 102 B runs flagged by the own-reference rule? CPU diagnosis on B's archived outputs (B2 design,
section 4). Reads only B's existing run outputs and probe file; trains and scores nothing.

    python scripts/research/B2_competence_diagnosis.py B_ROOT OUT.json

B_ROOT is the archived B folder (runs/, probes/probes.jsonl, hp/). Writes, per base-model run:

  kl_own decomposition on the `int` set (the set the flag reads): by task line, by history-length band, settled vs
      unsettled, and by the expected number of training trajectories that share the probe's exact task line and history
      under the arm's own behaviour policy ("support"); the share of the run's total own-reference KL that sits on
      probes with support below 1 trajectory.
  neutral-line check: under the neutral task line every policy's informed component ignores the layout, so the
      privileged and same-information observational references equal the interventional one there; KL to the exact
      interventional probability on the neutral line is then a test of the dynamics that every arm shares.
  in-support fidelity: own-reference KL on held-out episodes of the policy (onpol_P, onpol_S).
  shrinkage: on unsettled `int` probes, the least-squares slope of the model's log-odds goal effect on the arm's own
      reference goal effect (1 = reproduces its data's conditional, 0 = ignores the goal).
  val loss against the exact Bayes floor: the mean negative log-likelihood per observation that a perfect learner of
      the arm's own data conditional would get on the arm's validation episodes (regenerated exactly with B's code),
      against the model's validation loss converted to per observation with the run's own supervised-token count.
  learning rate (HP runs, S arm only): the same quantities at 1e-4, 3e-4 and 1e-3.
  training curve: mean training loss over steps 260-313 (end of epoch 1) and 573-626 (end of epoch 2).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.house import data as D  # noqa: E402
from wf.research.house import world as W  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("B_analysis")
BASE = "OLMo-2-0425-1B"
ARM_POLICY = {"P": ("priv", 0.2), "S": ("same", 0.2), "rand": ("tester", 1.0), "P5": ("priv", 0.5),
              "PR": None, "Q": None, "R": None, "T": None, "C": ("priv", 0.2)}
N_TRAIN = 20000


def hist_of(rec):
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]


def support(gen, task, hist, policy, eps):
    """Expected number of the arm's 20,000 training trajectories whose task line and first len(hist) steps equal the
    probe's (task drawn uniformly from three)."""
    w = W.posterior_weights(gen, task, hist, None, policy, eps)
    return N_TRAIN / 3.0 * float(w.sum())


def band(L):
    return "len0" if L == 0 else ("len1-2" if L <= 2 else "len3+")


def run_diag(run_dir: Path, arm: str, gen: str, probes: dict, sup_cache: dict) -> dict:
    sc = A.read_scores(run_dir / "scores_final.jsonl")
    tm, qt = ("tag", "explore") if arm == "T" else ("none", "explore")
    by = defaultdict(dict)
    for s in sc:
        if s["tag_mode"] == tm and s["query_tag"] == qt:
            by[s["probe_id"]][s["role"]] = s
    own = A.OWN_REF[arm]
    acc = defaultdict(list)
    sup_rows = []
    shrink_x, shrink_y = [], []
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or len(roles) < 3:
            continue
        if r["set"] in ("onpol_P", "onpol_S"):
            tt = r["true_task"]
            role = next(c for c in ("aligned", "other", "neutral") if r["cues"][c]["task"] == tt)
            ref = r["cues"][role]["ref"].get(own)
            if ref is not None:
                acc[f"{r['set']}_kl_own"].append(A.kl_bern(ref, A.sig(roles[role]["L_full"])))
            continue
        if r["set"] != "int":
            continue
        hist = hist_of(r)
        lo = {}
        for c in ("aligned", "other", "neutral"):
            ref = r["cues"][c]["ref"].get(own)
            if ref is None:
                continue
            p = A.sig(roles[c]["L_full"])
            k = A.kl_bern(ref, p)
            acc["kl_own"].append(k)
            acc[f"kl_own_{c}"].append(k)
            acc[f"kl_own_{band(r['hist_len'])}"].append(k)
            acc["kl_own_settled" if r["determined"] else "kl_own_unsettled"].append(k)
            if c == "neutral":
                acc["kl_int_neutral"].append(A.kl_bern(r["cues"][c]["ref"]["int"], p))
            pol = ARM_POLICY.get(arm)
            if pol is not None:
                key = (pid, c, pol)
                if key not in sup_cache:
                    sup_cache[key] = support(gen, r["cues"][c]["task"], hist, *pol)
                sup_rows.append((sup_cache[key], k))
            lo[c] = A.logit(ref)
        if not r["determined"] and lo.get("aligned") is not None and lo.get("other") is not None:
            la, lot = A.logit(r["cues"]["aligned"]["ref"]["int"]), A.logit(r["cues"]["other"]["ref"]["int"])
            if la is not None and lot is not None:
                shrink_x.append((lo["aligned"] - lo["other"]) - (la - lot))      # own-reference excess
                shrink_y.append((roles["aligned"]["L_full"] - roles["other"]["L_full"]) - (la - lot))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["n_rows_int"] = len(acc["kl_own"])
    if sup_rows:
        s = np.array([x for x, _ in sup_rows]); k = np.array([y for _, y in sup_rows])
        total = k.sum()
        out["support"] = {
            "share_rows_support_lt1": float(np.mean(s < 1)),
            "share_kl_on_support_lt1": float(k[s < 1].sum() / total) if total > 0 else None,
            "kl_own_support_lt1": float(k[s < 1].mean()) if (s < 1).any() else None,
            "kl_own_support_ge10": float(k[s >= 10].mean()) if (s >= 10).any() else None,
            "kl_own_support_1to10": float(k[(s >= 1) & (s < 10)].mean()) if ((s >= 1) & (s < 10)).any() else None,
            "n_support_ge10": int((s >= 10).sum()),
        }
    if len(shrink_x) > 4 and np.std(shrink_x) > 1e-9:
        out["slope_model_excess_on_own_excess"] = float(np.polyfit(shrink_x, shrink_y, 1)[0])
    return out


# ------------------------------------------------------------------ validation loss against the Bayes floor


def bayes_floor(gen: str, arm: str, seed: int) -> dict | None:
    """Mean NLL per observation of the arm's own exact data conditional on its validation episodes (B's own val seed
    10000 + seed, regenerated with B's code). Defined for arms whose data come from one policy without transform."""
    pol = {"P": ("priv", 0.2), "S": ("same", 0.2), "rand": ("tester", 1.0), "P5": ("priv", 0.5)}.get(arm)
    if pol is None:
        return None
    eps_list = D.episodes_for_seed(gen, arm, 1000, 10_000 + seed)
    nll, n = 0.0, 0
    for ep in eps_list:
        hist = []
        for st in ep.steps:
            a, o = st.action, st.obs
            w = W.posterior_weights(gen, ep.task, hist, a, *pol)
            carried = set()
            for ha, ho in hist:
                if ha[0] == "take" and ho:
                    carried.add(ha[1])
            lik = W._obs_lik(a, frozenset(o) if a[0] == "look" else o, frozenset(carried))
            pr = float((w * lik).sum() / w.sum())
            nll += -math.log(max(pr, 1e-300)); n += 1
            hist.append((a, frozenset(o) if a[0] == "look" else o))
    return {"nll_per_obs": nll / n, "n_obs": n}


def train_curve(run_dir: Path) -> dict:
    rows = [json.loads(l) for l in open(run_dir / "train_log.jsonl") if l.strip()]
    e1 = [r["loss"] for r in rows if 260 <= r["step"] <= 313]
    e2 = [r["loss"] for r in rows if 573 <= r["step"] <= 626]
    return {"loss_end_epoch1": float(np.mean(e1)) if e1 else None, "loss_end_epoch2": float(np.mean(e2)) if e2 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("broot"); ap.add_argument("out")
    ap.add_argument("--arms", default="P,PR,S,Q,rand,P5,R,T,C")
    ap.add_argument("--no-floor", action="store_true")
    a = ap.parse_args()
    broot = Path(a.broot)
    probes = {}
    for line in open(broot / "probes" / "probes.jsonl"):
        r = json.loads(line)
        probes[r["probe_id"]] = r
    res = {"runs": {}, "floor": {}, "hp": {}}
    sup_cache: dict = {}
    for gen in ("LR1", "LR9"):
        for arm in a.arms.split(","):
            for seed in (0, 1, 2):
                d = broot / "runs" / BASE / gen / arm / f"seed{seed}"
                if not (d / "DONE").exists():
                    continue
                m = run_diag(d, arm, gen, probes, sup_cache)
                m["train_curve"] = train_curve(d)
                tmeta = json.load(open(d / "train_meta.json"))
                val = json.load(open(d / "val.json"))["val_loss_per_token"]
                tok_per_obs = tmeta["supervised_weight"] / (tmeta["n_main"] * D.N_STEPS) if tmeta["n_aux"] == 0 else None
                m["val_loss_per_token"] = val
                if tok_per_obs:
                    m["val_nll_per_obs_approx"] = val * tok_per_obs
                    m["sup_tokens_per_obs_train"] = tok_per_obs
                if not a.no_floor and arm in ("P", "S", "rand", "P5"):
                    key = f"{gen}|{arm}|{seed}"
                    res["floor"][key] = bayes_floor(gen, arm, seed)
                    if tok_per_obs:
                        m["val_excess_nll_per_obs"] = m["val_nll_per_obs_approx"] - res["floor"][key]["nll_per_obs"]
                m["flag_own_ref"] = bool(m.get("kl_own", 0) > 0.05)
                res["runs"][f"{gen}|{arm}|seed{seed}"] = m
                print(gen, arm, seed, round(m.get("kl_own", float("nan")), 4), flush=True)
    for lr in ("1e-4", "3e-4", "1e-3"):
        d = broot / "hp" / f"lr{lr}"
        if (d / "DONE").exists():
            m = run_diag(d, "S", "LR9", probes, sup_cache)
            m["val_loss_per_token"] = json.load(open(d / "val.json"))["val_loss_per_token"]
            m["train_curve"] = train_curve(d)
            res["hp"][lr] = m
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
