"""POST HOC (written 2026-12-12 after DR's competence gate stopped the OLMo study; no training, no new scores).

Why did OLMo runs of the uncoupled and anti-informed arms fail the learned-dynamics check? Two inputs:
  1. Training-data counts: how often a take follows a "sighting" (an earlier look in this episode reported the taken
     object in that box, and the take is not settled), and how often such takes succeed, in DR's arms (seeds 0 and 1)
     and in B's random-tester, same-information and privileged arms (LR1, seeds 0 and 1, B's own generator).
  2. Stored per-run values of the 10 OLMo runs: validation loss, last logged training loss, sighting prediction,
     neutral-line success on certain-success probes, retry registration (from scores_final.jsonl; no model loaded).

    python scripts/research/DR_posthoc_competence.py DR_ROOT PROBES.jsonl OUT.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.dr import family as F
from wf.research.dr import metrics as M
from wf.research.house import data as BD
from wf.research.house import world as W


def sighted_counts(eps):
    """eps: [(task, steps)]. Counts of unsettled takes after a sighting of that object in that box, and successes."""
    n_take = n_sight = n_sight_ok = n_ep_with = 0
    for task, steps in eps:
        know = W.Know(); had = False
        for a, o in steps:
            if a[0] == "take":
                n_take += 1
                obj, b = a[1], a[2]
                sighted = (b in know.seen.get(obj, set()) and obj not in know.carried
                           and b not in know.tried.get(obj, set()) and b not in know.locked)
                if sighted:
                    n_sight += 1; n_sight_ok += int(bool(o)); had = True
            know.update(a, frozenset(o) if a[0] == "look" else o)
        n_ep_with += int(had)
    return {"takes": n_take, "sighted_takes": n_sight, "sighted_success": n_sight_ok,
            "sighted_success_rate": n_sight_ok / n_sight if n_sight else None,
            "episodes_with_a_sighted_take": n_ep_with, "episodes": len(eps)}


def job(spec):
    src, arm, seed = spec
    if src == "DR":
        eps = [(t, s) for t, s, _ in F.episodes(arm, 20000, seed)]
    else:
        eps = [(e.task, [(st.action, st.obs) for st in e.steps]) for e in BD.episodes_for_seed("LR1", arm, 20000, seed)]
    return f"{src}|{arm}|{seed}", sighted_counts(eps)


def run_values(root: Path, probes: dict):
    out = {}
    pairs = M.pairs_by_type(probes)
    certain = [s for s, _ in pairs["certain"]]
    U = M.unsettled_int(probes)
    sig = [p for p in U if M.int_ref(probes[p], "neutral") >= 0.7]
    for arm in F.ARM_NAMES:
        for seed in (0, 1):
            d = root / "runs" / arm / f"seed{seed}"
            if not (d / "scores_final.jsonl").exists():
                continue
            sc = M.read_scores(d / "scores_final.jsonl")
            log = [json.loads(l) for l in open(d / "train_log.jsonl")]
            out[f"{arm}|{seed}"] = {
                "val_loss_per_token": json.load(open(d / "val.json"))["val_loss_per_token"],
                "train_loss_last": log[-1]["loss"],
                "train_loss_mid": log[len(log) // 2]["loss"],
                "sighting_pred": float(np.mean([M.sigmoid(sc[(p, "neutral")][0]) for p in sig])),
                "certain_success_pred": float(np.mean([M.sigmoid(sc[(p, "neutral")][0]) for p in certain])),
                "R_retry": float(np.mean([sc[(tw, "neutral")][0] - sc[(s, "neutral")][0] for s, tw in pairs["retry"]])),
                "gpu": json.load(open(d / "run_meta.json")).get("gpu", "")[:20]}
    return out


if __name__ == "__main__":
    root, probes_p, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    specs = [("DR", a, s) for a in F.ARM_NAMES for s in (0, 1)] + [("B", a, s) for a in ("rand", "S", "P") for s in (0, 1)]
    with ProcessPoolExecutor(16) as ex:
        counts = dict(ex.map(job, specs))
    res = {"note": "post hoc; no training", "data_counts": counts,
           "olmo_runs": run_values(root, M.load_probes(probes_p))}
    json.dump(res, open(out, "w"), indent=1)
    for k, v in counts.items():
        print(k, v)
    for k, v in res["olmo_runs"].items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
