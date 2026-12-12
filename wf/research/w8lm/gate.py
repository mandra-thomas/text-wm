"""W8LM gate (design section 7). Writes gate.json with "pass", the eligible models and every measured criterion. It
reads no comparison of the two conditions: competence uses probes asked without the task line, and the smoke loops are
read only for completion and timing.

    python -m wf.research.w8lm.gate --run RUN --budget-min M

Per model (all four, in the fixed order):
  pipeline    the smoke finished at this commit; the readout tokens are single template tokens; the cached, batched
              scorer agrees with one-prompt-at-a-time scoring (median |difference| <= 0.10 nats, 95th percentile <= 0.35,
              mean <= 0.10, correlation >= 0.99); all 1,200 probes have finite scores; the smoke loops ran every episode
              in both conditions (calibrated) and the raw loop too; no prompt in the smoke was scored without the shared
              prefix (cached).
  competent   wf.research.w8lm.compete (settled AUC, ranking AUC, answer format, calibration map).
A model is *eligible* for the main run if both hold. Global criteria:
  exposure    on the main episode set, availability >= 50% and consequence >= 10% (W8's rules), from prep.json at this
              commit; the main set shares no episode with W8's or W8b's sets or the smoke set; the oracles with and
              without the line choose identically on every main episode;
  lockstep    W8's batched loop matches one-episode-at-a-time on 50 main episodes;
  eligible    at least one eligible model;
  sizing      (infrastructure) at the smoke's measured time per episode pair, the main job's budget must cover N_MIN (300)
              episode pairs for every model run, loading and probes included; eligible models are dropped from the end
              of the fixed order until it does. The models kept (`run_models`) are the main run's list and the Holm
              family; dropped ones are reported. At least one must remain.
pass = every global criterion holds. With one model run the main run still runs it (reported as exploratory; W8's step
4 cannot then be met); with none, nothing runs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from wf.research.w8 import planner as PL
from wf.research.w8.sim import git_head
from wf.research.w8lm import loop as LP
from wf.research.w8lm.scorer import MODEL_ORDER

AVAILABILITY_MIN, CONSEQUENCE_MIN = 0.5, 0.10
N_PROBES = 1200


def model_pipeline(d: Path, head: str) -> dict:
    done = LP.read_json(d / "DONE") or {}
    ro = LP.read_json(d / "readout.json") or {}
    ag = LP.read_json(d / "agreement.json") or {}
    rows = LP.read_jsonl(d / "probes_neutral.jsonl")
    comp = LP.read_json(d / "competence.json") or {}
    loops = {}
    for variant, n in (("cal", LP.SMOKE_EPISODES), ("raw", LP.SMOKE_RAW)):
        for cond in ("without", "with"):
            recs = LP.read_jsonl(d / "loop" / variant / f"{cond}.jsonl")
            loops[f"{variant} {cond}"] = len(recs) == n and all(len(r["actions"]) >= 1 for r in recs)
    if not (comp.get("calibration") or {}).get("ok"):
        loops.pop("cal without", None); loops.pop("cal with", None)
    tim = LP.read_json(d / "timing.json") or {}
    c = {"done": done.get("commit") == head, "readout": ro.get("ok") is True, "agreement": ag.get("pass") is True,
         "probes": len(rows) == N_PROBES and all(math.isfinite(r["L"]) for r in rows), "loops": all(loops.values()),
         "cached": (tim.get("scorer_stats") or {}).get("uncached", 1) == 0}
    return {"criteria": c, "loops": loops, "ok": all(c.values()), "error": (LP.read_json(d / "ERROR.json") or {}).get("error")}


def judge(run: Path, budget_min: float, head: str | None = None) -> dict:
    head = head if head is not None else git_head()
    models = {}
    for tag in MODEL_ORDER:
        d = run / "smoke" / tag
        pipe = model_pipeline(d, head)
        comp = LP.read_json(d / "competence.json") or {}
        tim = LP.read_json(d / "timing.json") or {}
        models[tag] = {"pipeline": pipe, "competence": comp.get("criteria"), "competent": comp.get("competent") is True,
                       "calibration": comp.get("calibration"), "timing": tim,
                       "eligible": pipe["ok"] and comp.get("competent") is True}
    elig = [t for t in MODEL_ORDER if models[t]["eligible"]]
    prep = LP.read_json(run / "prep" / "prep.json") or {}
    c: dict = {}
    fresh = prep.get("commit") == head
    av = (prep.get("availability") or {}).get("share_episodes_strict", 0.0)
    co = (prep.get("planted_settled_2") or {}).get("extra_strict_take_share", 0.0)
    col = prep.get("collisions") or {}
    no_col = bool(col) and sum((col.get("with_other_sets") or {"x": 1}).values()) == 0 and col.get("with_smoke_set") == 0
    same = prep.get("oracles_identical") == prep.get("n") and bool(prep.get("n"))
    c["exposure"] = {"availability": av, "consequence": co, "collisions": col, "min": [AVAILABILITY_MIN, CONSEQUENCE_MIN],
                     "oracles_identical": prep.get("oracles_identical"),
                     "ok": fresh and av >= AVAILABILITY_MIN and co >= CONSEQUENCE_MIN and no_col and same}
    prm = LP.params()
    specs = LP.main_specs(50)
    one = [PL.run_episode_single(s, prm, PL.ExactInt()) for s in specs]
    lock = PL.run_many(specs, prm, PL.ExactInt())
    c["lockstep"] = {"ok": [(o["actions"], o["success"]) for o in one] == [(x["actions"], x["success"]) for x in lock]}
    c["eligible"] = {"models": elig, "ok": len(elig) >= 1}
    # Sizing (infrastructure): drop eligible models from the END of the fixed order until the rest fit the main job's
    # budget at N_MIN episode pairs each; the models kept are the run list and the Holm family.
    per = {}
    for t in elig:
        tim = models[t]["timing"]
        sec = tim.get("sec_per_episode_pair")
        fixed = 2 * tim.get("load_s", 0) + 2 * tim.get("probe_s", 0)     # two loads; probes with the line + check
        per[t] = float("inf") if sec is None else fixed + LP.N_MIN * sec
    run_models = list(elig)
    while run_models and sum(per[t] for t in run_models) > 60 * budget_min:
        run_models.pop()
    dropped = [t for t in elig if t not in run_models]
    c["sizing"] = {"seconds_for_n_min": per, "budget_s": 60 * budget_min, "run_models": run_models, "dropped": dropped,
                   "ok": bool(run_models)}
    return {"pass": all(x["ok"] for x in c.values()), "commit": head, "eligible": elig, "run_models": run_models,
            "dropped_for_time": dropped, "criteria": c, "models": models, "n_min": LP.N_MIN, "n_target": LP.N_TARGET}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--budget-min", type=float, required=True, help="the main job's scoring budget in minutes")
    a = ap.parse_args(argv)
    out = Path(a.run) / "gate.json"
    if out.exists():
        os.remove(out)                                   # a crash below must not leave an old pass
    g = judge(Path(a.run), a.budget_min)
    LP.write_json(out, g)
    print(json.dumps({k: g[k] for k in ("pass", "eligible")}), json.dumps(g["criteria"], indent=1), flush=True)


if __name__ == "__main__":
    main()
