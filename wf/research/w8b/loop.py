"""W8b GPU job: W8's frozen language-model loop on W8b's fresh episode sets, then the divergence pass.

    python -m wf.research.w8b.loop --prep PREP_DIR [the arguments of wf.research.w8.lm_loop]

Phase 1 is W8's lm_loop unchanged except for the episode seed: lm_loop draws training seed k's episodes from CRN_SEED + k, a
module-level name, set here to W8b's CRN_B.

Phase 2 (design section 4) serves the classification of lost episodes. For every run asked with the task line, every
episode that the run loses but the exact (oracle) planner wins is replayed to the first step at which the two planners'
actions differ (their histories are identical up to there). At that state the same model is asked again *without* the task
line, and the action the planner would then take is recorded. Output: <arm>/seed<k>/aligned/divergence.jsonl and
DIVERGENCE_DONE, per run, resumable.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from wf.research.w8 import lm_loop as LM
from wf.research.w8 import planner as PL
from wf.research.w8.sim import PRIMARY, git_head
from wf.research.w8b.prep import CRN_B


def replay_to(spec, params, actions: list) -> PL.EpisodeState:
    """The state after taking the given actions (the planner's own bookkeeping, with the actions forced)."""
    st = PL.EpisodeState.start(spec, params)
    for a in actions:
        a = tuple(a)
        o = st._observe(a)
        st.hist.append((a, o))
        st.know.update(a, o)
        if a[0] == "take":
            st.takes_left -= 1
            if o:
                st.carried.add(a[1])
        st.steps_left -= 1
        if st.takes_left <= 0 and not st.success:
            st.steps_left = 0
    return st


def first_divergence(a: list, b: list) -> int:
    for t, (x, y) in enumerate(zip(a, b)):
        if list(x) != list(y):
            return t
    return min(len(a), len(b))


def divergence_records(specs, params, with_line: list, oracle: list, predict_neutral) -> list:
    """For every episode lost with the line but won by the oracle: the first divergence and the neutral decision there."""
    todo = []
    for sp, w, o in zip(specs, with_line, oracle):
        assert w["spec"] == o["spec"] == PL.spec_hash(sp, params)
        if w["success"] == 0 and o["success"] == 1:
            t = first_divergence(w["actions"], o["actions"])
            todo.append((sp, w, o, t, replay_to(sp, params, w["actions"][:t])))
    preds = predict_neutral([st for *_, st in todo]) if todo else []
    out = []
    for (sp, w, o, t, st), p in zip(todo, preds):
        a_neutral = st.decide(np.asarray(p, float))
        out.append({"eid": sp.eid, "spec": w["spec"], "t": t, "a_with": list(w["actions"][t]),
                    "a_oracle": list(o["actions"][t]), "a_without": list(a_neutral),
                    "p_with": w["log"][t]["p_hat"], "p_without": [float(x) for x in p], "pi": w["log"][t]["pi"]})
    return out


def divergence_phase(a, lines, prep: Path) -> None:
    import torch
    from wf.research.house.run import load_model
    device = torch.device(a.device)
    tok, base = load_model(a.base, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
    base.to(device)
    r = LM.Runner(a, device, tok, base)
    params = PL.Params(**PRIMARY)
    order = sorted({(arm, seed) for arm, seed, v, _ in lines if v == "aligned"},
                   key=lambda x: (("P", "S", "PR", "Q", "R").index(x[0]) if x[0] in ("P", "S", "PR", "Q", "R") else 9, x[1]))
    for arm, seed in order:
        vdir = Path(a.out) / arm / f"seed{seed}" / "aligned"
        if (LM.read_json(vdir / "DIVERGENCE_DONE") or {}).get("commit") == git_head():
            continue
        try:
            done = LM.read_json(vdir / "DONE") or {}
            if done.get("commit") != git_head():
                raise RuntimeError("closed-loop run not done at this commit")
            recs = [json.loads(l) for l in open(vdir / "episodes.jsonl")]
            oracle = [json.loads(l) for l in open(prep / f"ref_seed{seed}.jsonl")][:len(recs)]
            specs = PL.make_specs(params, CRN_B + seed, len(recs))
            r.load(arm, seed)
            log: list = []
            pred = LM.lm_batch_predict(r.model, tok, device, a.dtype, "neutral", lambda L: L, log, a.bs)
            t0 = time.time()
            out = divergence_records(specs, params, recs, oracle, pred)
            LM.write_jsonl(vdir / "divergence.jsonl", out)
            LM.write_json(vdir / "DIVERGENCE_DONE", {"commit": git_head(), "n": len(out)})
            print(f"divergence {arm} {seed}: {len(out)} episodes in {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            LM.write_json(vdir / "DIVERGENCE_ERROR.json", {"error": repr(e), "trace": traceback.format_exc()})
            print(f"DIVERGENCE ERROR {arm} {seed}: {e!r}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--skip-divergence", action="store_true")
    own, rest = ap.parse_known_args(argv)
    LM.CRN_SEED = CRN_B
    LM.main(rest)
    if own.skip_divergence:
        return
    p = argparse.ArgumentParser()
    for x in ("--out", "--runlist", "--b-runs", "--probes", "--base", "--adapter-sha"):
        p.add_argument(x, required=True)
    p.add_argument("--n-check", type=int, default=300)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--bs", type=int, default=64)
    a = p.parse_args(rest)
    divergence_phase(a, LM.read_runlist(a.runlist), Path(own.prep))


if __name__ == "__main__":
    main()
