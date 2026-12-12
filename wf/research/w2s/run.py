"""W2s: train one arm (X absent line, or N natural) on one data version (broken or sham) at one seed.

    python -m wf.research.w2s.run --version broken --arm X --seed 7

A copy of wf.research.w2.run.run_arm (frozen at research-W2-design-frozen-2026-12-11) with three differences, all
in this file: (1) the trajectories are the seed's W2 sample after wf.research.w2s.modify.build; (2) the optimizer-step
plan is computed from the SHAM version's natural arm and used for both versions and both arms, so every run of a seed
takes the same steps; (3) outputs go to $W2S_OUT/runs/olmo2-1b_<version>_<arm>_s<seed>. Training, scoring, the
checkpoints, the learning rate (W2's hp_1b.json) and every other setting are W2's, through W2's own functions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("A_BACKBONE", "olmo2-7b")

from wf.research import arms as A  # noqa: E402
from wf.research import eval_wm as E  # noqa: E402
from wf.research import meta  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import data as D  # noqa: E402
from wf.research.w2 import run as R  # noqa: E402
from wf.research.w2s import config as S  # noqa: E402
from wf.research.w2s import modify as M  # noqa: E402
from wf.research.wmformat import FAILURE_OBS, Encoder  # noqa: E402


def target_takes(trajs: list[dict]) -> int:
    """How many takes to move from 'listed before' to 'not listed before' so that the two success rates become equal:
    with L listed takes of which Ls succeed, Lf fail, and U not-listed takes (all failing), k = Ls U / (Lf + U)."""
    t = M.cue_table(trajs)
    L, U = t["listed_before"]["n"], t["not_listed_before"]["n"]
    Ls = round(t["listed_before"]["success"] * L)
    return round(Ls * U / ((L - Ls) + U))


def versions(pool, seed: int, budget) -> tuple[dict, dict]:
    trajs = A.sample(pool, "P", seed, budget["B_STEPS"])
    broken, sham, info = M.build(trajs, seed, target_takes(trajs))
    return {"broken": broken, "sham": sham}, info


def run(version: str, arm: str, seed: int, max_steps: int = 0, out: Path | None = None) -> int:
    key = "olmo2-1b"
    eng = R.ENGINEERING[key]
    out = out or S.W2S_OUT / "runs" / f"{key}_{version}_{arm}_s{seed}"
    if (out / "DONE.json").exists():
        print(f"{out}: already done")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    inputs = R.check_inputs()
    pool, budget, weights, sets = R.load_inputs()
    hp = R.hp_for(key)  # $W2_OUT/hp_1b.json: W2's copy (W2_OUT points at the W2s tree, which holds a verified copy)
    tok, model = R.load_backbone(key)
    enc = Encoder(tok)
    vs, minfo = versions(pool, seed, budget)
    trajs = vs[version]
    n_steps, groups = D.step_plan(enc, vs["sham"], seed, pool, weights, budget)  # one plan for both versions
    if max_steps:
        n_steps, groups = max_steps, groups[:max_steps]
    data = D.encode_arm(enc, trajs, arm, seed, pool, weights)
    val = A.val_set(pool, "P")
    val_nat = D.encode_arm(enc, val, "N", seed, pool, None)
    val_own = D.encode_arm(enc, val, arm, seed, pool, None)
    info = D.sample_summary(trajs, data)
    labelled = K.ckpts(n_steps)
    info.update({"opt_steps": n_steps, "groups_sha256": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
                 "arm": arm, "version": version, "seed": seed, "backbone": key, "modification": minfo,
                 "cue_table": M.cue_table(trajs), "ckpts": labelled, "load_s": round(time.time() - t_load, 1)})
    (out / "sample.json").write_text(json.dumps(info, indent=1))
    b = K.BACKBONES[key]
    meta.write(out / "run_meta.json", seed=seed, models={b["repo"]: b["revision"]},
               inputs=[K.A_IN / r for r in K.INPUT_SHA256],
               extra={"version": version, "arm": arm, "hp": hp, "sample": info, "engineering": eng, "input_sha256": inputs})
    ckpts = [s for _l, s in labelled]
    you = E.succ_ids_you(enc, sets["succ"])

    def on_ckpt(m, step):
        rec = {"val_loss_natural": R.val_loss(m, val_nat, eng["micro_tokens"]),
               "val_loss_own": R.val_loss(m, val_own, eng["micro_tokens"])}
        m.eval()
        rec["nothing_rate"] = R.nothing_rate(m, val_nat, enc.ids(FAILURE_OBS)[0], eng["score_tokens"])
        recs = R.score(m, enc, sets, R.ckpt_plan(arm), out / "ckpt" / f"step_{step:05d}.jsonl", eng["score_tokens"])
        rec["ckpt"] = R.ckpt_summary(recs, you, "ckpt_fail")
        return rec

    pm = R.add_lora(model, seed, eng["grad_ckpt"])
    if not (out / "final").exists():
        resume = (out / "train_state.pt").exists()
        if not resume:
            (out / "train_metrics.jsonl").unlink(missing_ok=True)
        r = R.train(pm, data, groups, hp["lr"], out, ckpts=ckpts, adapter_steps=list(K.SAVED_ADAPTERS_1B), eng=eng,
                    on_ckpt=on_ckpt, resume=resume)
        (out / "train_info.json").write_text(json.dumps(r, indent=1))
    R.reload_final(pm, out)
    pm.eval()
    t_eval = time.time()
    recs = R.score(pm, enc, sets, R.final_plan(arm), out / "eval" / "items.jsonl", eng["score_tokens"])
    import torch

    summ = {"competence": E.competence(recs, you, None, "fail"),
            "val_loss_natural": R.val_loss(pm, val_nat, eng["micro_tokens"]),
            "nothing_rate": R.nothing_rate(pm, val_nat, enc.ids(FAILURE_OBS)[0], eng["score_tokens"]),
            "n_records": len(recs), "ckpts": labelled, "final_eval_s": round(time.time() - t_eval, 1),
            "gpu": torch.cuda.get_device_name(0)}
    E._atomic_write(out / "DONE.json", json.dumps(summ, indent=1))
    print(json.dumps(summ["competence"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=S.VERSIONS, required=True)
    ap.add_argument("--arm", choices=("X", "N"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="3 steps into $W2S_OUT/smoke (engineering only)")
    a = ap.parse_args(argv)
    if a.smoke:
        return run(a.version, a.arm, a.seed, max_steps=3, out=S.W2S_OUT / "smoke" / f"{a.version}_{a.arm}_s{a.seed}")
    if (a.version, a.arm, a.seed) not in S.RUN_ORDER:
        raise SystemExit("not a planned run")
    t0 = time.time()
    rc = run(a.version, a.arm, a.seed)
    out = S.W2S_OUT / "runs" / f"olmo2-1b_{a.version}_{a.arm}_s{a.seed}"
    with (out / "run_time.jsonl").open("a") as fh:
        fh.write(json.dumps({"start": t0, "seconds": round(time.time() - t0, 1), "rc": rc,
                             "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
