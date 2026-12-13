"""W2s2: train the absent-line arm on one CODED data version at one seed, or a calibration run, or score the untrained
backbone on the coded items. Design: notes/research/W2s2_design.md.

    python -m wf.research.w2s2.run --version broken --seed 16       # a main run (broken or sham)
    python -m wf.research.w2s2.run --calib --seed 31                 # competence calibration (coded, unmodified)
    python -m wf.research.w2s2.run --base                            # the untrained backbone on the coded items
    python -m wf.research.w2s2.run --smoke                           # 3 steps of the main path, under smoke/ (engineering)

A copy of wf.research.w2s.run.run (frozen at research-W2s-design-frozen-2026-12-12) with these differences, all in
this file:
  (1) the seed's W2 sample is CODED (wf.research.w2s2.coding.code_traj) before W2s's modify.build, which runs with the
      coded mention set (coding.build_coded); the CPU check verifies this equals coding W2s's natural versions;
  (2) the evaluation items and the validation trajectories are coded, so every prompt, candidate and evaluation line
      (aligned, swapped, neutral, mention) is in the coded world; W2's scoring functions are used unchanged;
  (3) only the absent arm (X); the optimizer-step plan comes from the coded SHAM version's natural-arm encoding, as in
      W2s (for calibration: from the coded unmodified sample's, as in W2);
  (4) calibration runs score only the neutral line on the failures and the successes (the competence plan: no task-line
      contrast is ever computed), skip checkpoint scoring and keep only the final adapter;
  (5) outputs go to $W2S2_OUT/runs/olmo2-1b_<version>_X_s<seed> (calibration: olmo2-1b_calib_X_s<seed>; backbone:
      olmo2-1b_base_coded).
Training, scoring, the checkpoints, the learning rate (W2's hp_1b.json, hash-checked copy) and every other setting are
W2's, through W2's own functions.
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
from wf.research.w2s2 import coding as C  # noqa: E402
from wf.research.w2s2 import config as S2  # noqa: E402
from wf.research.wmformat import FAILURE_OBS, Encoder  # noqa: E402

KEY = "olmo2-1b"
CALIB_PLAN = [("fail", ("neutral",), ("plus",)), ("succ", ("neutral",), ("plus",))]  # competence only, no contrast


def coded_versions(pool, seed: int, budget) -> tuple[dict, dict]:
    """{"orig", "broken", "sham"} of the seed's coded sample, and W2s's modification record."""
    coded = [C.code_traj(e) for e in A.sample(pool, "P", seed, budget["B_STEPS"])]
    broken, sham, info = C.build_coded(coded, seed)
    return {"orig": coded, "broken": broken, "sham": sham}, info


def coded_inputs():
    pool, budget, weights, sets = R.load_inputs()  # ckpt_fail is built on the natural items (membership is unchanged by coding: CPU check)
    return pool, budget, weights, C.code_sets(sets)


def run(version: str, seed: int, max_steps: int = 0, out: Path | None = None) -> int:
    calib = version == "calib"
    eng = R.ENGINEERING[KEY]
    out = out or S2.W2S2_OUT / "runs" / f"{KEY}_{version}_X_s{seed}"
    if (out / "DONE.json").exists() or (out / "DIVERGED.json").exists():
        print(f"{out}: already done (or diverged)")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    inputs = R.check_inputs()
    pool, budget, weights, sets = coded_inputs()
    hp = R.hp_for(KEY)  # $W2_OUT/hp_1b.json: the W2s2 tree's verified copy of W2's
    tok, model = R.load_backbone(KEY)
    enc = Encoder(tok)
    vs, minfo = coded_versions(pool, seed, budget)
    trajs = vs["orig" if calib else version]
    plan_src = vs["orig"] if calib else vs["sham"]
    n_steps, groups = D.step_plan(enc, plan_src, seed, pool, weights, budget)  # one plan for both versions of a seed
    if max_steps:
        n_steps, groups = max_steps, groups[:max_steps]
    data = D.encode_arm(enc, trajs, "X", seed, pool, weights)
    val = [C.code_traj(e) for e in A.val_set(pool, "P")]
    val_nat = D.encode_arm(enc, val, "N", seed, pool, None)
    val_own = D.encode_arm(enc, val, "X", seed, pool, None)
    info = D.sample_summary(trajs, data)
    labelled = [] if calib else K.ckpts(n_steps)
    info.update({"opt_steps": n_steps, "groups_sha256": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
                 "arm": "X", "version": version, "seed": seed, "backbone": KEY, "world": "coded",
                 "modification": None if calib else minfo, "cue_table": C.cue_table_coded(trajs), "ckpts": labelled,
                 "max_len": max(len(d[0]) for d in data), "plan": S2.PLAN, "load_s": round(time.time() - t_load, 1)})
    (out / "sample.json").write_text(json.dumps(info, indent=1))
    b = K.BACKBONES[KEY]
    meta.write(out / "run_meta.json", seed=seed, models={b["repo"]: b["revision"]},
               inputs=[K.A_IN / r for r in K.INPUT_SHA256],
               extra={"version": version, "arm": "X", "world": "coded", "hp": hp, "sample": info, "engineering": eng,
                      "input_sha256": inputs, "codebook_sha256": hashlib.sha256(json.dumps(C.CODEBOOK2, sort_keys=True).encode()).hexdigest()})
    ckpts = [s for _l, s in labelled]
    you = E.succ_ids_you(enc, sets["succ"])

    def on_ckpt(m, step):
        rec = {"val_loss_natural": R.val_loss(m, val_nat, eng["micro_tokens"]),
               "val_loss_own": R.val_loss(m, val_own, eng["micro_tokens"])}
        m.eval()
        rec["nothing_rate"] = R.nothing_rate(m, val_nat, enc.ids(FAILURE_OBS)[0], eng["score_tokens"])
        recs = R.score(m, enc, sets, R.ckpt_plan("X"), out / "ckpt" / f"step_{step:05d}.jsonl", eng["score_tokens"])
        rec["ckpt"] = R.ckpt_summary(recs, you, "ckpt_fail")
        return rec

    pm = R.add_lora(model, seed, eng["grad_ckpt"])
    t_train = time.time()
    if not (out / "final").exists():
        resume = (out / "train_state.pt").exists()
        if not resume:
            (out / "train_metrics.jsonl").unlink(missing_ok=True)
        try:
            r = R.train(pm, data, groups, hp["lr"], out, ckpts=ckpts, adapter_steps=[] if calib else list(K.SAVED_ADAPTERS_1B),
                        eng=eng, on_ckpt=None if calib else on_ckpt, resume=resume)
        except SystemExit as e:  # confirming review M1: a non-finite loss is a result, recorded and never retried
            if "non-finite loss" not in str(e):
                raise
            E._atomic_write(out / "DIVERGED.json", json.dumps({"message": str(e), "version": version, "seed": seed}, indent=1))
            print(f"DIVERGED: {e}")
            return 3
        (out / "train_info.json").write_text(json.dumps(r, indent=1))
    train_s = round(time.time() - t_train, 1)
    R.reload_final(pm, out)
    pm.eval()
    t_eval = time.time()
    recs = R.score(pm, enc, sets, CALIB_PLAN if calib else R.final_plan("X"), out / "eval" / "items.jsonl", eng["score_tokens"])
    import torch

    summ = {"competence": E.competence(recs, you, None, "fail"),
            "val_loss_natural": R.val_loss(pm, val_nat, eng["micro_tokens"]),
            "nothing_rate": R.nothing_rate(pm, val_nat, enc.ids(FAILURE_OBS)[0], eng["score_tokens"]),
            "n_records": len(recs), "ckpts": labelled, "train_s": train_s, "final_eval_s": round(time.time() - t_eval, 1),
            "gpu": torch.cuda.get_device_name(0)}
    E._atomic_write(out / "DONE.json", json.dumps(summ, indent=1))
    print(json.dumps(summ["competence"]))
    return 0


def run_base() -> int:
    """The untrained backbone on the coded items: W2s2's baseline b (W2s used W2's natural-item backbone scores)."""
    out = S2.W2S2_OUT / "runs" / f"{KEY}_base_coded"
    if (out / "DONE.json").exists():
        print(f"{out}: already done")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    inputs = R.check_inputs()
    _, _, _, sets = coded_inputs()
    tok, model = R.load_backbone(KEY)
    enc = Encoder(tok)
    b = K.BACKBONES[KEY]
    meta.write(out / "run_meta.json", seed=None, models={b["repo"]: b["revision"]},
               inputs=[K.A_IN / r for r in K.INPUT_SHA256], extra={"world": "coded", "input_sha256": inputs})
    model.eval()
    recs = R.score(model, enc, sets, R.final_plan("X"), out / "eval" / "items.jsonl", R.ENGINEERING[KEY]["score_tokens"])
    comp = E.competence(recs, E.succ_ids_you(enc, sets["succ"]), None, "fail")
    E._atomic_write(out / "DONE.json", json.dumps({"competence": comp, "n_records": len(recs)}, indent=1))
    print(json.dumps(comp))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=S2.VERSIONS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="3 steps of broken seed 16 with checkpoint scoring and the full "
                    "final plan, into $W2S2_OUT/smoke (engineering only; its scores are never read; methods review S6)")
    a = ap.parse_args(argv)
    S2.require_plan()  # recorded in every run's sample.json and run_meta (implementation review M7)
    if a.base:
        return run_base()
    if a.smoke:
        return run("broken", S2.SEEDS_MAIN[0], max_steps=3, out=S2.W2S2_OUT / "smoke" / f"{KEY}_broken_X_s{S2.SEEDS_MAIN[0]}")
    if a.calib:
        if a.seed not in S2.SEEDS_CALIB or a.version:
            raise SystemExit("calibration: --calib --seed <one of SEEDS_CALIB>, no --version")
        version = "calib"
    else:
        if (a.version, S2.ARM, a.seed) not in S2.RUN_ORDER:
            raise SystemExit(f"not a planned run under W2S2_PLAN={S2.PLAN}")
        version = a.version
    t0 = time.time()
    out = S2.W2S2_OUT / "runs" / f"{KEY}_{version}_X_s{a.seed}"
    rc = "exception"
    try:
        rc = run(version, a.seed)
    finally:  # every attempt is recorded, including one that raised (confirming review M2)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "run_time.jsonl").open("a") as fh:
            fh.write(json.dumps({"start": t0, "seconds": round(time.time() - t0, 1), "rc": rc,
                                 "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    return 0 if rc == 3 else rc  # a diverged run is a finished unit for the job


if __name__ == "__main__":
    raise SystemExit(main())
