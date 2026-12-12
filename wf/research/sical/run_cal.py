"""Train one SIcal model (SI2's natural arm under a recipe) and measure its competence (SIcal design, sections 3-6).

    python -m wf.research.sical.run_cal --out DIR --base MODEL_PATH --recipe RT --seed 41 --probes-dir PROBES_DIR
    python -m wf.research.sical.run_cal --out DIR --base MODEL_PATH --recipe R0 --seed 941 --probes-dir PROBES_DIR --smoke

Training is SI2's runner's path for the natural arm, step for step (`wf.research.si2.run2.main` with --arm N): the
same data builder, held-out leak refusal, batched encoding with its self-check, training loop, bfloat16 adapter save
and validation loss. Not done: SI2's consistency divergence on settled steps (a dependence measure) and SI2's probe
scoring. Instead the run scores the three competence files (probes_cal.FILES): F1 under the six lines SI2's
competence rule reads, F2 and S under the neutral line U only; computes SI2's competence rule in memory; and writes
only neutral-line-U rows and the competence numbers (competence_cal). A subset of F1 is re-scored with SI2's own
scorer as an equivalence check.

Resume: DONE -> skip; adapter_final present -> training skipped (the bfloat16 adapter is loaded, and recorded);
scoring is always redone from the start (its outputs are replaced, never appended).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path


def main(argv=None):
    from wf.research.sical import recipes as RC
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-id", default="")
    ap.add_argument("--recipe", required=True, choices=list(RC.RECIPES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--probes-dir", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny run: few episodes, a few probes per stratum")
    ap.add_argument("--dry-cpu", action="store_true", help="CPU dry run of a smoke run (refused where a GPU exists)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("done already:", out)
        return
    RC.check_logging()
    import numpy as np
    import torch
    from types import SimpleNamespace
    from wf.research.house import run as B
    from wf.research.si import world as W
    from wf.research.si.run import same_config
    from wf.research.si2 import arms2 as A
    from wf.research.si2 import data2 as D
    from wf.research.si2 import run2 as R2
    from wf.research.si2 import tokcheck2
    from wf.research.si2 import train2 as T
    from wf.research.sical import competence_cal as CC
    from wf.research.sical import probes_cal as PC
    from wf.research.sical import score_cal as SC

    rc = RC.recipe(a.recipe, smoke=a.smoke, dry_cpu=a.dry_cpu)
    if a.dry_cpu and torch.cuda.is_available():
        sys.exit("--dry-cpu is for CPU dry runs only: refused on a GPU node")
    pdir = Path(a.probes_dir)
    files = {f: pdir / f"comp_{f}.jsonl" for f in PC.FILES}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {**rc, "seed": a.seed, "base": a.base, "base_id": a.base_id, "smoke": a.smoke, "lam": A.LAMBDA,
           "logging": RC.logging_constants(), "probe_sha": {f: B.file_sha(p) for f, p in files.items()},
           "git_commit": B.sh(["git", "rev-parse", "HEAD"])}
    cfgp = out / "config.json"
    if cfgp.exists() and not same_config(json.load(open(cfgp)), cfg):
        sys.exit(f"config in {cfgp} differs from this invocation; refusing to mix runs")
    if not cfgp.exists():
        json.dump(cfg, open(cfgp, "w"), indent=1, sort_keys=True)
    meta = {"argv": sys.argv, "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": cfg["git_commit"], "git_dirty": B.sh(["git", "status", "--porcelain"]) != "",
            "gpu": B.sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    try:
        import peft
        import transformers
        meta["transformers"], meta["peft"] = transformers.__version__, peft.__version__
    except Exception:  # noqa: BLE001
        pass
    t0 = time.time()
    tok, model = B.load_model(a.base, dtype=getattr(torch, rc["dtype"]))
    if a.smoke:
        json.dump(tokcheck2.run_all(tok), open(out / "tokcheck.json", "w"), indent=1)
    # ---- data and training: SI2's runner, natural arm (run2.main), step for step
    t_data = time.time()
    d = D.build(W.E1, "N", rc["n_train"], a.seed)
    val = D.build(W.E1, "N", rc["n_val"], 10_000 + a.seed)
    leak = D.leak_check(W.E1, d)
    if d.heldout_steps != 0 or leak["heldout_settled"] != 0:
        sys.exit(f"held-out settlement found in the training data ({d.heldout_steps} steps, {leak}): refused")
    nat, aux = R2.encode_data(B, tok, d, rc["max_len"])
    nat_va = R2.encode_batch(tok, val.natural, rc["max_len"])
    tm = {"recipe": a.recipe, "n_natural": len(nat), "n_items_per_epoch": [len(x) for x in aux],
          "tokens_natural": int(sum(len(x[0]) for x in nat)), "straddle_tokens": int(sum(x[2] for x in nat)),
          "heldout_steps_in_training": d.heldout_steps, "leak_check": leak, "gen_stats": d.gen_stats,
          "plan": d.plan, "data_sha": D.sha256_data(d), "data_sec": round(time.time() - t_data, 1)}
    json.dump(tm, open(out / "train_meta.json", "w"), indent=1)
    from peft import PeftModel
    if not (out / "adapter_final" / "adapter_config.json").exists():
        targs = SimpleNamespace(seed=a.seed, lora_r=rc["lora_r"], lr=rc["lr"], bs=rc["bs"], epochs=rc["epochs"])
        model, st = T.train(targs, tok, model, nat, aux, out, device, A.LAMBDA)
        T.save_adapter_bf16(model, out / "adapter_final")
        json.dump({"val_loss_per_token": B.evaluate_loss(model, tok, nat_va, device, rc["bs"]), **st},
                  open(out / "val.json", "w"))
    else:
        model = PeftModel.from_pretrained(model, out / "adapter_final").to(device)
        try:
            json.load(open(out / "val.json"))
            val_ok = True
        except Exception:  # noqa: BLE001  (missing or truncated)
            val_ok = False
        if not val_ok:
            json.dump({"val_loss_per_token": B.evaluate_loss(model, tok, nat_va, device, rc["bs"]),
                       "recomputed": True}, open(out / "val.json", "w"))
        meta["scored_from_reloaded_bf16_adapter"] = True
    # ---- competence scoring (float32, as SI2)
    t_score = time.time()
    model = model.float()
    for f in ("scores_neU.jsonl", "competence.json", "equiv_si2.jsonl"):
        (out / f).unlink(missing_ok=True)
    comp, persisted = {}, []
    for f, path in files.items():
        recs = PC.load(path)
        if a.smoke:
            recs = PC.subset(recs, RC.SMOKE["per_stratum"])
        lines = CC.SIX if f == "F1" else (CC.AUC_LINE,)
        rows = SC.score_first(model, tok, SC.jobs_for(recs, lines, a.seed), device)
        L = {(r["probe_id"], r["line"]): r["L_first"] for r in rows}
        Lu = {pid: v for (pid, lk), v in L.items() if lk == CC.AUC_LINE}
        if any(v is None for v in L.values()) or len(Lu) != len(recs):
            sys.exit(f"{f}: undefined or missing first-token readouts: refused")
        e = {"n_rows": len(rows), "auc": CC.auc_file(recs, Lu),
             "median_mass": float(np.median([r["mass_first"] for r in rows])),
             "shared_context_share": float(np.mean([r["shared_context"] for r in rows])),
             "straddle_rows": int(sum(r["straddle"] for r in rows))}
        if f == "F1":
            full = CC.competence_full(recs, L)          # SI2's rule, on the in-memory six-line matrix
            assert abs(full["auc"] - e["auc"]) < 1e-12
            e.update(kl_model=full["kl_model"], kl_blind=full["kl_blind"], kl_ratio=full["kl_ratio"],
                     competent=bool(full["pass"]))
            mine = {r["probe_id"]: r for r in rows if r["line"] == CC.AUC_LINE}
            eq_recs = recs[: RC.SMOKE["equiv_n"]] if a.smoke else PC.subset(recs, RC.EQUIV_N // len(PC.QUOTA))
            e["equivalence"] = SC.equivalence(model, tok, eq_recs, a.seed, device, out / "equiv_si2.jsonl", mine)
        comp[f] = e
        persisted += [{"file": f, **{k: r[k] for k in ("probe_id", "line", "L_first", "mass_first")}}
                      for r in CC.persist_rows(rows)]
        del L, rows
    tmp = out / "scores_neU.jsonl.tmp"
    with open(tmp, "w") as fh:
        for r in persisted:
            fh.write(json.dumps(r) + "\n")
    os.replace(tmp, out / "scores_neU.jsonl")
    comp["scored_from_reloaded_bf16_adapter"] = bool(meta.get("scored_from_reloaded_bf16_adapter"))
    comp["adapter_sha256"] = B.file_sha(out / "adapter_final" / "adapter_model.safetensors")
    tmpc = out / "competence.json.tmp"
    json.dump(comp, open(tmpc, "w"), indent=1)
    os.replace(tmpc, out / "competence.json")
    meta.update(end=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_sec=round(time.time() - t0, 1),
                score_sec=round(time.time() - t_score, 1), inputs={"probe_sha": cfg["probe_sha"],
                                                                    "data_sha": tm["data_sha"]})
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
