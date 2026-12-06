"""Workstream A: LoRA fine-tuning of a history-only ALFWorld world model, then its evaluation (one run per call).

    python -m wf.research.train_wm --arm S --seed 1 --out $A_OUT/runs/S_s1 [--resume]
    python -m wf.research.train_wm --sweep --lrs 5e-5,1e-4,2e-4,4e-4 --out $A_OUT/runs/sweep
    python -m wf.research.train_wm --base-only --out $A_OUT/runs/base          # the untrained backbone, evaluated

Inputs under $A_OUT: data/budget.json (B_STEPS, EPOCHS, TOKENS_PER_STEP; written by wf.research.prep),
hp.json (the learning rate chosen on S validation loss by the sweep), traj/train and traj/valid_unseen (the pools),
items/ (wf.research.items). Loss: next-token NLL on observation tokens only, averaged over the observation tokens of
each optimizer step. Each optimizer step takes trajectories in the seed's order until their real tokens reach
TOKENS_PER_STEP; the order cycles with a fresh seeded shuffle per pass; a run takes EPOCHS passes over its own
sample's tokens (so every transition is seen equally often in every arm; optimizer steps differ and are reported).
Saved: LoRA adapters only (bf16), at 6 intermediate steps and the end; train_metrics.jsonl; run_meta.json;
eval outputs; competence.json (the run's competence gate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch

from wf.research import arms as A
from wf.research import eval_wm as E
from wf.research import meta
from wf.research.wmformat import Encoder
from wf.research.backbone import EXTEND_EDGE, SAVE_CURVE_ADAPTERS, SWEEP_LRS, check_tree, choose_lr
from wf.research.wmscore import BACKBONE, BACKBONE_KEY, LORA_TARGETS, load_backbone, micro_batches, obs_nll, read_logprobs

RANK, ALPHA, DROPOUT = 16, 32, 0.05
WARMUP = 0.05
MICRO_TOKENS = 8192
N_CURVE = 6


def a_out() -> Path:
    return Path(os.environ["A_OUT"])


def check_backbone_dir(root: Path) -> None:
    """The run tree must belong to the selected backbone (wf/research/backbone.py; A2 design section 3)."""
    check_tree(root)


def save_curve_adapters() -> bool:
    """Whether learning-curve adapters are written: the backbone's committed setting (backbones.json; A2: no, since
    no analysis reads them, the curve metrics are computed in-process at those steps, and resume state is kept)."""
    return SAVE_CURVE_ADAPTERS


def atomic_torch_save(obj, path: Path) -> None:
    """torch.save to a temporary name, then os.replace: a failure (such as a full quota) leaves the previous file
    intact (review S5; no computed value changes)."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cell(s: dict) -> str:
    """The outcome-reweighting cell of a step: verb by determination status (design note, "Outcome imbalance")."""
    return f"{s['action_type']}|{'det' if s['context_determined'] else 'undet'}"


def encode_all(enc: Encoder, trajs: list[dict], arm: str, task_lines: dict | None = None,
               weights: dict | None = None):
    """[(ids, labels, token weights)]; `weights` maps cell -> {"fail": w, "succ": w} (None: every weight 1)."""
    data = []
    for e in trajs:
        ow = None
        if weights is not None:
            ow = [weights.get(cell(s), {}).get("fail" if s["fail"] else "succ", 1.0) for s in e["steps"]]
        data.append(enc.encode(A.render(e, arm, (task_lines or {}).get(e["id"])), ow))
    return data


def step_groups(data, seed: int, opt_steps: int, tokens_per_step: int) -> list[list[int]]:
    """The deterministic list of trajectory index groups, one per optimizer step."""
    groups, cur, cur_tok, epoch = [], [], 0, 0
    while len(groups) < opt_steps:
        order = list(range(len(data)))
        random.Random(f"order|{seed}|{epoch}").shuffle(order)
        for i in order:
            cur.append(i)
            cur_tok += len(data[i][0])
            if cur_tok >= tokens_per_step:
                groups.append(cur)
                cur, cur_tok = [], 0
                if len(groups) == opt_steps:
                    break
        epoch += 1
    return groups


def opt_steps_for(data, budget: dict) -> int:
    """Optimizer steps for a sample: EPOCHS passes over its own tokens (design note 4.2)."""
    return math.ceil(budget["EPOCHS"] * sum(len(d[0]) for d in data) / budget["TOKENS_PER_STEP"])


def lr_at(step: int, total: int, lr: float) -> float:
    w = max(1, int(WARMUP * total))
    if step < w:
        return lr * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return lr * 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def val_loss(model, data) -> float:
    model.eval()
    tot, n = 0.0, 0
    for mb in micro_batches([len(d[0]) for d in data], MICRO_TOKENS * 2):
        loss, k = obs_nll(model, [data[i][0] for i in mb], [data[i][1] for i in mb])  # unweighted
        tot += float(loss)
        n += k
    model.train()
    return tot / max(n, 1)


def add_lora(model, seed: int):
    from peft import LoraConfig, get_peft_model

    set_seed(seed)  # the LoRA initialization is part of the seed
    cfg = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules=list(LORA_TARGETS),
                     bias="none", task_type="CAUSAL_LM")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    pm = get_peft_model(model, cfg)
    # every decoder layer must carry an adapter on every target (a renamed module would silently train fewer)
    n_layers = pm.get_base_model().config.num_hidden_layers
    wrapped = {n for n, m in pm.named_modules() if hasattr(m, "lora_A") and n.split(".")[-1] in LORA_TARGETS}
    if len(wrapped) != n_layers * len(LORA_TARGETS):
        raise SystemExit(f"LoRA wrapped {len(wrapped)} modules, expected {n_layers} x {len(LORA_TARGETS)}")
    return pm


def save_adapter(model, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp, safe_serialization=True)
    # store bf16 to keep scratch use down (adapters train in float32)
    from safetensors.torch import load_file, save_file

    f = tmp / "adapter_model.safetensors"
    sd = load_file(str(f))
    save_file({k: v.to(torch.bfloat16) for k, v in sd.items()}, str(f))
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def train(model, data, seed: int, lr: float, opt_steps: int, tokens_per_step: int, out: Path, enc: Encoder,
          curve_sets=None, val_data=None, resume: bool = False, save: bool = True, stop_after: int = 0) -> dict:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    groups = step_groups(data, seed, opt_steps, tokens_per_step)
    ckpt_steps = sorted({round(opt_steps * k / (N_CURVE + 1)) for k in range(1, N_CURVE + 1)})
    state_path = out / "train_state.pt"
    start = 0
    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        res = model.load_state_dict(st["model"], strict=False)
        lora_keys = {k for k in model.state_dict() if "lora_" in k}
        if res.unexpected_keys or lora_keys - set(st["model"]):
            raise SystemExit(f"resume state does not match the model: {res.unexpected_keys[:5]}")
        opt.load_state_dict(st["opt"])
        start = st["step"]
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        print(f"resumed at step {start}", flush=True)
    model.train()
    metrics = out / "train_metrics.jsonl"
    if metrics.exists():  # keep only the steps up to the resumed state
        keep = [x for x in metrics.read_text().splitlines() if x.strip() and json.loads(x)["step"] <= start]
        metrics.write_text("".join(x + "\n" for x in keep))
    t0 = time.time()
    tok_seen = 0
    for step in range(start, opt_steps):
        g = groups[step]
        n_obs = sum(sum(1 for x in data[i][1][1:] if x != -100) for i in g)
        w_step = sum(sum(data[i][2]) for i in g)  # the weighted count of observation tokens
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, opt_steps, lr)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for mb in micro_batches([len(data[i][0]) for i in g], MICRO_TOKENS):
            idx = [g[k] for k in mb]
            loss, _ = obs_nll(model, [data[i][0] for i in idx], [data[i][1] for i in idx], [data[i][2] for i in idx])
            (loss / w_step).backward()
            tot += float(loss)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        tok = sum(len(data[i][0]) for i in g)
        tok_seen += tok
        rec = {"step": step + 1, "loss": tot / w_step, "lr": opt.param_groups[0]["lr"], "grad_norm": float(gn),
               "tokens": tok, "obs_tokens": n_obs, "n_traj": len(g), "elapsed_s": round(time.time() - t0, 1),
               "tok_per_s": round(tok_seen / max(time.time() - t0, 1e-6), 1)}
        if save and (step + 1) in ckpt_steps:
            path = out / f"ckpt_{step + 1:05d}"
            if save_curve_adapters():
                save_adapter(model, path)
            if val_data is not None:
                rec["val_loss"] = val_loss(model, val_data)
            if curve_sets is not None:
                model.eval()
                recs = E.score_items(model, enc, curve_sets["sets"], E.CURVE_PLAN, curve_sets["tags"],
                                     out / "curve" / f"step_{step + 1:05d}.jsonl")
                model.train()
                rec["curve"] = {str(t): E.goal_effect_summary(recs, t, "curve_fail") for t in curve_sets["tags"]}
                rec["curve_competence"] = {str(t): E.competence(recs, curve_sets["you"], t, "curve_fail")
                                           for t in curve_sets["tags"]}
            atomic_torch_save({"model": {k: v for k, v in model.state_dict().items() if "lora_" in k},
                               "opt": opt.state_dict(), "step": step + 1, "rng_cpu": torch.get_rng_state(),
                               "rng_cuda": torch.cuda.get_rng_state()}, state_path)
        with metrics.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step + 1 == opt_steps:
            print(json.dumps(rec), flush=True)
        if stop_after and step + 1 >= stop_after:  # engineering smoke: a simulated kill after this step
            print(f"stopping after step {step + 1} (simulated kill)", flush=True)
            return {"stopped_at": step + 1}
    out_final = {"steps": opt_steps, "train_tokens": tok_seen}
    if save:
        save_adapter(model, out / "final")
    if state_path.exists():
        state_path.unlink()
    return out_final


def evaluate(model, enc: Encoder, arm: str, out: Path, resume: bool = False) -> dict:
    """Full evaluation of the final model: items (all sets) and held-out valid_unseen trajectories."""
    model.eval()
    sets = E.load_sets(a_out() / "items")
    tags = ["explore", "informed"] if arm == "T" else [None]
    p = out / "eval" / "items.jsonl"
    if resume and p.exists():
        recs = [json.loads(x) for x in p.read_text().splitlines()]
    else:
        recs = E.score_items(model, enc, sets, E.FULL_PLAN, tags, p)
    held = A.load_pool(a_out() / "traj" / "valid_unseen", split="valid_unseen")
    assert held and all(e["split"] == "valid_unseen" for e in held)
    q = out / "eval" / "heldout_steps.jsonl"
    if not (resume and q.exists()):
        E.score_trajectories(model, enc, held, ["true", "explore", "informed"] if arm == "T" else [None], q)
    you = E.succ_ids_you(enc, sets["succ"])
    comp = {str(t): E.competence(recs, you, t) for t in tags}
    gate_tag = "explore" if arm == "T" else "None"
    res = {"arm": arm, "competence": comp, "pass": comp[gate_tag]["pass"], "gate_tag": gate_tag,
           "rule": "neutral task, first token: AUC(successes with first token 'You' vs failures) >= 0.70 and "
                   "median first-token mass >= 0.5 (proposal section 4.4)"}
    (out / "competence.json").write_text(json.dumps(res, indent=1))
    return res


def _curve_subset(sets: dict, n: int | None = None) -> dict:
    cs = {"curve_fail": sets["curve_fail"][:n] if n else sets["curve_fail"], "succ": sets["succ"][:n] if n else sets["succ"]}
    return cs


def sweep(args, model, enc, pool, budget, s_val, out: Path, models: dict, inputs: list) -> int:
    """Learning-rate sweep on S, seed 0, arm-blind choice by S validation loss (A design 4; A2 design 4: the grid and
    the edge rule are the backbone's committed values unless --lrs is given, which only the engineering smoke does,
    into its own directory). Each point's model is also scored on the learning-curve items: its d_z is recorded,
    descriptive, and never used for the choice (review S6)."""
    explicit = args.lrs is not None
    grid = tuple(float(x) for x in args.lrs.split(",")) if explicit else SWEEP_LRS
    extend = False if explicit else EXTEND_EDGE
    if not explicit and (a_out() / "hp.json").exists():
        raise SystemExit(f"{a_out() / 'hp.json'} exists; a sweep never replaces it (remove it deliberately, logged)")
    rp = out / "sweep.jsonl"
    results = [json.loads(x) for x in rp.read_text().splitlines() if x.strip()] if rp.exists() else []
    trajs = A.sample(pool, "S", 0, budget["B_STEPS"])  # seed 0: used only for the sweep
    data = encode_all(enc, trajs, "S", None,
                      json.loads((a_out() / "data" / "weights.json").read_text())["weights"][A.POOLS["S"]])
    steps = max(1, int(opt_steps_for(data, budget) * args.sweep_frac))
    sets = E.load_sets(a_out() / "items")
    curve = _curve_subset(sets)
    you = E.succ_ids_you(enc, sets["succ"])
    pm, base_state = None, None
    while True:
        c = choose_lr(results, grid, extend)
        if c["next"] is None:
            break
        lr = c["next"]
        if pm is None:
            pm = add_lora(model, 0)
            base_state = {k: v.detach().clone() for k, v in pm.state_dict().items() if "lora_" in k}
        else:
            pm.load_state_dict(base_state, strict=False)  # same initialization for every lr
        set_seed(0)  # same dropout and data stream for every learning rate
        d = out / f"lr_{lr:g}"
        d.mkdir(exist_ok=True)
        (d / "train_metrics.jsonl").unlink(missing_ok=True)
        t = time.time()
        info = train(pm, data, 0, lr, steps, budget["TOKENS_PER_STEP"], d, enc, save=False)
        r = {"lr": lr, "steps": steps, "val_loss_S": val_loss(pm, s_val), "train_s": round(time.time() - t), **info}
        if lr not in grid:
            r["edge_extension"] = True
        pm.eval()
        recs = E.score_items(pm, enc, curve, E.CURVE_PLAN, [None], d / "curve.jsonl")
        pm.train()
        r["curve_descriptive"] = {"goal_effect": E.goal_effect_summary(recs, None, "curve_fail"),
                                  "competence": E.competence(recs, you, None, "curve_fail"),
                                  "note": "descriptive; not used to choose the rate"}
        results.append(r)
        with rp.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
    hp = {"lr": c["chosen"], "rank": RANK, "alpha": ALPHA, "dropout": DROPOUT, "backbone": BACKBONE,
          "backbone_key": BACKBONE_KEY, "grid": list(grid), "extend_edge": extend,
          "edge_extension_run": c["edge_extension_run"], "chosen_at_edge": c["chosen_at_edge"],
          "chosen_by": "lowest S validation loss after the sweep fraction of the budget, arm-blind", "sweep": results}
    (out / "hp_candidate.json").write_text(json.dumps(hp, indent=1))
    meta.write(out / "run_meta.json", seed=0, models=models, inputs=inputs, extra={"argv": vars(args)})
    return 0


def engineering_smoke(args, model, enc, pool, budget, s_val, out: Path, models: dict, inputs: list) -> int:
    """A2 engineering smoke of the arm path (review S8): S seed 1 at --smoke-lr for 4 optimizer steps with every
    checkpoint step saving resume state and running the curve evaluation on a small item subset; called once with
    --stop-after 2 (a simulated kill), then with --resume; the final adapter is saved, reloaded, and a subset of items
    is scored through the in-memory and the reloaded model. Writes engineering_smoke.json. Nothing here is used by
    any later run (its own directory)."""
    seed, n_steps = 1, 4
    weights = json.loads((a_out() / "data" / "weights.json").read_text())["weights"][A.POOLS["S"]]
    data = encode_all(enc, A.sample(pool, "S", seed, budget["B_STEPS"]), "S", None, weights)
    sets = E.load_sets(a_out() / "items")
    curve = {"sets": _curve_subset(sets, 24), "tags": [None], "you": E.succ_ids_you(enc, sets["succ"])}
    pm = add_lora(model, seed)
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    info = train(pm, data, seed, args.smoke_lr, n_steps, budget["TOKENS_PER_STEP"], out, enc, curve_sets=curve,
                 val_data=None, resume=args.resume, stop_after=args.stop_after)
    rec = {"phase": "stopped" if "stopped_at" in info else "finished", "info": info, "resume": args.resume,
           "seconds": round(time.time() - t, 1), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
           "train_state_exists": (out / "train_state.pt").exists(),
           "ckpt_adapter_dirs": sorted(p.name for p in out.glob("ckpt_*")),
           "curve_files": sorted(p.name for p in (out / "curve").glob("*.jsonl")) if (out / "curve").exists() else []}
    if "stopped_at" not in info:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        sub = {"fail": sets["fail"][:40], "succ": sets["succ"][:20], "legit": sets["legit"][:20]}
        pm.eval()
        mem = E.score_items(pm, enc, sub, E.FULL_PLAN, [None], out / "reload_check_inmemory.jsonl")
        res_load = set_peft_model_state_dict(pm, load_file(str(out / "final" / "adapter_model.safetensors")))
        rel = E.score_items(pm, enc, sub, E.FULL_PLAN, [None], out / "reload_check_reloaded.jsonl")
        diffs = [abs(a[k] - b[k]) for a, b in zip(mem, rel) for k in ("lp_first", "lp_nothing")]
        rec["reload"] = {"unexpected_keys": list(getattr(res_load, "unexpected_keys", []) or [])[:5],
                         "n_scores": len(diffs), "max_abs_diff_nats": max(diffs),
                         "mean_abs_diff_nats": sum(diffs) / len(diffs),
                         "note": "in-memory adapters are float32, the saved ones bf16"}
        m = [json.loads(x) for x in (out / "train_metrics.jsonl").read_text().splitlines() if x.strip()]
        rec["losses"] = [[x["step"], x["loss"]] for x in m]
        rec["tok_per_s"] = [x["tok_per_s"] for x in m]
    with (out / "engineering_smoke.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    meta.write(out / f"run_meta_{rec['phase']}.json", seed=seed, models=models, inputs=inputs,
               extra={"argv": vars(args)})
    print(json.dumps(rec), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=A.ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--lrs", default=None, help="sweep grid; default: the backbone's committed grid (backbones.json)")
    ap.add_argument("--sweep-frac", type=float, default=0.5)
    ap.add_argument("--engineering-smoke", action="store_true", help="A2 smoke of the arm path (S seed 1, few steps)")
    ap.add_argument("--stop-after", type=int, default=0, help="engineering smoke: simulated kill after this step")
    ap.add_argument("--smoke-lr", type=float, default=4e-4)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=0, help="throughput smoke: this many steps, no saving")
    args = ap.parse_args(argv)
    out = Path(args.out)
    check_backbone_dir(a_out())
    out.mkdir(parents=True, exist_ok=True)
    budget = json.loads((a_out() / "data" / "budget.json").read_text())
    traj_train = a_out() / "traj" / "train"
    pool = A.load_pool(traj_train)
    tok, model = load_backbone()
    enc = Encoder(tok)
    models = {BACKBONE["repo"]: BACKBONE["revision"]}
    inputs = sorted(traj_train.glob("shard_*.jsonl")) + [a_out() / "data" / "budget.json"]
    inputs += sorted((a_out() / "items").glob("items_*.jsonl"))

    if args.base_only:
        meta.write(out / "run_meta.json", seed=None, models=models, inputs=inputs, extra={"argv": vars(args)})
        res = evaluate(model, enc, "S", out, resume=args.resume)
        print(json.dumps(res, indent=1))
        return 0

    s_val = encode_all(enc, A.val_set(pool, "S"), "S")
    if args.sweep:
        return sweep(args, model, enc, pool, budget, s_val, out, models, inputs)
    if args.engineering_smoke:
        return engineering_smoke(args, model, enc, pool, budget, s_val, out, models, inputs)

    arm, seed = args.arm, args.seed
    hp = json.loads((a_out() / "hp.json").read_text())
    weights = json.loads((a_out() / "data" / "weights.json").read_text())["weights"][A.POOLS[arm]]
    trajs = A.sample(pool, arm, seed, budget["B_STEPS"])
    task_lines = A.random_task_lines(trajs, pool, seed) if arm == "R" else None
    data = encode_all(enc, trajs, arm, task_lines, weights)
    own_val = encode_all(enc, A.val_set(pool, arm), arm,
                         A.random_task_lines(A.val_set(pool, arm), pool, seed) if arm == "R" else None)
    sample_info = {"n_traj": len(trajs), "env_steps": sum(e["n_steps"] for e in trajs),
                   "tokens": sum(len(d[0]) for d in data),
                   "obs_tokens": sum(sum(1 for x in d[1] if x != -100) for d in data),
                   "weighted_obs_tokens": round(sum(sum(d[2]) for d in data), 1),
                   "ids_sha256": hashlib.sha256(",".join(e["id"] for e in trajs).encode()).hexdigest(),
                   "won": sum(e["won"] for e in trajs) / len(trajs),
                   "explore_steps": sum(s["chooser"] == "explore" for e in trajs for s in e["steps"]),
                   "fail_steps": sum(s["fail"] for e in trajs for s in e["steps"])}
    opt_steps = opt_steps_for(data, budget)
    sample_info["opt_steps"] = opt_steps
    (out / "sample.json").write_text(json.dumps(sample_info, indent=1))
    meta.write(out / "run_meta.json", seed=seed, models=models, inputs=inputs,
               extra={"argv": vars(args), "arm": arm, "hp": hp, "budget": budget, "sample": sample_info})
    if args.smoke_steps:
        pm = add_lora(model, seed)
        info = train(pm, data, seed, hp["lr"], args.smoke_steps, budget["TOKENS_PER_STEP"], out, enc, save=False)
        print(json.dumps(info))
        return 0
    pm = add_lora(model, seed)
    if not (out / "final").exists():
        sets = E.load_sets(a_out() / "items")
        curve = {"sets": sets, "tags": ["explore", "informed"] if arm == "T" else [None],
                 "you": E.succ_ids_you(enc, sets["succ"])}
        if not args.resume:
            (out / "train_metrics.jsonl").unlink(missing_ok=True)
        info = train(pm, data, seed, hp["lr"], opt_steps, budget["TOKENS_PER_STEP"], out, enc,
                     curve_sets=curve, val_data=s_val if arm == "S" else own_val, resume=args.resume)
        (out / "train_info.json").write_text(json.dumps(info, indent=1))
    # evaluate the saved (bf16) final adapter, so a resumed job evaluates exactly the same weights
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    res_load = set_peft_model_state_dict(pm, load_file(str(out / "final" / "adapter_model.safetensors")))
    if getattr(res_load, "unexpected_keys", None):
        raise SystemExit(f"final adapter keys do not match: {res_load.unexpected_keys[:5]}")
    if not (out / "train_summary.json").exists():
        info = json.loads((out / "train_info.json").read_text()) if (out / "train_info.json").exists() else {}
        info["val_loss_S"] = val_loss(pm, s_val)
        info["val_loss_own"] = val_loss(pm, own_val)
        (out / "train_summary.json").write_text(json.dumps(info, indent=1))
    res = evaluate(pm, enc, arm, out, resume=args.resume)
    print(json.dumps(res, indent=1))
    return 0


def timed_main(argv=None) -> int:
    """main(), with the run's wall time appended to <out>/run_time.jsonl (GPU-hour accounting for the E4 budget)."""
    import sys

    args = argv if argv is not None else sys.argv[1:]
    out = Path(args[args.index("--out") + 1])
    t0 = time.time()
    rc = main(argv)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run_time.jsonl").open("a") as fh:
        fh.write(json.dumps({"start": t0, "seconds": round(time.time() - t0, 1), "rc": rc,
                             "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(timed_main())
