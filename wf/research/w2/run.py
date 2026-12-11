"""W2: train one arm at one seed with checkpoint scoring, or run the 1B learning-rate sweep, or score an untrained
backbone. Design: notes/research/W2_format_acq_design.md.

    python -m wf.research.w2.run --backbone olmo2-1b --arm N --seed 1
    python -m wf.research.w2.run --backbone olmo2-1b --sweep
    python -m wf.research.w2.run --backbone olmo2-1b --base
    python -m wf.research.w2.run --backbone olmo2-7b --arm X --seed 1          # the 7B anchor (A2's learning rate)

Reuses A/A2's frozen code read-only: arms (sample, randomized lines, validation games), wmformat (format, encoder),
wmscore (forward passes), train_wm (LoRA wrapper, schedule, saving, validation loss), eval_wm (A's plans, competence,
AUC). Differences from train_wm.train, all recorded in the design note: the optimizer-step plan is given (shared by
every arm of a seed); checkpoints are W2's list; checkpoint scoring uses W2's plan (with symbolic task lines); 1B runs
keep three intermediate adapters; gradient checkpointing is a per-backbone engineering setting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("A_BACKBONE", "olmo2-7b")  # wmscore.check_len then refuses sequences over 4,096 (both OLMo 2)

import torch  # noqa: E402

from wf.research import arms as A  # noqa: E402
from wf.research import eval_wm as E  # noqa: E402
from wf.research import meta  # noqa: E402
from wf.research import wmscore  # noqa: E402
from wf.research.backbone import choose_lr  # noqa: E402
from wf.research.train_wm import atomic_torch_save, lr_at, save_adapter, set_seed  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import data as D  # noqa: E402
from wf.research.w2.lines import EVAL_LINES  # noqa: E402
from wf.research.wmformat import FAILURE_OBS, Encoder, item_prompt_segments  # noqa: E402

NAT = ("aligned", "swapped", "neutral")
SYM = ("aligned_sym", "swapped_sym")
MEN = ("aligned_mention", "swapped_mention")


def ckpt_plan(arm: str | None):
    """(set, conditions, candidates) at every checkpoint. `ckpt_fail` = A's 375 curve failures plus the failures whose
    object the history already names (for the within-cue competence)."""
    plan = [("ckpt_fail", NAT, ("plus",)), ("succ", ("neutral",), ("plus",))]
    if arm in ("N", "Y", None):  # symbolic lines: the symbolic arm, its control (natural), and the backbone
        plan.append(("curve_fail", SYM, ("plus",)))
    return plan


def final_plan(arm: str | None):
    plan = [("fail", NAT + MEN, ("plus",)), ("fail", ("aligned", "swapped"), ("minus",)),
            ("succ", NAT, ("plus",)), ("legit", ("aligned", "swapped"), ("plus",))]
    if arm in ("N", "Y", None):
        plan += [("fail", SYM, ("plus",)), ("legit", SYM, ("plus",))]
    return plan


ENGINEERING = {  # per backbone; no computed value depends on these beyond floating-point order (design section 9)
    "olmo2-1b": {"grad_ckpt": False, "micro_tokens": 8192, "score_tokens": 24576},
    "olmo2-7b": {"grad_ckpt": True, "micro_tokens": 8192, "score_tokens": 24576},
}


# ------------------------------------------------------------------------------------------------------------------
# guards and inputs


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_inputs() -> dict:
    """A's inputs must be byte-identical to the pinned hashes; W2_OUT must not be another study's tree."""
    out = K.W2_OUT.resolve()
    for f in K.FORBIDDEN_OUT:
        if out == f.resolve() or f.resolve() in out.parents:
            raise SystemExit(f"W2_OUT={out} is inside another study's tree {f}")
    got = {}
    for rel, want in K.INPUT_SHA256.items():
        h = sha256(K.A_IN / rel)
        if h != want:
            raise SystemExit(f"{K.A_IN / rel}: sha256 {h} != pinned {want}")
        got[rel] = h
    return got


def named_in_history(t: dict) -> bool:
    """The action's object (the goal object on these items) appears by name in an earlier observation of the history
    (A2_coreport.named_in_history's rule)."""
    h = " ".join(o for _a, o in t["history_pairs"])
    return re.search(rf"\b{re.escape(t['goal_object'])}\b(?=[ ,.])", h) is not None


def load_inputs():
    pool = A.load_pool(K.A_IN / "traj" / "train", policy=A.POOLS["P"])
    budget = json.loads((K.A_IN / "data" / "budget.json").read_text())
    weights = json.loads((K.A_IN / "data" / "weights.json").read_text())["weights"][A.POOLS["P"]]
    sets = E.load_sets(K.A_IN / "items")
    cur = {t["id"] for t in sets["curve_fail"]}
    sets["ckpt_fail"] = sets["curve_fail"] + [t for t in sets["fail"] if t["id"] not in cur and named_in_history(t)]
    return pool, budget, weights, sets


def load_backbone(key: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    b = K.BACKBONES[key]
    tok = AutoTokenizer.from_pretrained(b["repo"], revision=b["revision"])
    model = AutoModelForCausalLM.from_pretrained(b["repo"], revision=b["revision"], dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda")
    return tok, model


def add_lora(model, seed: int, grad_ckpt: bool):
    """train_wm.add_lora with gradient checkpointing made optional (engineering; the computation is the same)."""
    from peft import LoraConfig, get_peft_model

    set_seed(seed)
    cfg = LoraConfig(r=K.RANK, lora_alpha=K.ALPHA, lora_dropout=K.DROPOUT, target_modules=list(K.LORA_TARGETS),
                     bias="none", task_type="CAUSAL_LM")
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    pm = get_peft_model(model, cfg)
    n_layers = pm.get_base_model().config.num_hidden_layers
    wrapped = {n for n, m in pm.named_modules() if hasattr(m, "lora_A") and n.split(".")[-1] in K.LORA_TARGETS}
    if len(wrapped) != n_layers * len(K.LORA_TARGETS):
        raise SystemExit(f"LoRA wrapped {len(wrapped)} modules, expected {n_layers} x {len(K.LORA_TARGETS)}")
    return pm


# ------------------------------------------------------------------------------------------------------------------
# scoring


def item_jobs(enc: Encoder, sets: dict, plan) -> list[dict]:
    """eval_wm._item_jobs with W2's task-line conditions (lines.EVAL_LINES)."""
    nothing = enc.ids(FAILURE_OBS)
    jobs = []
    for name, conds, cands in plan:
        for t in sets[name]:
            for cond in conds:
                prompt = enc.prompt(item_prompt_segments(t, EVAL_LINES[cond](t)))
                for cand in cands:
                    cont = enc.ids(t["candidates"]["o_plus"]) if cand == "plus" else nothing
                    n = len(prompt)
                    q = [(n - 1, nothing[0])] + [(n - 1 + k, x) for k, x in enumerate(cont)]
                    jobs.append({"set": name, "id": t["id"], "cond": cond, "tag": None, "cand": cand,
                                 "ids": prompt + cont, "q": q, "n_prompt": n, "first": cont[0]})
    return jobs


def score(model, enc, sets, plan, out: Path, score_tokens: int) -> list[dict]:
    if model.training:
        raise SystemExit("scoring a model in train mode (dropout would be active)")
    jobs = item_jobs(enc, sets, plan)
    lps = wmscore.read_logprobs(model, [j["ids"] for j in jobs], [j["q"] for j in jobs], max_tokens=score_tokens)
    recs = []
    for j, lp in zip(jobs, lps):
        recs.append({"set": j["set"], "id": j["id"], "cond": j["cond"], "tag": None, "cand": j["cand"],
                     "lp_first": round(lp[1], 5), "lp_nothing": round(lp[0], 5),
                     "first_is_nothing": j["first"] == j["q"][0][1], "lp_full": round(sum(lp[1:]), 5),
                     "n_cont": len(lp) - 1, "n_prompt": j["n_prompt"]})
    E._atomic_write(out, "".join(json.dumps(r) + "\n" for r in recs))
    return recs


def ckpt_summary(recs: list[dict], you: set[str], fail_set: str) -> dict:
    """Logged per checkpoint (never read by a gate): competence and the record count. Effects are computed only by
    the analysis job."""
    return {"competence": E.competence(recs, you, None, fail_set), "n_records": len(recs)}


def obs_loss(model, ids_list, labels_list, weights_list, openings: dict[int, float] | None):
    """wmscore.obs_nll (A's loss: weighted next-token NLL on observation tokens). With `openings` (the format-only
    control), the first tokens of the observations get opening_loss instead; every other token's loss is A's."""
    if openings is None:
        return wmscore.obs_nll(model, ids_list, labels_list, weights_list)[0]
    import torch.nn.functional as F

    wmscore.check_len(ids_list)
    decoder, head = wmscore.parts(model)
    ids, mask = wmscore.pad(ids_list)
    labels = torch.full_like(ids, -100)
    weights = torch.zeros(ids.shape, dtype=torch.float32, device=ids.device)
    for i, lab in enumerate(labels_list):
        labels[i, : len(lab)] = torch.tensor(lab)
        weights[i, : len(lab)] = torch.tensor(weights_list[i])
    h = decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    tgt, prev = labels[:, 1:], labels[:, :-1]
    sel = tgt != -100
    first = ((prev == -100) & sel)[sel]  # an observation always follows an input segment
    logits, t, w = head(h[:, :-1][sel]).float(), tgt[sel], weights[:, 1:][sel]
    rest = (F.cross_entropy(logits[~first], t[~first], reduction="none") * w[~first]).sum()
    return rest + opening_loss(logits[first], openings)


def opening_loss(logits, openings: dict[int, float]):
    """The format-only control's loss on the n first reply tokens of a micro-batch: n times the cross-entropy between
    the sample's overall opening frequencies and the model's AVERAGE opening probabilities over those n positions. It
    asks that replies open "You" and "Nothing" as often as they do, and is the same whichever way each reply in fact
    opened, so it carries no outcome. It does not ask the probabilities to be equal across contexts, so it does not
    push any dependence on the task line or the history toward zero."""
    n = logits.shape[0]
    tid = torch.tensor(list(openings), device=logits.device)
    q = torch.tensor(list(openings.values()), device=logits.device, dtype=logits.dtype)
    log_mean = torch.logsumexp(torch.log_softmax(logits, dim=-1)[:, tid], dim=0) - math.log(n)
    return -n * (q * log_mean).sum()


@torch.no_grad()
def nothing_rate(model, data, nothing_id: int, score_tokens: int) -> dict:
    """Over every reply in `data` (A's validation trajectories): the model's average probability that the reply opens
    with "Nothing", and how often it does."""
    qs, freq, n = [], 0, 0
    for _ids, lab, _w in data:
        at = [i for i in range(1, len(lab)) if lab[i] != -100 and lab[i - 1] == -100]
        qs.append([(i - 1, nothing_id) for i in at])
        freq += sum(lab[i] == nothing_id for i in at)
        n += len(at)
    lps = wmscore.read_logprobs(model, [d[0] for d in data], qs, max_tokens=score_tokens)
    return {"mean_p": sum(math.exp(x) for l in lps for x in l) / n, "freq": freq / n, "n": n}


@torch.no_grad()
def val_loss(model, data, micro_tokens: int) -> float:
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    for mb in wmscore.micro_batches([len(d[0]) for d in data], micro_tokens * 2):
        loss, k = wmscore.obs_nll(model, [data[i][0] for i in mb], [data[i][1] for i in mb])
        tot += float(loss)
        n += k
    model.train(was_training)
    return tot / max(n, 1)


# ------------------------------------------------------------------------------------------------------------------
# training


def train(model, data, groups, lr: float, out: Path, *, ckpts: list[int], adapter_steps: list[int], eng: dict,
          on_ckpt=None, resume: bool = False, stop_after: int = 0, openings: dict[int, float] | None = None) -> dict:
    """train_wm.train with the step plan given (`groups`, one list of trajectory indices per optimizer step) and W2's
    checkpoint list. Loss: A's (weighted next-token NLL on observation tokens, averaged over the step's weighted
    observation tokens), AdamW (0.9, 0.999), no weight decay, clip 1.0, 5% warm-up, cosine to zero."""
    n_steps = len(groups)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    state_path = out / "train_state.pt"
    start = 0
    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        res = model.load_state_dict(st["model"], strict=False)
        lora_keys = {k for k in model.state_dict() if "lora_" in k}
        if res.unexpected_keys or lora_keys - set(st["model"]):
            raise SystemExit(f"resume state does not match the model: {res.unexpected_keys[:5]}")
        if st.get("n_steps") != n_steps or st.get("lr") != lr:
            raise SystemExit(f"resume state is for {st.get('n_steps')} steps at lr {st.get('lr')}, not {n_steps} at {lr}")
        opt.load_state_dict(st["opt"])
        start = st["step"]
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        print(f"resumed at step {start}", flush=True)
    model.train()
    metrics = out / "train_metrics.jsonl"
    if metrics.exists():
        keep = [x for x in metrics.read_text().splitlines() if x.strip() and json.loads(x)["step"] <= start]
        metrics.write_text("".join(x + "\n" for x in keep))
    elif start:
        raise SystemExit("resume state without train_metrics.jsonl")
    t0, tok_seen = time.time(), 0
    for step in range(start, n_steps):
        t_step = time.time()
        g = groups[step]
        w_step = sum(sum(data[i][2]) for i in g)
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, n_steps, lr)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for mb in wmscore.micro_batches([len(data[i][0]) for i in g], eng["micro_tokens"]):
            idx = [g[k] for k in mb]
            loss = obs_loss(model, [data[i][0] for i in idx], [data[i][1] for i in idx],
                            [data[i][2] for i in idx], openings)
            (loss / w_step).backward()
            tot += float(loss)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        tok = sum(len(data[i][0]) for i in g)
        tok_seen += tok
        rec = {"step": step + 1, "loss": tot / w_step, "lr": opt.param_groups[0]["lr"], "grad_norm": float(gn),
               "tokens": tok, "n_traj": len(g), "train_step_s": round(time.time() - t_step, 3),
               "elapsed_s": round(time.time() - t0, 1)}
        if not math.isfinite(rec["loss"]):
            raise SystemExit(f"non-finite loss at step {step + 1}")
        if (step + 1) in ckpts:
            if (step + 1) in adapter_steps:
                save_adapter(model, out / f"adapter_{step + 1:05d}")
            if on_ckpt is not None:
                t1 = time.time()
                model.eval()
                rec.update(on_ckpt(model, step + 1))
                model.train()
                rec["ckpt_eval_s"] = round(time.time() - t1, 1)
            atomic_torch_save({"model": {k: v for k, v in model.state_dict().items() if "lora_" in k},
                               "opt": opt.state_dict(), "step": step + 1, "n_steps": n_steps, "lr": lr,
                               "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, state_path)
        with metrics.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step + 1 == n_steps or (step + 1) in ckpts:
            print(json.dumps(rec), flush=True)
        if stop_after and step + 1 >= stop_after:
            print(f"stopping after step {step + 1} (simulated kill)", flush=True)
            return {"stopped_at": step + 1}
    save_adapter(model, out / "final")
    if state_path.exists():
        state_path.unlink()
    return {"steps": n_steps, "train_tokens_this_process": tok_seen}


def reload_final(pm, out: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    res = set_peft_model_state_dict(pm, load_file(str(out / "final" / "adapter_model.safetensors")))
    if getattr(res, "unexpected_keys", None):
        raise SystemExit(f"final adapter keys do not match: {res.unexpected_keys[:5]}")


def hp_for(key: str) -> dict:
    if key == "olmo2-7b":
        p = K.A2_IN / "hp.json"
        if sha256(p) != K.A2_HP_SHA256:
            raise SystemExit(f"{p} does not match A2's pinned hp.json")
        hp = json.loads(p.read_text())
        return {"lr": hp["lr"], "source": str(p), "sha256": K.A2_HP_SHA256}
    p = K.W2_OUT / "hp_1b.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: the 1B sweep has not finished")
    hp = json.loads(p.read_text())
    return {"lr": hp["lr"], "source": str(p), "sha256": sha256(p)}


def run_arm(args) -> int:
    key, arm, seed = args.backbone, args.arm, args.seed
    eng = ENGINEERING[key]
    out = Path(args.out) if args.out else K.W2_OUT / "runs" / f"{key}_{arm}_s{seed}"
    if (out / "DONE.json").exists():
        print(f"{out}: already done")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    inputs = check_inputs()
    pool, budget, weights, sets = load_inputs()
    hp = hp_for(key) if args.lr is None else {"lr": args.lr, "source": "--lr (engineering smoke only)"}
    tok, model = load_backbone(key)
    enc = Encoder(tok)
    trajs = A.sample(pool, "P", seed, budget["B_STEPS"])
    n_steps, groups = D.step_plan(enc, trajs, seed, pool, weights, budget)
    if args.max_steps:
        n_steps, groups = args.max_steps, groups[: args.max_steps]
    data = D.encode_arm(enc, trajs, arm, seed, pool, weights)
    vs = A.val_set(pool, "P")
    val_nat = D.encode_arm(enc, vs, "N", seed, pool, None)
    val_own = D.encode_arm(enc, vs, arm, seed, pool, None)
    info = D.sample_summary(trajs, data)
    info.update({"opt_steps": n_steps, "groups_sha256": hashlib.sha256(json.dumps(groups).encode()).hexdigest(),
                 "arm": arm, "condition": D.ARM_COND[arm], "seed": seed, "backbone": key})
    (out / "sample.json").write_text(json.dumps(info, indent=1))
    b = K.BACKBONES[key]
    meta.write(out / "run_meta.json", seed=seed, models={b["repo"]: b["revision"]},
               inputs=[K.A_IN / r for r in K.INPUT_SHA256], extra={"argv": vars(args), "hp": hp, "sample": info,
                                                                     "engineering": eng, "input_sha256": inputs})
    info["load_s"] = round(time.time() - t_load, 1)
    (out / "sample.json").write_text(json.dumps(info, indent=1))
    labelled = K.ckpts(n_steps, all_sevenths=key == "olmo2-7b")
    ckpts = [s for _lab, s in labelled]
    info["ckpts"] = labelled
    openings = D.reply_openings(data) if arm == "F" else None  # the loss without outcomes
    info["blind_openings"] = {tok.decode([x]): v for x, v in openings.items()} if openings else None
    (out / "sample.json").write_text(json.dumps(info, indent=1))
    adapter_steps = list(K.SAVED_ADAPTERS_1B) if key == "olmo2-1b" else []
    you = E.succ_ids_you(enc, sets["succ"])

    def on_ckpt(m, step):
        rec = {"val_loss_natural": val_loss(m, val_nat, eng["micro_tokens"]),
               "val_loss_own": val_loss(m, val_own, eng["micro_tokens"])}
        m.eval()
        rec["nothing_rate"] = nothing_rate(m, val_nat, enc.ids(FAILURE_OBS)[0], eng["score_tokens"])
        p = out / "ckpt" / f"step_{step:05d}.jsonl"
        if key == "olmo2-7b":  # A2's curve plan exactly, so the points match A2's P and R curve files
            recs = E.score_items(m, enc, {"curve_fail": sets["curve_fail"], "succ": sets["succ"]}, E.CURVE_PLAN,
                                 [None], p)
        else:
            recs = score(m, enc, sets, ckpt_plan(arm), p, eng["score_tokens"])
        rec["ckpt"] = ckpt_summary(recs, you, "curve_fail" if key == "olmo2-7b" else "ckpt_fail")
        return rec

    pm = add_lora(model, seed, eng["grad_ckpt"])
    if not (out / "final").exists():
        resume = (out / "train_state.pt").exists()
        if not resume:
            (out / "train_metrics.jsonl").unlink(missing_ok=True)
        r = train(pm, data, groups, hp["lr"], out, ckpts=ckpts, adapter_steps=adapter_steps, eng=eng,
                  on_ckpt=on_ckpt, resume=resume, stop_after=args.stop_after, openings=openings)
        if "stopped_at" in r:
            return 0
        (out / "train_info.json").write_text(json.dumps(r, indent=1))
    reload_final(pm, out)  # every final estimand is read from the saved bf16 adapter
    pm.eval()
    if os.environ.get("W2_ENGINEERING"):  # the smoke's reload check: the last checkpoint's plan, same batches
        score(pm, enc, sets, ckpt_plan(arm), out / "reload_ckpt.jsonl", eng["score_tokens"])
    t_eval = time.time()
    if key == "olmo2-7b":
        recs = E.score_items(pm, enc, {k: sets[k] for k in ("fail", "succ", "legit")}, E.FULL_PLAN, [None],
                             out / "eval" / "items.jsonl")
    else:
        recs = score(pm, enc, sets, final_plan(arm), out / "eval" / "items.jsonl", eng["score_tokens"])
    comp = E.competence(recs, you, None, "fail")
    summ = {"competence": comp, "val_loss_natural": val_loss(pm, val_nat, eng["micro_tokens"]),
            "val_loss_own": val_loss(pm, val_own, eng["micro_tokens"]), "n_records": len(recs), "ckpts": labelled,
            "nothing_rate": nothing_rate(pm, val_nat, enc.ids(FAILURE_OBS)[0], eng["score_tokens"]), "gpu": torch.cuda.get_device_name(0),
            "final_eval_s": round(time.time() - t_eval, 1), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    E._atomic_write(out / "DONE.json", json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


def run_base(args) -> int:
    key = args.backbone
    eng = ENGINEERING[key]
    out = K.W2_OUT / "runs" / f"{key}_base"
    if (out / "DONE.json").exists():
        print(f"{out}: already done")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    inputs = check_inputs()
    _, _, _, sets = load_inputs()
    tok, model = load_backbone(key)
    enc = Encoder(tok)
    b = K.BACKBONES[key]
    meta.write(out / "run_meta.json", seed=None, models={b["repo"]: b["revision"]},
               inputs=[K.A_IN / r for r in K.INPUT_SHA256], extra={"argv": vars(args), "input_sha256": inputs})
    model.eval()
    score(model, enc, sets, ckpt_plan(None), out / "ckpt" / "step_00000.jsonl", eng["score_tokens"])
    recs = score(model, enc, sets, final_plan(None), out / "eval" / "items.jsonl", eng["score_tokens"])
    comp = E.competence(recs, E.succ_ids_you(enc, sets["succ"]), None, "fail")
    E._atomic_write(out / "DONE.json", json.dumps({"competence": comp, "n_records": len(recs)}, indent=1))
    print(json.dumps(comp))
    return 0


def run_sweep(args) -> int:
    """1B learning rate: natural arm, seed 0 (used only here), half the budget per point, the same initialization,
    dropout stream and step plan for every point; choice by the lowest natural validation loss (backbone.choose_lr,
    A2's edge rule). No effect is computed."""
    key = "olmo2-1b"
    eng = ENGINEERING[key]
    out = K.W2_OUT / "runs" / "sweep_1b"
    out.mkdir(parents=True, exist_ok=True)
    if (K.W2_OUT / "hp_1b.json").exists():
        print("hp_1b.json exists; the sweep never replaces it")
        return 0
    inputs = check_inputs()
    pool, budget, weights, _ = load_inputs()
    tok, model = load_backbone(key)
    enc = Encoder(tok)
    trajs = A.sample(pool, "P", 0, budget["B_STEPS"])
    n_full, groups = D.step_plan(enc, trajs, 0, pool, weights, budget)
    n = max(1, int(n_full * K.SWEEP_FRAC)) if not args.max_steps else args.max_steps
    groups = groups[:n]
    data = D.encode_arm(enc, trajs, "N", 0, pool, weights)
    val_nat = D.encode_arm(enc, A.val_set(pool, "P"), "N", 0, pool, None)
    rp = out / "sweep.jsonl"
    results = [json.loads(x) for x in rp.read_text().splitlines() if x.strip()] if rp.exists() else []
    grid = K.SWEEP_GRID_1B if args.lr is None else (args.lr,)
    pm, base_state = None, None
    while True:
        c = choose_lr(results, grid, args.lr is None)
        if c["next"] is None:
            break
        lr = c["next"]
        if pm is None:
            pm = add_lora(model, 0, eng["grad_ckpt"])
            base_state = {k: v.detach().clone() for k, v in pm.state_dict().items() if "lora_" in k}
        else:
            pm.load_state_dict(base_state, strict=False)
        set_seed(0)
        d = out / f"lr_{lr:g}"
        d.mkdir(exist_ok=True)
        (d / "train_metrics.jsonl").unlink(missing_ok=True)
        (d / "train_state.pt").unlink(missing_ok=True)
        t = time.time()
        train(pm, data, groups, lr, d, ckpts=[], adapter_steps=[], eng=eng)
        import shutil

        shutil.rmtree(d / "final", ignore_errors=True)  # sweep adapters are not kept
        r = {"lr": lr, "steps": n, "val_loss_S": val_loss(pm, val_nat, eng["micro_tokens"]),
             "val_set": "natural (P pool, A's validation games)", "train_s": round(time.time() - t)}
        results.append(r)
        with rp.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
    hp = {"lr": c["chosen"], "grid": list(grid), "edge_extension_run": c["edge_extension_run"],
          "chosen_at_edge": c["chosen_at_edge"], "sweep": results, "opt_steps_full_seed0": n_full,
          "chosen_by": "lowest natural-arm validation loss after half the budget, seed 0, arm-blind"}
    (out / "hp_candidate.json").write_text(json.dumps(hp, indent=1))
    if args.lr is None:
        E._atomic_write(K.W2_OUT / "hp_1b.json", json.dumps(hp, indent=1))
    b = K.BACKBONES[key]
    meta.write(out / "run_meta.json", seed=0, models={b["repo"]: b["revision"]},
               inputs=[K.A_IN / r for r in K.INPUT_SHA256], extra={"argv": vars(args), "input_sha256": inputs})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=sorted(K.BACKBONES), required=True)
    ap.add_argument("--arm", choices=D.ARMS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--out", default=None, help="engineering smoke only")
    ap.add_argument("--lr", type=float, default=None, help="engineering smoke only")
    ap.add_argument("--max-steps", type=int, default=0, help="engineering smoke only")
    ap.add_argument("--stop-after", type=int, default=0, help="engineering smoke: simulated kill")
    args = ap.parse_args(argv)
    if (args.out or args.lr is not None or args.max_steps) and not os.environ.get("W2_ENGINEERING"):
        raise SystemExit("--out, --lr and --max-steps are for the engineering smoke (W2_ENGINEERING=1) only")
    if args.sweep:
        return run_sweep(args)
    if args.base:
        return run_base(args)
    if args.arm is None or args.seed is None:
        raise SystemExit("--arm and --seed are required")
    if args.backbone == "olmo2-7b" and (args.arm, args.seed) != K.ANCHOR_7B and not os.environ.get("W2_ENGINEERING"):
        raise SystemExit(f"the only 7B run in the design is {K.ANCHOR_7B}")
    t0 = time.time()
    rc = run_arm(args)
    out = Path(args.out) if args.out else K.W2_OUT / "runs" / f"{args.backbone}_{args.arm}_s{args.seed}"
    with (out / "run_time.jsonl").open("a") as fh:
        fh.write(json.dumps({"start": t0, "seconds": round(time.time() - t0, 1), "rc": rc,
                             "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
