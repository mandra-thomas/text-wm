"""W9 v2: the neural world-model feedback loop (notes/research/W9v2_design.md, section 7).

Each round a learned world model is trained from scratch (cold start) on episodes collected by a planner that uses the
PREVIOUS round's model, in the real house environment; the new model drives the next round's planner.

Backends (the model and how it reads an episode):
  tiny  W6's from-scratch TinyGPT (wf/research/w6/model.py) on the symbolic rendering (one token per task line, action
        and observation; wf/research/w6/data.py sym_encode). Runs on a CPU or a GPU. Training: AdamW, lr 1e-3, cosine
        with 3% warm-up, gradient clip 1, W6's recipe; a fixed number of steps per round.
  lora  OLMo-2 1B with a fresh LoRA adapter each round on B's text rendering (wf/research/house/data.py render;
        tokenisation, loss and collation from wf/research/house/run.py; B2's recipe: r 32, alpha 64, all linear layers,
        lr 1e-3, batch 64, cosine with 3% warm-up, clip 1, bf16 autocast). A fixed number of steps per round
        (ceil(N / batch) * epochs). GPU.
Both score a take as the two-way softmax of the log-probabilities of its success and failure replies after the
history (B's readout; W8c's renormalisation over the reply set).

The planner reads the model through `NeuralPredictor`, a cache keyed by (task, history, take) with batched prefetch:
collection runs all episodes of a round in lockstep, and before each step every key any episode may need is scored in
one batch. The collector, planner and metrics are the CPU loop's (planners.py, house_dynamics.py), unchanged.
"""
from __future__ import annotations

import math
import re
import time

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import evaluate as EV
from wf.research.iterated import house_dynamics as H
from wf.research.iterated.planners import PlannerPolicy, deployment

P_CLIP = 1e-6


class NeuralPredictor:
    """p_success from a batch scorer fn(keys) -> list of (logp_succ - logp_fail). Cached; `prefetch` scores the
    missing keys of a list in one call."""

    def __init__(self, score_fn, name: str = "neural"):
        self.score_fn, self.name = score_fn, name
        self.cache: dict = {}
        self.n_scored = 0
        self.score_sec = 0.0

    def prefetch(self, keys) -> None:
        miss = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if not miss:
            return
        t0 = time.time()
        L = self.score_fn(miss)
        self.score_sec += time.time() - t0
        self.n_scored += len(miss)
        for k, v in zip(miss, L):
            if not math.isfinite(v):
                raise RuntimeError(f"non-finite score for {k}")
            p = 1.0 / (1.0 + math.exp(-v))
            self.cache[k] = min(max(p, P_CLIP), 1 - P_CLIP)

    def p_success(self, task: int, history, query: tuple) -> float:
        key = (int(task), tuple(history), tuple(query))
        if key not in self.cache:
            self.prefetch([key])
        return self.cache[key]


def goal_keys(task: int, hist: tuple) -> list:
    return [(task, hist, ("take", task, b)) for b in range(1, W.K + 1)]


# ---------------------------------------------------------------------------------------------- lockstep episodes


class _Ep:
    __slots__ = ("task", "layout", "rng", "know", "hist", "steps")

    def __init__(self, task, layout, rng):
        self.task, self.layout, self.rng = task, layout, rng
        self.know, self.hist, self.steps = W.Know(), [], []


def collect_lockstep(gen: str, policy: PlannerPolicy, pred: NeuralPredictor, n: int, seed: int, k: int,
                     n_steps: int = 6) -> list:
    """n real episodes of the collector, all advanced one step at a time. Each episode has its own world stream (task
    and layout: identical across configurations for the same seed and round) and action stream."""
    eps = []
    for e in range(n):
        wr = np.random.default_rng([seed, k, e, 1, 7])
        task = int(wr.integers(0, 3))
        eps.append(_Ep(task, W.sample_layout(gen, task, wr), np.random.default_rng([seed, k, e, 2, 7])))
    for _ in range(n_steps):
        keys = []
        for ep in eps:
            if ep.task in (0, 1) and ep.task not in ep.know.carried:
                keys += goal_keys(ep.task, tuple(ep.hist))
        pred.prefetch(keys)
        for ep in eps:
            ai, chooser = policy.act(ep.task, ep.know, ep.hist, ep.layout, ep.rng)
            a = W.ACTIONS[ai]
            o = W.step(ep.layout, ep.know.carried, a, ep.rng)
            ep.steps.append(W.Step(a, o, chooser))
            ep.hist.append((a, o))
            ep.know.update(a, o)
    return [W.Episode(gen, ep.task, ep.layout, ep.steps, policy.name, policy.eps) for ep in eps]


def deploy_value_lockstep(gen: str, policy, pred: NeuralPredictor, specs: list, seed: int = 0) -> float:
    """house_dynamics.deploy_value with batched scoring: the same episodes and random streams, so with the same
    predictor values both give the same result (tested)."""
    eps = [_Ep(task, layout, np.random.default_rng([seed, 11, i])) for i, (task, layout) in enumerate(specs)]
    done = [False] * len(eps)
    got = 0
    for _ in range(6):
        pred.prefetch([kk for ep, d in zip(eps, done) if not d for kk in goal_keys(ep.task, tuple(ep.hist))])
        for i, ep in enumerate(eps):
            if done[i]:
                continue
            ai, _ = policy.act(ep.task, ep.know, ep.hist, ep.layout, ep.rng)
            a = W.ACTIONS[ai]
            o = W.step(ep.layout, ep.know.carried, a, ep.rng)
            ep.hist.append((a, o))
            ep.know.update(a, o)
            if ep.task in ep.know.carried:
                got += 1
                done[i] = True
    return got / len(eps)


# ---------------------------------------------------------------------------------------------- evaluation


def evaluate(pred: NeuralPredictor, episodes: list, fx: H.Fixed, cfg: H.Config, kl_frac: float = 0.5,
             auc_min: float = 0.9) -> dict:
    """The CPU loop's per-round metrics for the round's new predictor (house_dynamics.run_config), plus W9's
    competence gate: KL to the exact interventional at most `kl_frac` of a history-blind constant's and
    unsettled-versus-settled AUC at least `auc_min` (evaluate.HouseEvaluator). Support is computed from the collected
    episodes alone (house_dynamics.support), so it never depends on which model is loaded (review finding 2)."""
    t0 = time.time()
    keys = [(c["task"], c["hist"], c["query"]) for c in fx.panel]
    keys += [(t, tuple(p["history"]), tuple(p["query"])) for p in fx.probes for t in range(3)]
    pred.prefetch(keys)
    e_seen, e_all = H.errors(pred, fx.seen), H.errors(pred, fx.panel)
    pm = EV.probe_metrics(pred.p_success, fx.probes, "probe_")
    ref = fx.reference(cfg)
    dv = deploy_value_lockstep(cfg.gen, deployment(PlannerPolicy(pred, cfg.planner, 0.0, temperature=cfg.temperature,
                                                                  tau=cfg.tau)), pred, fx.deploy_specs, 0)
    auc = pm["probe_auc_unsettled_vs_settled"]
    out = {"error_seen": e_seen[0], "error_seen_rms": e_seen[1], "error_all": e_all[0], "error_all_rms": e_all[1],
           "support_seen": H.support(fx, cfg, None, episodes),
           "probe_excess_unsettled": pm["probe_excess_unsettled"],
           "probe_excess_unsettled_rms": pm["probe_excess_unsettled_rms"],
           "probe_settled_task_effect": pm["probe_settled_task_effect"],
           "probe_kl_interventional": pm["probe_kl_interventional"], "probe_kl_history_blind": pm["probe_kl_history_blind"],
           "probe_auc_unsettled_vs_settled": auc,
           "competence_pass": bool(pm["probe_kl_interventional"] <= kl_frac * pm["probe_kl_history_blind"]
                                   and auc is not None and auc >= auc_min),
           "deploy_value": dv, "regret": ref["deploy_value"] - dv, "collector": H.describe_episodes(episodes),
           "eval_sec": round(time.time() - t0, 2)}
    return out


# ---------------------------------------------------------------------------------------------- tiny backend


class TinyBackend:
    kind = "tiny"

    def __init__(self, config: str = "ref", steps: int = 3000, bs: int = 128, lr: float = 1e-3, device: str = "cpu",
                 rendering: str = "sym"):
        import torch
        from wf.research.w6 import data as D6
        from wf.research.w6.run import CONFIGS, MAX_LEN
        if rendering not in ("sym", "fac"):
            raise ValueError("the tiny backend scores the symbolic renderings only")
        self.torch, self.D6 = torch, D6
        self.config, self.steps, self.bs, self.lr = config, int(steps), int(bs), float(lr)
        self.device, self.rendering = torch.device(device), rendering
        self.arch = CONFIGS[config]
        self.max_len = MAX_LEN[rendering]
        self.enc = D6.ENCODERS[rendering]
        self.ok_id = D6.SYM_OK if rendering == "sym" else D6.FAC_OK
        self.fail_id = D6.SYM_FAIL if rendering == "sym" else D6.FAC_FAIL

    def describe(self) -> dict:
        return {"kind": "tiny", "config": self.config, "steps": self.steps, "bs": self.bs, "lr": self.lr,
                "rendering": self.rendering}

    def new_model(self, seed: int):
        from wf.research.w6.model import TinyGPT
        self.torch.manual_seed(int(seed))
        n_layer, d, h = self.arch
        return TinyGPT(self.D6.VOCAB[self.rendering], n_layer, d, h, self.max_len).to(self.device)

    def encode(self, episodes: list) -> list:
        return [self.enc(ep.task, [(s.action, s.obs) for s in ep.steps]) for ep in episodes]

    def train(self, episodes: list, seed: int) -> tuple:
        torch = self.torch
        from wf.research.w6.run import collate, nll
        model = self.new_model(seed)
        items = self.encode(episodes)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, betas=(0.9, 0.98), weight_decay=0.0)
        warm = max(1, int(0.03 * self.steps))
        total = self.steps
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        rng = np.random.default_rng([seed, 5])
        perm, pos, t0, losses = rng.permutation(len(items)), 0, time.time(), []
        model.train()
        for step in range(total):
            if pos + self.bs > len(perm):
                perm, pos = rng.permutation(len(items)), 0
            ids, w = collate([items[j] for j in perm[pos:pos + self.bs]])
            pos += self.bs
            num, den = nll(model, ids.to(self.device), w.to(self.device))
            loss = num / den.clamp_min(1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if step % 50 == 0 or step == total - 1:
                losses.append((step + 1, float(loss)))
        model.eval()
        if not all(math.isfinite(l) for _, l in losses):
            raise RuntimeError("non-finite training loss")
        return model, {"train_sec": round(time.time() - t0, 2), "steps": total, "loss_curve": losses,
                       "final_loss": losses[-1][1]}

    def loss(self, model, episodes: list) -> float:
        torch = self.torch
        from wf.research.w6.run import collate, nll
        items = self.encode(episodes)
        num = den = 0.0
        with torch.no_grad():
            for i in range(0, len(items), 512):
                ids, w = collate(items[i:i + 512])
                n, d = nll(model, ids.to(self.device), w.to(self.device))
                num += float(n); den += float(d)
        return num / max(den, 1e-9)

    def scorer(self, model):
        torch, D6 = self.torch, self.D6
        act = (lambda q: [D6.SYM_ACT0 + W.ACTION_INDEX[q]]) if self.rendering == "sym" else D6.fac_action

        def fn(keys):
            out = []
            with torch.no_grad():
                for i in range(0, len(keys), 4096):
                    chunk = keys[i:i + 4096]
                    seqs = [self.enc(t, list(h))[0] + act(q) for t, h, q in chunk]
                    L = max(len(s) for s in seqs)
                    ids = torch.full((len(seqs), L), D6.PAD, dtype=torch.long)
                    last = torch.tensor([len(s) - 1 for s in seqs])
                    for r, s in enumerate(seqs):
                        ids[r, :len(s)] = torch.tensor(s)
                    logits = model(ids.to(self.device)).float()
                    lp = torch.log_softmax(logits[torch.arange(len(seqs)), last.to(self.device)], dim=-1)
                    out += (lp[:, self.ok_id] - lp[:, self.fail_id]).tolist()
            return out
        return fn

    def save(self, model, path) -> None:
        self.torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)

    def load(self, path, seed: int = 0):
        model = self.new_model(seed)
        model.load_state_dict(self.torch.load(path, map_location=self.device))
        model.eval()
        return model


# ---------------------------------------------------------------------------------------------- LoRA backend


class LoraBackend:
    """OLMo-2 1B + a fresh LoRA adapter per round (B2's recipe). Adapters are added to one PeftModel under per-round
    names; only the current adapter is trainable, and the previous one is deleted once the next is trained."""
    kind = "lora"

    def __init__(self, base: str, base_id: str = "allenai/OLMo-2-0425-1B", lr: float = 1e-3, bs: int = 64,
                 epochs: int = 2, lora_r: int = 32, max_len: int = 512, device: str = "cuda", score_bs: int = 128):
        import torch
        from wf.research.house import run as HR
        self.torch, self.HR = torch, HR
        self.base, self.base_id, self.lr, self.bs, self.epochs = base, base_id, float(lr), int(bs), int(epochs)
        self.lora_r, self.max_len, self.score_bs = int(lora_r), int(max_len), int(score_bs)
        self.device = torch.device(device)
        t0 = time.time()
        self.tok, self.model = HR.load_model(base)
        self.model.to(self.device)
        self.peft = None
        self.load_sec = round(time.time() - t0, 1)

    def describe(self) -> dict:
        return {"kind": "lora", "base_id": self.base_id, "lr": self.lr, "bs": self.bs, "epochs": self.epochs,
                "lora_r": self.lora_r, "max_len": self.max_len}

    def _text(self, task: int, steps: list) -> tuple:
        from wf.research.house import data as D
        return D.render(W.task_text(task), steps)

    def _adapter(self, name: str, seed: int):
        from peft import LoraConfig, get_peft_model
        self.torch.manual_seed(int(seed))
        cfg = LoraConfig(r=self.lora_r, lora_alpha=2 * self.lora_r, lora_dropout=0.0, bias="none",
                         target_modules="all-linear", task_type="CAUSAL_LM")
        if self.peft is None:
            self.peft = get_peft_model(self.model, cfg, adapter_name=name)
        else:
            self.peft.add_adapter(name, cfg)
        self.peft.set_adapter(name)
        for other in [a for a in list(self.peft.peft_config) if a != name]:
            self.peft.delete_adapter(other)
        for n_, p_ in self.peft.named_parameters():
            p_.requires_grad = ("lora_" in n_) and (f".{name}." in n_)
        self.peft.to(self.device)
        return self.peft

    def train(self, episodes: list, seed: int, name: str = "round") -> tuple:
        torch, HR = self.torch, self.HR
        items = []
        for ep in episodes:
            text, spans = self._text(ep.task, [(s.action, s.obs) for s in ep.steps])
            items.append(HR.encode(self.tok, text, [(a, b, 1.0) for a, b in spans], self.max_len))
        name = re.sub(r"[^A-Za-z0-9_]", "_", name)
        model = self._adapter(name, seed)
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("no trainable LoRA parameters")
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0)
        rng = np.random.default_rng([seed, 5])
        total = math.ceil(len(episodes) / self.bs) * self.epochs
        warm = max(1, int(0.03 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        model.train()
        step, t0, losses = 0, time.time(), []
        while step < total:
            for b in HR.batches(items, self.bs, rng):
                if step >= total:
                    break
                ids, att, w = HR.collate(b, self.tok.pad_token_id, self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    num, den = HR.weighted_loss(model, ids, att, w)
                loss = num / den.clamp_min(1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0 or step == total:
                    losses.append((step, float(loss)))
        model.eval()
        if not all(math.isfinite(l) for _, l in losses):
            raise RuntimeError("non-finite training loss")
        return model, {"train_sec": round(time.time() - t0, 2), "steps": total, "loss_curve": losses,
                       "final_loss": losses[-1][1] if losses else None}

    def loss(self, model, episodes: list) -> float:
        HR = self.HR
        items = []
        for ep in episodes:
            text, spans = self._text(ep.task, [(s.action, s.obs) for s in ep.steps])
            items.append(HR.encode(self.tok, text, [(a, b, 1.0) for a, b in spans], self.max_len))
        out = float(HR.evaluate_loss(model, self.tok, items, self.device, self.bs))
        model.eval()                                     # evaluate_loss returns the model in train mode
        return out

    def scorer(self, model):
        torch = self.torch
        from wf.research.house import data as D

        def fn(keys):
            pairs = []
            for t, h, q in keys:
                text, _ = D.render(W.task_text(t), list(h))
                pre = text + f"> {W.action_text(q)}\n"
                pairs += [(pre, W.obs_text(q, True) + "\n"), (pre, W.obs_text(q, False) + "\n")]
            seqs, cuts = [], []
            for i in range(0, len(pairs), 4096):
                chunk = pairs[i:i + 4096]
                enc = self.tok([p + r for p, r in chunk], return_offsets_mapping=True, add_special_tokens=True)
                for ids, offs, (p, _) in zip(enc["input_ids"], enc["offset_mapping"], chunk):
                    seqs.append(ids)
                    cuts.append(next(j for j, (s, e) in enumerate(offs) if e > s and s >= len(p)))
            score = [0.0] * len(seqs)
            order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
            with torch.no_grad():
                for i in range(0, len(order), self.score_bs):
                    idx = order[i:i + self.score_bs]
                    L = max(len(seqs[j]) for j in idx)
                    ids = torch.full((len(idx), L), self.tok.pad_token_id, dtype=torch.long)
                    att = torch.zeros_like(ids)
                    for r, j in enumerate(idx):
                        ids[r, :len(seqs[j])] = torch.tensor(seqs[j]); att[r, :len(seqs[j])] = 1
                    ids, att = ids.to(self.device), att.to(self.device)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        logits = model(input_ids=ids, attention_mask=att).logits
                    lp = torch.log_softmax(logits.float(), dim=-1)
                    for r, j in enumerate(idx):
                        n, c = len(seqs[j]), cuts[j]
                        tgt = ids[r, c:n]
                        score[j] = float(lp[r, c - 1:n - 1].gather(-1, tgt.unsqueeze(-1)).sum())
            return [score[2 * i] - score[2 * i + 1] for i in range(len(keys))]
        return fn

    def save(self, model, path) -> None:
        model.save_pretrained(str(path), selected_adapters=[model.active_adapter])

    def load(self, path, seed: int = 0, name: str = "round"):
        import os

        from peft import PeftModel
        name = re.sub(r"[^A-Za-z0-9_]", "_", name)
        d = str(path)
        inner = os.path.join(d, name) if os.path.isdir(os.path.join(d, name)) else d
        if self.peft is None:
            self.peft = PeftModel.from_pretrained(self.model, inner, adapter_name=name)
        else:
            self.peft.load_adapter(inner, adapter_name=name)
            self.peft.set_adapter(name)
            for other in [a for a in list(self.peft.peft_config) if a != name]:
                self.peft.delete_adapter(other)
        self.peft.to(self.device)
        self.peft.eval()
        return self.peft
