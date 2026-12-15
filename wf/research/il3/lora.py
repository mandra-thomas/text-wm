"""IL3 language-model extension (notes/research/IL3_lora_design.md): the IL3 loop with OLMo-2 1B and one LoRA adapter.

The house, the collectors, the exact references, the probes, the deployed planner and every measure are IL3's
(world.py, measure.py), unchanged. Only the learner differs: B's text rendering (wf/research/house/data.py), B's
two-reply readout and loss (wf/research/house/run.py), and B2's LoRA recipe.

    python -m wf.research.il3.lora --plan plan.jsonl --out DIR --base MODEL_DIR --stop-at EPOCH

Every plan line is one run. A run saves each round as it finishes (round_K.json.gz, probe scores, the adapter of the
latest round only, for feedback runs) and resumes from the last finished round. Round 0 of the two loops of a seed is the same model, so
the frozen-policy run reads it from the feedback run when that exists.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from wf.research.house import data as HD
from wf.research.house import run as HR
from wf.research.house import world as W
from wf.research.il3 import measure as M
from wf.research.il3 import world as V
from wf.research.il3.run import COLL, sha

K = V.K


@dataclass(frozen=True)
class Cfg:
    collector: str = "informed"
    loop: str = "feedback"                 # feedback | frozen_policy
    seed: int = 0
    share: float = 0.25                    # share of rehearsal (goal-free tester) episodes in the round's data
    eps: float = 0.2
    N: int = 5000
    epochs: int = 2                        # passes over the round's pooled data
    rounds: int = 6
    n_pre: int = 10000                     # goal-free pretraining episodes of the start adapter
    epochs_pre: int = 2
    lr: float = 1e-3
    bs: int = 64
    r: int = 32

    def key(self) -> str:
        h = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.collector}__{self.loop}__s{self.seed}__{h}"

    def round0_key(self) -> str:
        d = {k: v for k, v in asdict(self).items() if k not in ("loop", "rounds")}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def start_key(self) -> str:
        d = [self.seed, self.n_pre, self.epochs_pre, self.lr, self.bs, self.r]
        return hashlib.sha256(json.dumps(d).encode()).hexdigest()[:12]


def steps_of(act, obs) -> list:
    return [(W.ACTIONS[a], V.obs_value(a, o)) for a, o in zip(act, obs) if a >= 0]


class LM:
    """The base model with one adapter whose weights are swapped in and out."""

    def __init__(self, base: str, r: int, device: str = "cuda", score_bs: int = 512):
        from peft import LoraConfig, get_peft_model
        self.device, self.score_bs = torch.device(device), score_bs
        self.tok, model = HR.load_model(base)
        model.to(self.device)
        torch.manual_seed(0)
        self.model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, bias="none",
                                                      target_modules="all-linear", task_type="CAUSAL_LM"))
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        if not self.params:
            raise RuntimeError("no trainable LoRA parameters")
        self.loaded = None
        self._prefix: dict = {}

    def fresh(self, seed: int) -> dict:
        """PEFT's default initialization (A Kaiming uniform, B zero), from the seed alone."""
        g = torch.Generator().manual_seed(int(seed))
        out = {}
        for n, p in self.params.items():
            if "lora_A" in n:
                bound = math.sqrt(1.0 / p.shape[1])
                out[n] = (torch.rand(p.shape, generator=g) * 2 - 1) * bound
            else:
                out[n] = torch.zeros(p.shape)
        return out

    def put(self, state: dict) -> None:
        if self.loaded is state:
            return
        with torch.no_grad():
            for n, p in self.params.items():
                p.copy_(state[n].to(p.device, p.dtype))
        self.loaded = state

    def get(self) -> dict:
        return {n: p.detach().to("cpu", torch.float32).clone() for n, p in self.params.items()}

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def train(self, state: dict, ep: dict, epochs: int, lr: float, bs: int, seed) -> tuple[dict, dict]:
        self.put(state)
        self.loaded = None                                                     # the weights are about to change
        items = []
        for t, a, o in zip(ep["task"], ep["act"], ep["obs"]):
            text, spans = HD.render(W.task_text(int(t)), steps_of(a, o))
            items.append(HR.encode(self.tok, text, [(x, y, 1.0) for x, y in spans], 512))
        params = list(self.params.values())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        total = math.ceil(len(items) / bs) * epochs
        warm = max(1, int(0.03 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        rng, t0, tail, step = np.random.default_rng([*seed, 5]), time.time(), [], 0
        self.model.train()
        for _ in range(epochs):
            for b in HR.batches(items, bs, rng):
                ids, att, w = HR.collate(b, self.tok.pad_token_id, self.device)
                with self.autocast():
                    num, den = HR.weighted_loss(self.model, ids, att, w)
                loss = num / den.clamp_min(1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step > total - 20:
                    tail.append(float(loss.detach()))
        self.model.eval()
        if not all(math.isfinite(x) for x in tail):
            raise RuntimeError("the run diverged")
        return self.get(), {"train_loss": float(np.mean(tail)), "steps": total, "train_sec": round(time.time() - t0, 1)}

    @torch.no_grad()
    def score(self, state: dict, keys: list) -> np.ndarray:
        """keys: (task, act tuple, obs tuple, action). Log-probability of the success reply minus the failure reply."""
        self.put(state)
        self.model.eval()
        texts, cuts = [], []
        for t, a, o, q in keys:
            text, _ = HD.render(W.task_text(t), steps_of(a, o))
            pre = text + f"> {W.action_text(W.ACTIONS[q])}\n"
            for ok in (True, False):
                texts.append(pre + W.obs_text(W.ACTIONS[q], ok) + "\n"); cuts.append(len(pre))
        seqs, first = [], []
        for i in range(0, len(texts), 8192):
            enc = self.tok(texts[i:i + 8192], return_offsets_mapping=True, add_special_tokens=True)
            for ids, off, c in zip(enc["input_ids"], enc["offset_mapping"], cuts[i:i + 8192]):
                j = next(j for j, (s, e) in enumerate(off) if e > s and s >= c)
                seqs.append(ids); first.append(j)
        out = np.zeros(len(seqs))
        order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
        for i in range(0, len(order), self.score_bs):
            ix = order[i:i + self.score_bs]
            L, lo = max(len(seqs[j]) for j in ix), min(first[j] for j in ix) - 1
            ids = torch.full((len(ix), L), self.tok.pad_token_id, dtype=torch.long)
            att, tgt = torch.zeros_like(ids), torch.zeros((len(ix), L), dtype=torch.bool)
            for r, j in enumerate(ix):
                n = len(seqs[j])
                ids[r, :n] = torch.tensor(seqs[j]); att[r, :n] = 1; tgt[r, first[j]:n] = True
            ids, att, tgt = ids.to(self.device), att.to(self.device), tgt.to(self.device)
            with self.autocast():
                lg = self.model(input_ids=ids, attention_mask=att, logits_to_keep=L - lo).logits      # positions lo..L-1
            lp = torch.log_softmax(lg[:, :-1].float(), -1).gather(-1, ids[:, lo + 1:].unsqueeze(-1)).squeeze(-1)
            out[ix] = (lp * tgt[:, lo + 1:]).sum(1).double().cpu().numpy()
        if not np.isfinite(out).all():
            raise RuntimeError("non-finite scores")
        return out[0::2] - out[1::2]


class Predictor:
    """IL3's predictor interface for one adapter state, with a cache."""

    def __init__(self, lm: LM, state: dict):
        self.lm, self.state, self.cache = lm, state, {}

    def _p(self, keys: list) -> np.ndarray:
        miss = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if miss:
            for k, v in zip(miss, self.lm.score(self.state, miss)):
                self.cache[k] = 1.0 / (1.0 + math.exp(-max(min(v, 60.0), -60.0)))
        return np.array([self.cache[k] for k in keys])

    def goal_p(self, task, act, obs, know):
        out = np.zeros((len(task), K))
        live = np.flatnonzero(V.active(task, know))
        if len(live):
            keys = [(int(task[i]), tuple(act[i].tolist()), tuple(obs[i].tolist()), int(K + K * task[i] + b))
                    for i in live for b in range(K)]
            out[live] = self._p(keys).reshape(-1, K)
        return out

    def takes(self, trie, node, q):
        d = trie.depth[node]
        return self._p([(int(trie.task[n]), tuple(trie.act[n, :m].tolist()), tuple(trie.obs[n, :m].tolist()), int(a))
                        for n, m, a in zip(node, d, q)])


def save_state(sd: dict, path: Path, k: int) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"round": k, "state": {n: v.half() for n, v in sd.items()}}, tmp)
    os.replace(tmp, path)


def load_state(path: Path) -> dict:
    return {n: v.float() for n, v in torch.load(path, map_location="cpu")["state"].items()}


def evaluate(q: Predictor, pol: V.Policy, src: list, ep: dict, P: M.Probes, seed) -> tuple[dict, dict]:
    def refs(trie, node, qq):
        cs = [(n, s, trie.goal_p(s.predictor) if s.needs_predictor() else None) for n, s in src]
        return V.exact(trie, node, qq, cs)
    ref = refs(P.trie, P.node, P.q)
    p = q.takes(P.trie, P.node, P.q)
    rec = M.probe_measures(P, p, ref)
    rec.update({"col_" + a: b for a, b in M.behaviour(ep).items()})
    on = M.OnPolicy(V.collect(pol, 400, seed))
    rec.update(on.measures(q.takes(on.trie, on.node, on.q), refs(on.trie, on.node, on.q)))
    rec.update(M.deploy_measures(q))
    return rec, {"p": p.astype(np.float32), "obs": ref["p_obs"].astype(np.float32),
                 "lc": np.log10(np.maximum(ref["count"], 1e-9)).astype(np.float16)}


def start_state(cfg: Cfg, lm: LM, root: Path) -> dict:
    path = root / "starts" / f"{cfg.start_key()}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ep = V.collect(V.Policy("tester"), cfg.n_pre, [cfg.seed, 9001])
        sd, info = lm.train(lm.fresh(1000 + cfg.seed), ep, cfg.epochs_pre, cfg.lr, cfg.bs, [cfg.seed, 9001])
        save_state(sd, path, -1)
        print("start", cfg.seed, info, flush=True)
    return load_state(path)


def run(cfg: Cfg, lm: LM, root: Path, P: M.Probes, stop_at: float, durs: list) -> bool:
    """True when the run is complete; False when it stopped for time (a later job resumes it)."""
    d = root / "runs" / cfg.key()
    if (d / "DONE").exists():
        return True
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({**asdict(cfg), "commit": os.environ.get("COMMIT", "")}))
    start = start_state(cfg, lm, root)
    q0 = Predictor(lm, start)
    lam, priv = COLL[cfg.collector]
    pre = V.collect(V.Policy("tester"), cfg.n_pre, [cfg.seed, 9001])
    n_x = int(round(cfg.N * cfg.share / (1 - cfg.share)))
    shared = root / "round0"
    fb = cfg.loop == "feedback"
    path = d / "adapter.pt"                                # feedback runs: the latest round's adapter, with its round
    prev = None
    for k in range(cfg.rounds):
        f = d / f"round_{k}.json.gz"
        part = d / f"round_{k}.part"
        if not f.exists() and part.exists() and path.exists() and torch.load(path, map_location="cpu")["round"] == k:
            os.replace(part, f)                            # a stop between the two last writes of the round
        if f.exists():
            continue
        if time.time() + 1.3 * max(durs, default=420.0) > stop_at:
            return False
        s0 = shared / cfg.round0_key()
        if k == 0 and not fb and s0.with_suffix(".json.gz").exists():          # the feedback run's round 0
            shutil.copyfile(s0.with_suffix(".npz"), d / "items_0.npz")
            shutil.copyfile(s0.with_suffix(".json.gz"), part)
            os.replace(part, f)
            continue
        if fb and k > 0 and prev is None:
            st = torch.load(path, map_location="cpu")
            if st["round"] != k - 1:
                raise RuntimeError(f"adapter of round {st['round']} cannot drive round {k}")
            prev = {n: v.float() for n, v in st["state"].items()}
        t0 = time.time()
        pol = V.Policy("planner", Predictor(lm, prev) if (fb and k > 0) else q0, cfg.eps, lam, priv)
        ep = V.collect(pol, cfg.N, [cfg.seed, 100 + k])
        t1 = time.time()
        src, parts = [(cfg.N, pol)], [ep]
        if n_x:
            ix = np.random.default_rng([cfg.seed, 200 + k]).choice(cfg.n_pre, n_x, replace=False)
            parts.append({x: pre[x][ix] for x in ("task", "act", "obs")}); src.append((n_x, V.Policy("tester")))
        new, info = lm.train(start, V.concat(parts), cfg.epochs, cfg.lr, cfg.bs, [cfg.seed, 400 + k])
        new = {n: v.half().float() for n, v in new.items()}                    # as saved, so a resumed run is the same
        t2 = time.time()
        rec, items = evaluate(Predictor(lm, new), pol, src, ep, P, [cfg.seed, 500 + k])
        rec = {"round": k, "data_sha": sha(ep), **info, **rec,
               "sec": {"collect": round(t1 - t0, 1), "train": round(t2 - t1, 1), "evaluate": round(time.time() - t2, 1)}}
        np.savez_compressed(d / f"items_{k}.npz", **items)
        with gzip.open(part, "wt") as g:
            json.dump(rec, g, default=float)
        if k == 0:
            shared.mkdir(exist_ok=True)
            shutil.copyfile(d / "items_0.npz", s0.with_suffix(".npz"))
            shutil.copyfile(part, s0.with_suffix(".json.tmp")); os.replace(s0.with_suffix(".json.tmp"), s0.with_suffix(".json.gz"))
        if fb:
            save_state(new, path, k)
        os.replace(part, f)
        prev = new
        durs.append(time.time() - t0)
        print(cfg.key(), "round", k, rec["sec"], flush=True)
    (d / "DONE").write_text("ok\n")
    return True


def scoring_check(lm: LM, state: dict, seed: int = 0) -> dict:
    """The same 400 queries scored in one batch order and in another (batch composition changes bf16 arithmetic)."""
    ep = V.collect(V.Policy("tester"), 400, [seed, 77])
    rng = np.random.default_rng(seed)
    keys = []
    for i in range(400):
        n = int(rng.integers(0, 6))
        keys.append((int(ep["task"][i]), tuple(ep["act"][i, :n].tolist()), tuple(ep["obs"][i, :n].tolist()),
                     int(rng.integers(K, 3 * K))))
    a = lm.score(state, keys)
    bs, lm.score_bs = lm.score_bs, 16
    perm = rng.permutation(400)
    b = np.empty(400); b[perm] = lm.score(state, [keys[i] for i in perm])
    lm.score_bs = bs
    e = np.abs(a - b)
    return {"median": float(np.median(e)), "p95": float(np.quantile(e, 0.95)), "max": float(e.max()),
            "pearson": float(np.corrcoef(a, b)[0, 1])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True); ap.add_argument("--out", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--stop-at", type=float, default=float("inf")); ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-probes", type=int, default=600)
    a = ap.parse_args(argv)
    root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
    lines = [Cfg(**json.loads(x)) for x in open(a.plan) if x.strip()]
    t0 = time.time()
    P = M.Probes(a.n_probes)
    lm = LM(a.base, lines[0].r, a.device)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    chk = scoring_check(lm, start_state(lines[0], lm, root))
    (root / f"scoring_check_{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps(chk))
    print("scoring check", chk, flush=True)
    if chk["median"] > 0.25 or chk["p95"] > 1.0 or chk["pearson"] < 0.99:       # W8's rescoring rule
        raise SystemExit("scoring check failed")
    durs: list = []
    for c in lines:
        if not run(c, lm, root, P, a.stop_at, durs):
            print("STOPPED for time; resubmit to resume", flush=True)
            raise SystemExit(3)
    (root / "ALL_DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
