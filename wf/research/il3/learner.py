"""IL3: the neural learner (W6's TinyGPT, wf/research/w6/model.py, symbolic rendering), and count-based learners used only
to check that the competence gates are not trivial.

A sequence is [BOS, task, action 1, outcome 1, ..., action 6, outcome 6] (14 tokens, the same ids as
w6.data.sym_encode); the loss is the mean negative log-likelihood of the outcome tokens."""
from __future__ import annotations

import math

import numpy as np
import torch

from wf.research.il3 import world as V
from wf.research.w6 import data as D6
from wf.research.w6.model import TinyGPT

# name -> (layers, width, heads). "ref" is W6's reference (0.41M weights); "big" has 1.6M weights per two layers x2
CONFIGS = {"ref": (2, 128, 4), "big": (4, 256, 8)}
K = V.K


def encode(ep: dict) -> torch.Tensor:
    n, L = ep["act"].shape
    ids = np.zeros((n, 2 + 2 * L), np.int64)
    ids[:, 0], ids[:, 1] = D6.BOS, D6.SYM_TASK0 + ep["task"]
    ids[:, 2::2], ids[:, 3::2] = D6.SYM_ACT0 + ep["act"], D6.SYM_OBS0 + ep["obs"]
    return torch.from_numpy(ids)


def new_model(config: str, seed: int) -> TinyGPT:
    torch.manual_seed(int(seed))
    l, d, h = CONFIGS[config]
    return TinyGPT(D6.SYM_VOCAB, l, d, h, 2 + 2 * (V.STEPS + 1))


def train(model: TinyGPT, data: torch.Tensor, steps: int, lr: float, seed, bs: int = 128) -> dict:
    """W6's recipe: AdamW without weight decay, 3% warm-up then cosine to 0, gradient clipping 1, shuffled passes."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    rng = np.random.default_rng([*seed, 5])
    n = len(data)
    perm, pos, tail = rng.permutation(n), 0, []
    model.train()
    for step in range(steps):
        if pos + bs > n:
            perm, pos = rng.permutation(n), 0
        ids = data[torch.from_numpy(perm[pos:pos + bs])]
        pos += bs
        lp = torch.log_softmax(model(ids[:, :-1])[:, 2::2], -1)
        loss = -lp.gather(-1, ids[:, 3::2].unsqueeze(-1)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step >= steps - 50:
            tail.append(float(loss))
    model.eval()
    if not all(math.isfinite(x) for x in tail):
        raise RuntimeError("the run diverged")
    return {"train_loss": float(np.mean(tail)), "steps": steps}


class Neural:
    """Predictor interface (measure.py) of a trained model: success against failure outcome after the queried take."""

    def __init__(self, model: TinyGPT):
        self.model = model.eval()

    @torch.no_grad()
    def _score(self, task, act, obs, q) -> np.ndarray:
        """act, obs: (n, d) with every row d steps long; q (n, m): m queried actions per row. Returns (n, m)."""
        n, d = act.shape
        m = q.shape[1]
        ids = np.zeros((n, 2 + 2 * d + 1), np.int64)
        ids[:, 0], ids[:, 1] = D6.BOS, D6.SYM_TASK0 + task
        ids[:, 2:-1:2], ids[:, 3:-1:2] = D6.SYM_ACT0 + act, D6.SYM_OBS0 + obs
        full = np.repeat(ids, m, 0)
        full[:, -1] = D6.SYM_ACT0 + q.reshape(-1)
        out = []
        for i in range(0, len(full), 8192):
            lg = self.model(torch.from_numpy(full[i:i + 8192]))[:, -1]
            out.append(torch.sigmoid((lg[:, D6.SYM_OK] - lg[:, D6.SYM_FAIL]).double()).numpy())
        return np.concatenate(out).reshape(n, m)

    def goal_p(self, task, act, obs, know) -> np.ndarray:
        n, d = act.shape
        out = np.zeros((n, K))
        live = np.flatnonzero(V.active(task, know))
        if not len(live):
            return out
        u, inv = np.unique(np.concatenate([task[live, None], act[live], obs[live]], 1), axis=0, return_inverse=True)
        q = (K + K * u[:, 0])[:, None] + np.arange(K)[None]
        out[live] = self._score(u[:, 0], u[:, 1:1 + d], u[:, 1 + d:], q)[inv.reshape(-1)]
        return out

    def takes(self, trie, node, q) -> np.ndarray:
        out = np.zeros(len(q))
        dep = trie.depth[node]
        for d in np.unique(dep):
            i = np.flatnonzero(dep == d)
            nd = node[i]
            out[i] = self._score(trie.task[nd], trie.act[nd, :d], trie.obs[nd, :d], q[i][:, None])[:, 0]
        return out


def to_half(model) -> dict:
    return {k: v.detach().half().cpu() for k, v in model.state_dict().items()}


def from_state(config: str, sd: dict) -> TinyGPT:
    m = new_model(config, 0)
    m.load_state_dict({k: v.float() for k, v in sd.items()})
    return m.eval()


class CountLearner:
    """Counts successes of each (task line, history, take) in the training data, shrunk with weight 1 towards a parent:
    level "history": the exact history, then the take action under the task line, then the overall rate;
    level "summary": what the history shows (world._know_key), then the same parents."""

    def __init__(self, ep: dict, level: str = "history"):
        self.level = level
        self.n, self.s = {}, {}
        kn = V.Know(len(ep["task"]))
        for t in range(V.STEPS):
            a, o = ep["act"][:, t], ep["obs"][:, t]
            i = np.flatnonzero((a >= K) & (a < 3 * K))
            for k, y in zip(self._keys(ep["task"][i], ep["act"][i, :t], ep["obs"][i, :t], kn.take(i), a[i]), o[i] == V.OK):
                for key in k:
                    self.n[key] = self.n.get(key, 0) + 1
                    self.s[key] = self.s.get(key, 0) + int(y)
            kn.update(a, o)

    def _keys(self, task, act, obs, know, q):
        if self.level == "history":
            h = np.concatenate([act, obs], 1).astype(np.int8)
        else:
            h = np.concatenate([getattr(know, f).reshape(len(task), -1) for f in V.Know.FIELDS], 1).astype(np.int8)
        return [((int(t), x.tobytes(), int(a)), (int(t), int(a)), ()) for t, x, a in zip(task, h, q)]

    def _p(self, keys):
        out = np.zeros(len(keys))
        for i, ks in enumerate(keys):
            p = 0.5
            for k in reversed(ks):
                p = (self.s.get(k, 0) + p) / (self.n.get(k, 0) + 1.0)
            out[i] = p
        return out

    def takes(self, trie, node, q):
        out = np.zeros(len(q))
        dep = trie.depth[node]
        for d in np.unique(dep):
            i = np.flatnonzero(dep == d); nd = node[i]
            out[i] = self._p(self._keys(trie.task[nd], trie.act[nd, :d], trie.obs[nd, :d], trie.know.take(nd), q[i]))
        return out

    def goal_p(self, task, act, obs, know):
        out = np.zeros((len(task), K))
        live = np.flatnonzero(V.active(task, know))
        if len(live):
            for b in range(K):
                out[live, b] = self._p(self._keys(task[live], act[live], obs[live], know.take(live),
                                                  K + K * task[live] + b))
        return out
