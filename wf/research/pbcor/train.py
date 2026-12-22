"""Training on arrays: W6's Transformer, optimizer and schedule, with per-step weights, soft targets, a task-line
penalty or a randomized line; the propensity models; the model's predictions on probes and on the planner's tree."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from wf.research.house import world as W
from wf.research.pbcor import exact as X
from wf.research.pbcor import plan as PN
from wf.research.w6 import data as D6
from wf.research.w6.model import TinyGPT

LAYERS, WIDTH, HEADS = 2, 128, 4
MAX_LEN = 2 + 2 * 7                                   # W6's
OBS_POS = torch.arange(2, 14, 2)                       # positions whose next token is an observation


def new_model(seed: int, vocab: int = D6.SYM_VOCAB, max_len: int = MAX_LEN) -> TinyGPT:
    torch.manual_seed(seed)
    return TinyGPT(vocab, LAYERS, WIDTH, HEADS, max_len)


def optimise(model, n: int, loss_fn, steps: int, lr: float, seed: int, bs: int = 128) -> list:
    """W6's recipe: AdamW (0.9, 0.98), no weight decay, 3% warm-up then cosine, gradient clipping at 1.0. The order of
    the episodes depends on the seed only. Returns the mean loss over each tenth of training."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    rng = np.random.default_rng([seed, 5])
    perm, pos, hist, clipped = rng.permutation(n), 0, [], 0
    model.train()
    for k in range(steps):
        if pos + bs > n:
            perm, pos = rng.permutation(n), 0
        idx = torch.from_numpy(perm[pos:pos + bs].copy()); pos += bs
        loss = loss_fn(model, idx)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        clipped += int(float(gn) > 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        hist.append(float(loss.detach()))
    model.eval()
    if not all(math.isfinite(x) for x in hist):
        raise RuntimeError("non-finite training loss")
    h = np.array(hist)
    return {"loss": [float(x.mean()) for x in np.array_split(h, min(10, steps))], "share_steps_clipped": clipped / steps}


def obs_logp(model, ids):
    """(B, 6, 8) log-probabilities of the observation ids at each step, from the full softmax."""
    lp = torch.log_softmax(model(ids[:, :-1])[:, OBS_POS], dim=-1)
    return lp[..., D6.SYM_OBS0:D6.SYM_OBS0 + 8]


def world_loss(d: dict, weights=None, soft=None, penalty: float = 0.0, pen_seed: int = 0):
    """The loss of a world model. weights (n, 6): each observation's loss is multiplied by its weight over the data
    set's mean weight, then averaged over the batch's observations (so the scale does not depend on which heavy items a
    batch holds). soft (n, 6, 8): distribution over observations replacing the logged one. penalty: lam times the mean
    divergence of the prediction under the shown line from that under a line drawn uniformly from the three."""
    ids = torch.from_numpy(d["ids"])
    obs = torch.from_numpy(d["obs"])
    wt = None if weights is None else torch.from_numpy((weights / weights.mean()).astype(np.float32))
    st = None if soft is None else torch.from_numpy(soft)
    gen = torch.Generator().manual_seed(pen_seed)

    def f(model, idx):
        x = ids[idx]
        lp = obs_logp(model, x)
        nll = -(st[idx] * lp).sum(-1) if st is not None else -lp.gather(-1, obs[idx].unsqueeze(-1)).squeeze(-1)
        if wt is not None:
            nll = nll * wt[idx]
        loss = nll.mean()
        if penalty > 0:
            y = x.clone()
            y[:, 1] = D6.SYM_TASK0 + torch.randint(0, 3, (len(idx),), generator=gen)
            lq = obs_logp(model, y)
            loss = loss + penalty * (lp.exp() * (lp - lq)).sum(-1).mean()
        return loss
    return f


# ------------------------------------------------------------------------------------------------ propensity models

H0 = D6.SYM_VOCAB                                      # hidden-state tokens: 7 + 7 box tokens, 12 lock tokens
PROP_VOCAB = H0 + 14 + 12


def prop_inputs(d: dict, hidden: bool) -> torch.Tensor:
    """The transcript up to the last action, with (hidden) eight tokens giving the layout after the task line."""
    ids = d["ids"][:, :-1]
    if not hidden:
        return torch.from_numpy(ids)
    s = d["state"]
    cols = [H0 + W.S_LOC0[s], H0 + 7 + W.S_LOC1[s]] + [H0 + 14 + 2 * b + W.S_LOCKS[s, b] for b in range(W.K)]
    return torch.from_numpy(np.concatenate([ids[:, :2], np.stack(cols, 1).astype(np.int64), ids[:, 2:]], 1))


def fit_propensity(d: dict, hidden: bool, steps: int, lr: float, seed: int) -> tuple:
    """Two-fold cross-fitted log-propensity of every logged action: each half is predicted by a model trained on the
    other half. Returns (n, 6) log-probabilities."""
    x = prop_inputs(d, hidden)
    act = torch.from_numpy(d["act"])
    off = 8 if hidden else 0
    pos = torch.arange(1, 12, 2) + off
    pos = pos.clone()                                  # the position before each action: the task (or last hidden) token,
    n = len(act)                                       # then each observation
    half = np.arange(n) % 2
    out = np.empty((n, 6), np.float32)
    info = []
    for k in (0, 1):
        tr = torch.from_numpy(np.flatnonzero(half != k)); te = np.flatnonzero(half == k)
        m = new_model(50_000 + 10 * seed + k + (5 if hidden else 0), PROP_VOCAB, 24)

        def f(model, idx):
            j = tr[idx]
            lg = model(x[j])[:, pos][..., D6.SYM_ACT0:D6.SYM_ACT0 + W.N_ACTIONS]
            return F.cross_entropy(lg.reshape(-1, W.N_ACTIONS), act[j].reshape(-1))
        info.append(optimise(m, len(tr), f, steps, lr, seed * 10 + k))
        with torch.no_grad():
            for i in range(0, len(te), 2048):
                j = torch.from_numpy(te[i:i + 2048])
                lp = torch.log_softmax(m(x[j])[:, pos][..., D6.SYM_ACT0:D6.SYM_ACT0 + W.N_ACTIONS], -1)
                out[te[i:i + 2048]] = lp.gather(-1, act[j].unsqueeze(-1)).squeeze(-1).numpy()
    return out, info


# ------------------------------------------------------------------------------------------------ probe readouts


@torch.no_grad()
def probe_dists(model, jobs: list, bs: int = 2048, bos: int | None = None) -> np.ndarray:
    """jobs: [(task line, history, query)]. Returns (n, 4) outcome distributions, renormalised over the query's own
    outcomes, and the probability mass the model puts on them. bos: a source tag replacing the begin token (MIXTAG)."""
    out = np.zeros((len(jobs), 4)); mass = np.zeros(len(jobs))
    seqs = [D6.sym_encode(g, h)[0] + [D6.SYM_ACT0 + W.ACTION_INDEX[q]] for g, h, q in jobs]
    if bos is not None:
        for s in seqs:
            s[0] = bos
    ai = np.array([W.ACTION_INDEX[q] for _, _, q in jobs])
    byl: dict = {}
    for i, s in enumerate(seqs):
        byl.setdefault(len(s), []).append(i)
    for _, idx in byl.items():
        for k in range(0, len(idx), bs):
            j = np.array(idx[k:k + bs])
            lp = torch.softmax(model(torch.tensor([seqs[i] for i in j]))[:, -1].double(), -1).numpy()
            p = lp[:, D6.SYM_OBS0:D6.SYM_OBS0 + 8]
            for c in range(4):
                ok = c < X.NOUT[ai[j]]
                out[j[ok], c] = p[ok, X.FIRST[ai[j[ok]]] + c]
    mass = out.sum(1)
    return out / mass[:, None], mass


# ------------------------------------------------------------------------------------------------ the planner's tree


def _tree_layout():
    """Token layout of one child's sequence: prefix (8 tokens: begin, task, three steps), the child's action and
    observation, the 18 queries after the child, then for each of the 42 grandchildren its action, observation and six
    take queries. Returns positions and the attention mask; a query attends to its ancestors and itself only."""
    P = 2 + 2 * PN.L0
    n = P + 2 + PN.NA + PN.NC * 8
    pos = np.empty(n, int); par = [set() for _ in range(n)]
    for i in range(P + 2):
        pos[i] = i; par[i] = set(range(i + 1))
    base = set(range(P + 2))
    for q in range(PN.NA):
        i = P + 2 + q
        pos[i] = P + 2; par[i] = base | {i}
    for d in range(PN.NC):
        o = P + 2 + PN.NA + 8 * d
        pos[o], pos[o + 1] = P + 2, P + 3
        par[o] = base | {o}; par[o + 1] = base | {o, o + 1}
        for b in range(6):
            pos[o + 2 + b] = P + 4; par[o + 2 + b] = base | {o, o + 1, o + 2 + b}
    mask = np.zeros((n, n), bool)
    for i, s in enumerate(par):
        mask[i, list(s)] = True
    return P, pos, mask


_P, _POS, _MASK = _tree_layout()
_Q1 = np.arange(_P + 2, _P + 2 + PN.NA)
_Q2 = (_P + 2 + PN.NA + 8 * np.arange(PN.NC)[:, None] + 2 + np.arange(6)[None]).ravel()


def forward_tree(model, ids, pos, mask, want):
    B, N = ids.shape
    x = model.tok(ids) + model.pos(pos)[None]
    for b in model.blocks:
        q, k, v = b.qkv(b.ln1(x)).split(WIDTH, dim=-1)
        q, k, v = (t.view(B, N, b.h, -1).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + b.proj(y.transpose(1, 2).reshape(B, N, WIDTH))
        x = x + b.out(F.gelu(b.fc(b.ln2(x))))
    return model.head(model.ln(x[:, want]))


@torch.no_grad()
def model_tree(model, task: int, goal: int, hist: list, bos: int | None = None) -> tuple:
    """(R, C, G) of plan.py for a trained model under a task line, every distribution renormalised over the query's own
    outcomes. bos: a source tag replacing the begin token (MIXTAG)."""
    acts = PN._aidx(goal)
    first, nout = X.FIRST[acts], X.NOUT[acts]
    pre = D6.sym_encode(task, hist)[0]
    if bos is not None:
        pre[0] = bos
    assert len(pre) == _P
    tokA = D6.SYM_ACT0 + acts
    chO = D6.SYM_OBS0 + first[PN.CH_A] + PN.CH_O
    root = torch.tensor([pre + [int(a)] for a in tokA])
    lr = model(root)[:, -1].double()
    seq = np.empty((PN.NC, len(_POS)), np.int64)
    seq[:, :_P] = pre
    seq[:, _P] = tokA[PN.CH_A]; seq[:, _P + 1] = chO
    seq[:, _Q1] = tokA
    o = _P + 2 + PN.NA + 8 * np.arange(PN.NC)
    seq[:, o] = tokA[PN.CH_A]; seq[:, o + 1] = chO
    seq[:, _Q2] = np.tile(tokA[6:12], PN.NC)
    want = torch.from_numpy(np.concatenate([_Q1, _Q2]))
    lg = forward_tree(model, torch.from_numpy(seq), torch.from_numpy(_POS), torch.from_numpy(_MASK), want).double()
    obs = lambda z: torch.softmax(z, -1)[..., D6.SYM_OBS0:D6.SYM_OBS0 + 8].numpy()  # noqa: E731
    pr, p1, p2 = obs(lr), obs(lg[:, :PN.NA]), obs(lg[:, PN.NA:])
    R = np.zeros((PN.NA, 4)); C = np.zeros((PN.NC, PN.NA, 4))
    for c in range(4):
        ok = c < nout
        R[ok, c] = pr[np.flatnonzero(ok), first[ok] + c]
        C[:, ok, c] = p1[:, np.flatnonzero(ok), first[ok] + c]
    R /= R.sum(-1, keepdims=True); C /= C.sum(-1, keepdims=True)
    g = p2.reshape(PN.NC, PN.NC, 6, 8)
    return R, C, g[..., 4] / (g[..., 4] + g[..., 5])
