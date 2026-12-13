"""Packed-prefix scoring of planner queries (notes/research/DR3p_design.md, section 9). GPU or CPU, torch.

W8c's scorer (wf.research.w8c.lm.score_pairs) scores every (prompt, reply) pair as its own sequence. In the paired
configuration one history node is asked about up to 18 actions with 2 to 4 replies each (48 sequences at the root,
12 at every child), and every one of those sequences repeats the same task line and history, about three quarters of
its tokens. Here each node becomes ONE row: the shared prefix (task line and history) once, then every continuation
("> action\\n" + reply) one after another. A 4D attention mask lets each continuation token see the shared prefix and
the earlier tokens of its own continuation only, and the position ids restart after the prefix for each continuation,
so every continuation is computed exactly as in its own sequence (up to floating-point order). The log-probability of
each reply is summed over its tokens, teacher-forced, in float32 log-softmax, as in score_pairs.

Token identity is guaranteed, not assumed: every sequence is tokenized whole (as score_pairs does) and the row is used
only if, for every sequence of the node, the tokens that lie entirely inside the shared prefix are the same and no
token straddles the prefix's end. A node that fails this check is scored with score_pairs instead (counted).
"""
from __future__ import annotations

import hashlib

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W
from wf.research.w8c import core as C


def node_text(goal: int, hist: tuple, role: str) -> str:
    """The shared prefix of a node: B's rendering of the task line and the history (W8c's prompt() without the query)."""
    text, _ = D.render(W.task_text(C.task_line(goal, role)), list(hist))
    return text


def continuations(a: tuple) -> list:
    """The continuations of one query after the node prefix, in outcomes(a) order: (action line, reply)."""
    act = f"> {W.action_text(a)}\n"
    return [(act, W.obs_text(a, o) + "\n") for o in C.outcomes(a)]


def build_rows(tok, keys: list, role: str):
    """Group the keys by node and build packed rows.

    Returns (rows, fallback): rows is a list of dicts {ids, pos, seg, targets}, where targets lists, per (key index,
    reply index), the packed positions whose logits predict the reply tokens and the reply token ids; fallback lists
    the key indices whose node failed the token-identity check (to be scored unpacked)."""
    nodes: dict = {}
    for i, (g, h, a) in enumerate(keys):
        nodes.setdefault((g, h), []).append(i)
    rows, fallback = [], []
    texts, meta = [], []
    for (g, h), idx in nodes.items():
        P = node_text(g, h, role)
        for i in idx:
            for r, (act, rep) in enumerate(continuations(keys[i][2])):
                texts.append(P + act + rep)
                meta.append(((g, h), i, r, len(P), len(P) + len(act)))
    enc = tok(texts, return_offsets_mapping=True, add_special_tokens=True) if texts else {"input_ids": [], "offset_mapping": []}
    by_node: dict = {}
    for (node, i, r, n_p, n_q), ids, offs in zip(meta, enc["input_ids"], enc["offset_mapping"]):
        by_node.setdefault(node, []).append((i, r, n_p, n_q, ids, offs))
    for node, seqs in by_node.items():
        ok, pre = True, None
        parts = []
        for i, r, n_p, n_q, ids, offs in seqs:
            inside = [j for j, (s, e) in enumerate(offs) if e <= n_p and not (s == e and s == n_p)]
            k = len(inside)
            if inside != list(range(k)) or any(s < n_p < e for (s, e) in offs):
                ok = False
                break
            cut = next(j for j, (s, e) in enumerate(offs) if e > s and s >= n_q)   # score_pairs' cut
            if cut <= k:
                ok = False
                break
            if pre is None:
                pre = ids[:k]
            elif ids[:k] != pre:
                ok = False
                break
            parts.append((i, r, k, cut, ids))
        if not ok or pre is None or len(pre) == 0:
            fallback.extend(sorted({s[0] for s in seqs}))
            continue
        row_ids, pos, seg, targets = list(pre), list(range(len(pre))), [-1] * len(pre), []
        for c, (i, r, k, cut, ids) in enumerate(parts):
            start = len(row_ids)
            row_ids += ids[k:]
            pos += list(range(k, len(ids)))
            seg += [c] * (len(ids) - k)
            # token t of the full sequence sits at packed index start + (t - k); its logit is at the index before it
            targets.append((i, r, [start + (t - k) - 1 for t in range(cut, len(ids))], ids[cut:]))
        rows.append({"ids": row_ids, "pos": pos, "seg": seg, "targets": targets})
    return rows, sorted(set(fallback))


def mask_for(seg_rows: list, L: int):
    """Boolean attention mask (B, 1, L, L): position q may attend to k iff k <= q and (k is in the shared prefix or in
    q's own continuation). Padding positions attend to themselves only (they are never read)."""
    import torch
    B = len(seg_rows)
    seg = torch.full((B, L), -2, dtype=torch.long)
    for b, s in enumerate(seg_rows):
        seg[b, :len(s)] = torch.tensor(s)
    causal = torch.ones(L, L, dtype=torch.bool).tril()
    q, k = seg[:, :, None], seg[:, None, :]
    m = causal[None] & ((k == -1) | (k == q)) & (q != -2) & (k != -2)
    m |= torch.eye(L, dtype=torch.bool)[None]
    return m[:, None]


def score_rows(model, rows: list, pad_id: int, device, dtype="bf16", tok_budget: int = 65536) -> dict:
    """{(key index, reply index): summed log-probability of the reply}. Rows are sorted by length and batched so that
    rows x longest row stays within tok_budget."""
    import torch
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    out: dict = {}
    order = sorted(range(len(rows)), key=lambda j: len(rows[j]["ids"]))
    i = 0
    with torch.no_grad():
        while i < len(order):
            L = len(rows[order[i]]["ids"])
            j = i
            while j < len(order) and (j - i + 1) * len(rows[order[j]]["ids"]) <= max(tok_budget, L):
                j += 1
            batch = [rows[order[t]] for t in range(i, j)]
            i = j
            L = max(len(r["ids"]) for r in batch)
            ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
            pos = torch.zeros((len(batch), L), dtype=torch.long)
            for b, r in enumerate(batch):
                ids[b, :len(r["ids"])] = torch.tensor(r["ids"])
                pos[b, :len(r["pos"])] = torch.tensor(r["pos"])
            m = mask_for([r["seg"] for r in batch], L)
            ids, pos, m = ids.to(device), pos.to(device), m.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and dtype == "bf16")):
                hid = inner.model(input_ids=ids, attention_mask=m, position_ids=pos).last_hidden_state
                rr, pp, tt, owner = [], [], [], []
                for b, r in enumerate(batch):
                    for (ki, ri, ps, tg) in r["targets"]:
                        rr += [b] * len(ps); pp += ps; tt += tg; owner += [(ki, ri)] * len(ps)
                sel = hid[torch.tensor(rr, device=device), torch.tensor(pp, device=device)]
                logits = inner.lm_head(sel)
            lp = torch.log_softmax(logits.float(), dim=-1)
            tok_lp = lp.gather(-1, torch.tensor(tt, device=device)[:, None]).squeeze(-1).tolist()
            for o, v in zip(owner, tok_lp):
                out[o] = out.get(o, 0.0) + v
    return out


class PackedPredictor:
    """dists(keys) for a causal language model under one task-line role, by packed-prefix scoring; nodes that fail the
    token-identity check are scored by W8c's score_pairs. Same interface and log format as W8c's LMPredictor."""

    def __init__(self, model, tok, device, dtype, role: str, tok_budget: int = 65536, bs: int = 384,
                 log: list | None = None, stats: dict | None = None):
        self.model, self.tok, self.device, self.dtype, self.role = model, tok, device, dtype, role
        self.tok_budget, self.bs = tok_budget, bs
        self.log = log if log is not None else []
        self.stats = stats if stats is not None else {}
        self.name = f"lm_packed_{role}"

    def logprobs(self, keys: list) -> list:
        """Per key, the array of reply log-probabilities in outcomes order."""
        from wf.research.w8c.lm import prompt, score_pairs
        rows, fb = build_rows(self.tok, keys, self.role)
        got = score_rows(self.model, rows, self.tok.pad_token_id, self.device, self.dtype, self.tok_budget)
        if fb:
            pairs, spans = [], []
            for i in fb:
                g, h, a = keys[i]
                pre, reps = prompt(g, h, a, self.role)
                spans.append((i, len(pairs), len(reps)))
                pairs += [(pre, r) for r in reps]
            lp = score_pairs(self.model, self.tok, pairs, self.device, bs=self.bs, dtype=self.dtype)
            for i, s, n in spans:
                for r in range(n):
                    got[(i, r)] = lp[s + r]
        st = self.stats
        st["rows"] = st.get("rows", 0) + len(rows)
        st["row_tokens"] = st.get("row_tokens", 0) + sum(len(r["ids"]) for r in rows)
        st["fallback_keys"] = st.get("fallback_keys", 0) + len(fb)
        st["keys"] = st.get("keys", 0) + len(keys)
        return [np.array([got[(i, r)] for r in range(len(C.outcomes(k[2])))], dtype=np.float64)
                for i, k in enumerate(keys)]

    def dists(self, keys: list) -> list:
        from wf.research.w8c.lm import prompt
        out = []
        for (g, h, a), v in zip(keys, self.logprobs(keys)):
            pre, _ = prompt(g, h, a, self.role)
            self.log.append({"h": hashlib.sha256(pre.encode()).hexdigest()[:16], "lp": [round(float(x), 5) for x in v]})
            e = np.exp(v - v.max())
            out.append(e / e.sum())
        return out


def plain_logprobs(model, tok, keys: list, role: str, device, dtype="bf16", bs: int = 384) -> list:
    """W8c's unpacked scorer on the same keys (the reference for the agreement check)."""
    from wf.research.w8c.lm import prompt, score_pairs
    pairs, spans = [], []
    for g, h, a in keys:
        pre, reps = prompt(g, h, a, role)
        spans.append((len(pairs), len(reps)))
        pairs += [(pre, r) for r in reps]
    lp = score_pairs(model, tok, pairs, device, bs=bs, dtype=dtype)
    return [np.array(lp[s:s + n], dtype=np.float64) for s, n in spans]


def agreement(a: list, b: list, tol: dict) -> dict:
    x, y = np.concatenate(a), np.concatenate(b)
    d = np.abs(x - y)
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float("nan")
    m = {"n": int(len(x)), "median_abs": float(np.median(d)), "p95_abs": float(np.quantile(d, 0.95)),
         "max_abs": float(d.max()), "pearson": r, "tol": tol}
    m["pass"] = bool(m["median_abs"] <= tol["median_abs"] and m["p95_abs"] <= tol["p95_abs"]
                     and m["max_abs"] <= tol["max_abs"] and r >= tol["pearson"])
    return m
