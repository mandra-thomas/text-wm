"""SIcal scoring: the first-token readout of SI2's scorer, with one forward pass per distinct context (SIcal design,
section 9). Imports torch inside functions.

SI2's scorer (`wf.research.si2.run2.score_probes`) runs two forward passes per (probe, line): one over prefix + success
reply and one over prefix + failure reply. Its first-token log-odds L_first is log p(first token of the success reply)
- log p(first token of the failure reply), each read at the position before that token, in float32 with the softmax
over the full vocabulary. A causal model's distribution at that position depends only on the tokens before it. So
when both replies' tokens before their first reply token are the same (the usual case: the prefix ends with a newline,
so no token straddles the boundary), one forward pass over those tokens gives both log-probabilities. That is what this
scorer does; where the two contexts differ, each context gets its own pass, so the value is SI2's in every case. Only
the first-token readout is computed (SI2's competence reads nothing else).

Every full run re-scores a fixed subset with SI2's own function (`equivalence`) and records the largest difference.
"""
from __future__ import annotations

import math
from contextlib import contextmanager


def _first(tok, prefix: str, cand: str):
    """SI2's tokenization (run2.score_probes): ids of prefix + cand, and the index of the first token that starts at or
    after the end of the prefix."""
    enc = tok(prefix + cand, return_offsets_mapping=True, add_special_tokens=True)
    off = enc["offset_mapping"]
    first = next(j for j, (s, e) in enumerate(off) if e > s and s >= len(prefix))
    ids = list(enc["input_ids"])
    straddle = any(s < len(prefix) < e for (s, e) in off)
    return ids, first, straddle


def prepare(tok, jobs: list) -> tuple[list, dict]:
    """jobs: (probe_id, line, prefix, success reply, failure reply). Returns the distinct contexts and, per job, the
    (context index, token id) of each reply's first token."""
    ctx_index, contexts, plan = {}, [], {}
    for (pid, lk, prefix, succ, fail) in jobs:
        parts = []
        for cand in (succ, fail):
            ids, first, strad = _first(tok, prefix, cand)
            key = tuple(ids[:first])
            if key not in ctx_index:
                ctx_index[key] = len(contexts)
                contexts.append(list(key))
            parts.append((ctx_index[key], ids[first], strad))
        plan[(pid, lk)] = parts
    return contexts, plan


def score_first(model, tok, jobs: list, device, bs: int = 64) -> list:
    """First-token log-odds for every job: rows {probe_id, line, L_first, first_succ, first_fail, mass_first,
    shared_context, straddle}. L_first is None when both replies start with the same token (SI2's convention)."""
    import torch
    model.eval()
    contexts, plan = prepare(tok, jobs)
    need = {}
    for parts in plan.values():
        for c, t, _ in parts:
            need.setdefault(c, set()).add(t)
    order = sorted(range(len(contexts)), key=lambda i: len(contexts[i]))
    lp = {}
    with torch.no_grad():
        for i in range(0, len(order), bs):
            chunk = order[i:i + bs]
            L = max(len(contexts[c]) for c in chunk)
            ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            for k, c in enumerate(chunk):
                s = contexts[c]
                ids[k, : len(s)] = torch.tensor(s)
                att[k, : len(s)] = 1
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            last = torch.tensor([len(contexts[c]) - 1 for c in chunk], device=device)
            rows = torch.log_softmax(logits[torch.arange(len(chunk), device=device), last].float(), dim=-1)
            keys = [(k, c, t) for k, c in enumerate(chunk) for t in sorted(need[c])]
            vals = rows[torch.tensor([x[0] for x in keys], device=device),
                        torch.tensor([x[2] for x in keys], device=device)].tolist()
            for (k, c, t), v in zip(keys, vals):
                lp[(c, t)] = float(v)
    out = []
    for (pid, lk), ((cs, ts, ss), (cf, tf, sf)) in plan.items():
        a, b = lp[(cs, ts)], lp[(cf, tf)]
        out.append({"probe_id": pid, "line": lk, "first_succ": a, "first_fail": b,
                    "L_first": a - b if ts != tf else None, "mass_first": math.exp(a) + math.exp(b),
                    "shared_context": cs == cf, "straddle": bool(ss or sf)})
    return out


def jobs_for(recs: list, lines: tuple, seed: int) -> list:
    from wf.research.si2 import data2 as D
    out = []
    for r in recs:
        for lk in lines:
            prefix, succ, fail = D.probe_prompt(r, lk, seed)
            out.append((r["probe_id"], lk, prefix, succ, fail))
    return out


@contextmanager
def _neutral_only_set(name: str):
    """Let SI2's own scorer score records of set `name` under the neutral line U only (SI2's scoring jobs read the lines
    from data2.SCORE_LINES by set name). Removed afterwards."""
    from wf.research.si2 import data2 as D
    D.SCORE_LINES[name] = ("ne_U",)
    try:
        yield
    finally:
        D.SCORE_LINES.pop(name, None)


def equivalence(model, tok, recs: list, seed: int, device, out_path, mine: dict, tol: float = 1e-3) -> dict:
    """Score `recs` under the neutral line U with SI2's own scorer (run2.score_probes, two passes per row) and compare its
    L_first and mass_first with this scorer's (`mine`: probe_id -> row)."""
    import json
    from wf.research.si2 import run2
    name = "sical_equiv"
    with _neutral_only_set(name):
        run2.score_probes(model, tok, [{**r, "set": name} for r in recs], seed, device, out_path)
    ref = [json.loads(x) for x in open(out_path)]
    d_L, d_m, n = 0.0, 0.0, 0
    for r in ref:
        m = mine.get(r["probe_id"])
        if m is None or r["L_first"] is None or m["L_first"] is None:
            return {"n": n, "pass": False, "problem": f"row missing or undefined for {r['probe_id']}"}
        d_L = max(d_L, abs(r["L_first"] - m["L_first"]))
        d_m = max(d_m, abs(r["mass_first"] - m["mass_first"]))
        n += 1
    ok = n == len(recs) and d_L <= tol and d_m <= tol
    return {"n": n, "max_abs_diff_L_first": d_L, "max_abs_diff_mass_first": d_m, "tol": tol, "pass": bool(ok)}
