"""Forward passes with residual capture and per-row edits (design note, section 4).

Reuses the pilot's hooks (`wf.interp.hooks.HookSet`, every hook removed on exit) and module handles
(`wf.interp.model.parts`). The readout is the pilot's: the float32 logit difference of the two answer tokens computed
from the pre-norm residual at the last position through the final norm and the two unembedding rows.

An edit is an operation at one decoder layer's output ("resid") and one token position of one batch row:
  ("sub", layer, pos, Q, m)   set the component of h in the row space of Q (k x d, orthonormal rows) to m (k,)
                              (mean ablation of a k-dimensional subspace: h <- h - Q^T (Q h - m))
  ("add", layer, pos, v)      h <- h + v (steering)
  ("put", layer, pos, v)      h <- v (activation patching of one position)
All arithmetic is in float32, cast back to the model's dtype.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from wf.interp.hooks import HookSet
from wf.interp.model import Parts, parts


def load(spec: Any):
    """(tokenizer, Parts, load info) for a roster spec, with LS's strict loading check (serve2 stack, bf16, SDPA)."""
    from wf.research.ls.score import load_model

    tok, model, info = load_model(spec)
    return tok, parts(model), info


def _last_hidden(p: Parts, input_ids: Any) -> tuple[Any, Any]:
    """(float32 logits at the last position, float32 pre-norm residual at the last position) per row."""
    import torch

    kept: dict = {}

    def pre(_m, args):
        kept["h"] = args[0][:, -1].detach().float()

    handle = p.norm.register_forward_pre_hook(pre)
    try:
        with torch.no_grad():
            try:
                out = p.model(input_ids=input_ids, logits_to_keep=1, use_cache=False)
            except TypeError:
                out = p.model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()
    return out.logits[:, -1].float(), kept["h"]


def _readouts(p: Parts, logits: Any, h: Any, cand: tuple[int, int]) -> list[dict]:
    import torch

    d = p.readout(h, cand[0], cand[1])
    lp = torch.log_softmax(logits, dim=-1)
    out = []
    for i in range(h.shape[0]):
        out.append({"D": float(d[i]), "lp_plus": float(lp[i, cand[0]]), "lp_minus": float(lp[i, cand[1]]),
                    "top": int(torch.argmax(lp[i]).item())})
    return out


def capture(p: Parts, ids: list[int], cand: tuple[int, int], want: dict[int, list[int]]) -> tuple[dict, dict]:
    """One unbatched forward pass. `want`: layer -> token positions to keep. Returns (readout record,
    {(layer, pos): float32 vector on the CPU})."""
    import torch

    x = torch.tensor([ids], device=p.device)
    acts: dict = {}
    with HookSet() as hs:
        for layer, poss in want.items():
            def sink(h, layer=layer, poss=tuple(poss)):
                blk = h[0, list(poss)].detach().float().cpu()
                for j, q in enumerate(poss):
                    acts[(layer, q)] = blk[j]
            hs.read(p, "resid", layer, sink)
        logits, h = _last_hidden(p, x)
    return _readouts(p, logits, h, cand)[0], acts


def _apply(h: Any, ops: list[tuple]) -> Any:
    import torch

    h = h.clone()
    for row, op in ops:
        kind, pos = op[0], op[2]
        x = h[row, pos].float()
        if kind == "sub":
            Q = op[3].to(device=h.device, dtype=torch.float32)
            m = op[4].to(device=h.device, dtype=torch.float32)
            x = x - Q.T @ (Q @ x - m)
        elif kind == "add":
            x = x + op[3].to(device=h.device, dtype=torch.float32)
        elif kind == "put":
            x = op[3].to(device=h.device, dtype=torch.float32)
        else:
            raise ValueError(kind)
        h[row, pos] = x.to(h.dtype)
    return h


def edited(p: Parts, ids: list[int], cand: tuple[int, int], rows: list[list[tuple]],
           keep: dict[int, list[int]] | None = None) -> tuple[list[dict], dict]:
    """Readouts of len(rows) edited versions of one prompt, row i carrying the edits rows[i] (an empty list is a clean
    row). `keep` (layer -> positions) captures row 0's residuals after its edits (use a clean row 0 to capture a source).

    Every row is its own forward pass: one unpadded sequence, batch size 1, exactly as stage 0 and `capture` score.
    Deviation r3 (2026-12-15): the r2 smoke showed that on the L40S in bf16 the readout depends on the batch size
    (batched against single 0.53 and 0.94 nats; a residual from a batch-1 pass patched into a 3-row batch moved the
    readout by 0.16 to 0.17 nats), so rows are never batched. Then a clean row, its edited rows, a patch source and
    stage 0 all share one numerical path, and patching a row with its own residual is an exact identity."""
    import torch

    out: list[dict] = []
    kept: dict = {}
    for i, ops in enumerate(rows):
        x = torch.tensor([ids], device=p.device)
        by_layer: dict = defaultdict(list)
        for op in ops:
            by_layer[op[1]].append((0, op))
        with HookSet() as hs:
            for layer, lops in by_layer.items():
                hs.edit(p, "resid", layer, lambda h, lops=lops: _apply(h, lops))
            if keep and i == 0:
                for layer, poss in keep.items():
                    def sink(h, layer=layer, poss=tuple(poss)):
                        blk = h[0, list(poss)].detach().float().cpu()
                        for j, q in enumerate(poss):
                            kept[(layer, q)] = blk[j]
                    hs.read(p, "resid", layer, sink)
            logits, h = _last_hidden(p, x)
        out += _readouts(p, logits, h, cand)
    return out, kept
