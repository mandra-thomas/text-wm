"""Workstream A: backbone loading and the forward passes shared by training and evaluation.

Logits are computed only at the positions that are read (the lm_head applied to selected hidden states), in float32
log-softmax, because the full 128k-vocabulary logits for every position would not fit. Sequences are batched with
right padding by length; batch composition is a deterministic function of the inputs.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

# The backbone is chosen by the environment variable A_BACKBONE (Workstream A2,
# notes/research/A2_second_backbone_design.md). Unset means Workstream A's backbone, with the same constants as before.
# max_len: the longest sequence the backbone was pretrained on; every forward pass refuses a longer one.
BACKBONES = {
    "llama3.1-8b": {"repo": "meta-llama/Llama-3.1-8B", "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
                    "lora_targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
                    "max_len": None},
    # Workstream C's pin (research/olmo_revisions.json, read 2026-12-03)
    "olmo2-7b": {"repo": "allenai/OLMo-2-1124-7B", "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
                 "lora_targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
                 "max_len": 4096},
}
DEFAULT_BACKBONE = "llama3.1-8b"
BACKBONE_KEY = os.environ.get("A_BACKBONE", DEFAULT_BACKBONE)
if BACKBONE_KEY not in BACKBONES:
    raise SystemExit(f"A_BACKBONE={BACKBONE_KEY!r} is not one of {sorted(BACKBONES)}")
BACKBONE = {"repo": BACKBONES[BACKBONE_KEY]["repo"], "revision": BACKBONES[BACKBONE_KEY]["revision"]}
LORA_TARGETS = BACKBONES[BACKBONE_KEY]["lora_targets"]
MAX_LEN = BACKBONES[BACKBONE_KEY]["max_len"]


def check_len(seqs: list[list[int]]) -> None:
    """Refuse sequences longer than the backbone's pretraining context (A2: OLMo 2 has 4,096 positions)."""
    if MAX_LEN is not None and seqs:
        n = max(len(s) for s in seqs)
        if n > MAX_LEN:
            raise SystemExit(f"a sequence of {n} tokens exceeds {BACKBONE['repo']}'s context of {MAX_LEN}")


def load_backbone(repo: str = BACKBONE["repo"], revision: str = BACKBONE["revision"]):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to("cuda")
    return tok, model


def parts(model):
    """(decoder returning hidden states, lm_head), through a PEFT wrapper if there is one."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    return inner.model, inner.lm_head


def pad(seqs: list[list[int]], value: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), value, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids.cuda(), mask.cuda()


def micro_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Indices grouped so that (rows x longest row) <= max_tokens, in order of length."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    out, cur, longest = [], [], 0
    for i in order:
        L = lengths[i]
        if cur and max(longest, L) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        out.append(cur)
    return out


def obs_nll(model, ids_list: list[list[int]], labels_list: list[list[int]],
            weights_list: list[list[float]] | None = None) -> tuple[torch.Tensor, int]:
    """Summed (weighted) next-token NLL over labelled positions, and their count (one micro-batch)."""
    check_len(ids_list)
    decoder, head = parts(model)
    ids, mask = pad(ids_list)
    labels = torch.full_like(ids, -100)
    weights = torch.zeros(ids.shape, dtype=torch.float32, device=ids.device)
    for i, lab in enumerate(labels_list):
        labels[i, : len(lab)] = torch.tensor(lab)
        if weights_list is not None:
            weights[i, : len(lab)] = torch.tensor(weights_list[i])
    h = decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    tgt = labels[:, 1:]
    sel = tgt != -100
    hs = h[:, :-1][sel]
    logits = head(hs).float()
    nll = F.cross_entropy(logits, tgt[sel], reduction="none")
    if weights_list is not None:
        nll = nll * weights[:, 1:][sel]
    return nll.sum(), int(sel.sum())


@torch.no_grad()
def read_logprobs(model, ids_list: list[list[int]], queries: list[list[tuple[int, int]]],
                  max_tokens: int = 24576) -> list[list[float]]:
    """For each sequence, the float32 log-probability of token `tid` at row `pos` (row k predicts token k+1), for
    every (pos, tid) in its query list. Only the queried rows go through the lm_head."""
    check_len(ids_list)
    decoder, head = parts(model)
    out: list[list[float]] = [[] for _ in ids_list]
    for mb in micro_batches([len(s) for s in ids_list], max_tokens):
        ids, mask = pad([ids_list[i] for i in mb])
        h = decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        for r, i in enumerate(mb):
            q = queries[i]
            if not q:
                continue
            pos = torch.tensor([p for p, _ in q], device=h.device)
            tid = torch.tensor([t for _, t in q], device=h.device)
            lp = torch.log_softmax(head(h[r, pos]).float(), dim=-1)
            out[i] = lp.gather(1, tid[:, None])[:, 0].tolist()
    return out


def logsumexp2(a: float, b: float) -> float:
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))
