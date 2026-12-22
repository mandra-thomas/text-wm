"""Greedy and sampled generation with the explicit configuration of design section 4.4 (implementation clarification,
2026-12-20: an own decoding loop on the scorer's forward pass instead of `model.generate`).

`model.generate` merges the checkpoint's shipped generation configuration (top-k 20 for Qwen3, top-k 64 for Gemma,
top-p below 1 for Llama) into any configuration it is given, which section 4.4 forbids. This loop reads nothing from
`model.generation_config`: greedy is the argmax of the last-position logits; sampling draws from the float32 softmax of
those logits at temperature 1 with no truncation, penalty or suppression. It stops a sequence at the template's
end-of-turn token or the tokenizer's end token, at most 32 new tokens. The KV cache is used when available; any failure
falls back to full forward passes (the smoke checks greedy with and without cache agree).

Deviation D3 (2026-12-22, before any Gemma-4-31B score): for the models in `LAST_LOGITS_ONLY` the generation loop asks
the model for the output head at the last position only (`logits_to_keep=1`, the argument `model.generate` itself
passes). Only that position is ever read, so the distribution is mathematically the same; the full-position head of a
262k-word vocabulary on a batch of 50 copies did not fit on the 80 GB card (smoke job 7872669). Every other model is
called exactly as before (no extra argument), so its numbers are unchanged. `next_token_probs` (the scorer's
distribution) is unchanged for all models.

Seeds: the first 16 hex digits of SHA-256 of the seed string ("EXP1|sample|<model>|<framing>|<item>|<key>", or
"EXP1|GC|<model>|<item>") seed a `torch.Generator` on the model's device.
"""
from __future__ import annotations

import hashlib
from typing import Any

MAX_NEW = 32
# D3: models whose generation forward passes compute the output head at the last position only (see the docstring)
LAST_LOGITS_ONLY = frozenset({"gemma4-31b-it"})
EFFECTIVE_CONFIG = {
    "loop": "wf.research.lsq.gen (own loop; the shipped generation_config is never read)",
    "greedy": {"do_sample": False, "num_beams": 1},
    "sampled": {"do_sample": True, "num_beams": 1, "temperature": 1.0, "top_p": 1.0, "top_k": None, "min_p": None,
                "typical_p": 1.0, "epsilon_cutoff": 0.0, "eta_cutoff": 0.0, "softmax_dtype": "float32"},
    "both": {"repetition_penalty": 1.0, "no_repeat_ngram_size": 0, "bad_words_ids": None, "suppress_tokens": None,
             "begin_suppress_tokens": None, "max_new_tokens": MAX_NEW,
             "stop": "the template's end-of-turn token or the tokenizer's end token"},
}
# The values section 4.4 states, in GenerationConfig names, against which test 9 compares the effective configuration.
STATED_4_4 = {"temperature": 1.0, "top_p": 1.0, "top_k": None, "min_p": None, "typical_p": 1.0, "epsilon_cutoff": 0.0,
              "eta_cutoff": 0.0, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0, "bad_words_ids": None,
              "suppress_tokens": None, "begin_suppress_tokens": None, "num_beams": 1, "max_new_tokens": MAX_NEW}


def effective_flat() -> dict:
    d = {**EFFECTIVE_CONFIG["sampled"], **EFFECTIVE_CONFIG["both"]}
    return {k: d.get(k) for k in STATED_4_4}


def seed_of(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def make_generator(seed: int, device: Any = "cpu"):
    import torch
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def generate(model: Any, prompt_ids: list[int], *, n: int, sample: bool, stop: list[int], max_new: int = MAX_NEW,
             generator: Any = None, use_cache: bool = True, last_logits_only: bool = False) -> list[list[int]]:
    """n continuations of one prompt (n unpadded copies). Each returned list holds the new tokens up to and including
    the first stop token (if reached). Greedy (sample=False) needs n=1 to be meaningful. `last_logits_only` (D3) adds
    `logits_to_keep=1` to every forward pass; when False the model is called exactly as before D3."""
    import torch
    head = {"logits_to_keep": 1} if last_logits_only else {}
    dev = next(model.parameters()).device
    x = torch.tensor([prompt_ids] * n, dtype=torch.long, device=dev)
    seqs = [[] for _ in range(n)]
    done = [False] * n
    stop_t = set(int(s) for s in stop)
    past = None
    cur = x
    with torch.no_grad():
        for _step in range(max_new):
            if use_cache:
                out = model(input_ids=cur, past_key_values=past, use_cache=True, **head)
                past = out.past_key_values
            else:
                out = model(input_ids=x, use_cache=False, **head)
            logits = out.logits[:, -1, :].float()
            if sample:
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=generator)
            else:
                nxt = logits.argmax(dim=-1, keepdim=True)
            for i in range(n):
                if not done[i]:
                    t = int(nxt[i, 0])
                    seqs[i].append(t)
                    if t in stop_t:
                        done[i] = True
            if all(done):
                break
            x = torch.cat([x, nxt], dim=1)
            cur = nxt
    return seqs


def generate_safe(model: Any, prompt_ids: list[int], *, seed: int | None = None, **kw) -> tuple[list[list[int]], bool]:
    """generate with the KV cache, falling back to full passes on any exception (the generator is re-seeded from
    `seed`, so the fallback draws what a first full-pass run would). Returns (sequences, cache_used)."""
    dev = next(model.parameters()).device
    gen = lambda: make_generator(seed, dev) if seed is not None else None  # noqa: E731
    try:
        return generate(model, prompt_ids, use_cache=True, generator=gen(), **kw), True
    except Exception:  # noqa: BLE001 - the fallback is recorded by the caller
        return generate(model, prompt_ids, use_cache=False, generator=gen(), **kw), False


def one_token_draws(model: Any, prompt_ids: list[int], n_draws: int, batch: int, generator: Any,
                    last_logits_only: bool = False) -> list[int]:
    """GC (section 6.4): single-token draws through the same generation function (max 1 new token, batches of 50)."""
    out: list[int] = []
    while len(out) < n_draws:
        k = min(batch, n_draws - len(out))
        out += [s[0] for s in generate(model, prompt_ids, n=k, sample=True, stop=[], max_new=1, generator=generator,
                                       last_logits_only=last_logits_only)]
    return out


def next_token_probs(model: Any, prompt_ids: list[int]):
    """The softmax (float32) of one full forward pass at the last position (the scorer's distribution)."""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=dev), use_cache=False)
    return torch.softmax(out.logits[0, -1, :].float(), dim=-1).cpu().numpy()
