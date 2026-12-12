"""W8LM scorer: the yes/no readout of an off-the-shelf chat model, batched, with the prompt's shared prefix (system
message and turn header) computed once and reused (notes/research/W8LM_design.md, section 4).

For a prompt rendered by the model's chat template with the generation prompt, the score is

    L = log p(Yes | prompt) - log p(No | prompt),

read at the first reply position, with "Yes" and "No" the single tokens the chat template writes as the assistant's
reply (X2's readout; `wf.families.template_reply`). `mass` = p(Yes) + p(No) checks that the model answers in the
format at all.

Prefix reuse. Every prompt begins with the same tokens (the system message and everything up to the history's task
line). Those are run through the model once; each batch then runs only its prompts' remaining tokens, right-padded,
on a copy of that cache, so every real token keeps its true position. A prompt that does not begin with the shared
tokens is scored whole (counted). `reference_scores` scores prompts one at a time with no cache and no padding; the
smoke compares the two on every model (gate criterion `agreement`), and a CPU test compares them on tiny random models
of all four architectures.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

# Pinned snapshots (the ICE cache holds exactly these; wf/constants.py and X2's pin for OLMo).
MODELS: dict[str, dict] = {
    "qwen3-8b": {"hf_id": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218",
                 "template_kwargs": {"enable_thinking": False},
                 "notes": "Thinking off; the template writes an empty think block before the reply (as X2)."},
    "llama3.1-8b": {"hf_id": "meta-llama/Llama-3.1-8B-Instruct", "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
                    "template_kwargs": {}, "notes": "The template's fixed date (26 Jul 2024) in the system header."},
    "olmo2-7b-instruct": {"hf_id": "allenai/OLMo-2-1124-7B-Instruct",
                          "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84", "template_kwargs": {},
                          "notes": "Native system turn (<|system|>)."},
    "mistral-7b-v0.3": {"hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
                        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71", "template_kwargs": {},
                        "notes": "The template writes the system message into the last (here the only) user turn."},
}
MODEL_ORDER = ("qwen3-8b", "llama3.1-8b", "olmo2-7b-instruct", "mistral-7b-v0.3")   # fixed before any score
YES, NO = "Yes", "No"


def _ids(x) -> list[int]:
    if hasattr(x, "input_ids"):
        x = x.input_ids
    if hasattr(x, "tolist"):
        x = x.tolist()
    if x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def common_prefix(seqs: list[list[int]]) -> list[int]:
    if not seqs:
        return []
    n = min(len(s) for s in seqs)
    first = seqs[0]
    k = 0
    while k < n and all(s[k] == first[k] for s in seqs):
        k += 1
    return first[:k]


# ------------------------------------------------------------------------------------------------ core (model only)


def _kv_pairs(cache) -> list:
    """(keys, values) per layer of a transformers cache, across the 4.x and 5.x cache layouts."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(k, v) for k, v in cache]


def _expanded_cache(kv: list, b: int):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k.expand(b, *k.shape[1:]).contiguous(), v.expand(b, *v.shape[1:]).contiguous(), i)
    return c


def prefix_kv(model, prefix: list[int], device):
    import torch
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
    return [(k.detach(), v.detach()) for k, v in _kv_pairs(out.past_key_values)]


def score_suffixes(model, kv, n_prefix: int, suffixes: list[list[int]], yes: int, no: int, device, bs: int = 32,
                   pad_id: int = 0) -> list[tuple[float, float]]:
    """(L, mass) for each prompt = prefix + suffix, with the prefix's cache `kv` (n_prefix tokens)."""
    import torch
    out: list = [None] * len(suffixes)
    order = sorted(range(len(suffixes)), key=lambda i: len(suffixes[i]))
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            Ls = max(len(suffixes[i]) for i in idx)
            ids = torch.full((len(idx), Ls), pad_id, dtype=torch.long)
            att = torch.zeros((len(idx), n_prefix + Ls), dtype=torch.long)
            att[:, :n_prefix] = 1
            last = []
            for r, i in enumerate(idx):
                n = len(suffixes[i])
                ids[r, :n] = torch.tensor(suffixes[i])
                att[r, n_prefix:n_prefix + n] = 1
                last.append(n - 1)
            keep = sorted(set(last))
            pos = {p: j for j, p in enumerate(keep)}
            ids, att = ids.to(device), att.to(device)
            cache = _expanded_cache(kv, len(idx))
            cpos = torch.arange(n_prefix, n_prefix + Ls, device=device)
            logits = model(input_ids=ids, attention_mask=att, past_key_values=cache, use_cache=True,
                           cache_position=cpos, position_ids=cpos.unsqueeze(0).expand(len(idx), -1),
                           logits_to_keep=torch.tensor(keep, device=device)).logits
            assert logits.shape[1] == len(keep), "the model ignored logits_to_keep"
            rows = torch.stack([logits[r, pos[last[r]]] for r in range(len(idx))]).float()
            lp = torch.log_softmax(rows, dim=-1)
            for r, i in enumerate(idx):
                a, b = lp[r, yes].item(), lp[r, no].item()
                out[i] = (a - b, math.exp(a) + math.exp(b))
            del cache, logits
    return out


def score_full(model, seq: list[int], yes: int, no: int, device) -> tuple[float, float]:
    """One prompt, whole, no cache, no padding: the reference."""
    import torch
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([seq], device=device)).logits
    lp = torch.log_softmax(logits[0, -1].float(), dim=-1)
    a, b = lp[yes].item(), lp[no].item()
    return a - b, math.exp(a) + math.exp(b)


# ------------------------------------------------------------------------------------------------ chat model


@dataclass
class ChatYesNo:
    tag: str
    device: str = "cuda"
    dtype: str = "bf16"
    bs: int = 32
    load: bool = True                    # False: tokenizer only (CPU checks of the prompts and the readout)
    stats: dict = field(default_factory=lambda: {"prompts": 0, "uncached": 0, "sec": 0.0, "tokens": 0})

    def __post_init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        m = MODELS[self.tag]
        self.hf_id, self.revision = m["hf_id"], m["revision"]
        self._tok = AutoTokenizer.from_pretrained(self.hf_id, revision=self.revision)
        self.torch_device = torch.device(self.device)
        self._model = None
        if self.load:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.hf_id, revision=self.revision, dtype=torch.bfloat16 if self.dtype == "bf16" else torch.float32)
            self._model.to(self.torch_device).eval()
        self.pad_id = self._tok.pad_token_id if self._tok.pad_token_id is not None else (self._tok.eos_token_id or 0)
        self.yes_no = None
        self._kv, self._prefix = None, None

    # the interface wf.families.template_reply uses
    def template_settings(self) -> dict:
        return {"enable_thinking": False, **MODELS[self.tag]["template_kwargs"]}

    def _encode(self, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                             **self.template_settings())
        return _ids(self._tok(text, add_special_tokens=False))

    def readout_check(self, sample_messages: list[list[dict]]) -> dict:
        """The tokens read: the template's rendering of the reply "Yes" and "No" (one token each), the same after
        every sample prompt. Records whether each equals the word tokenized alone (informative)."""
        from wf.families import TokenizationMismatch, template_reply
        problems, got = [], {}
        for w in (YES, NO):
            seen = set()
            for msgs in sample_messages:
                try:
                    r = template_reply(self, msgs, w)
                except TokenizationMismatch as e:
                    problems.append(f"{w}: {e}")
                    continue
                if len(r) != 1:
                    problems.append(f"{w!r} renders as {len(r)} tokens: {r}")
                seen.add(tuple(r))
            if len(seen) != 1:
                problems.append(f"{w!r} renders differently across prompts: {sorted(seen)}")
            got[w] = sorted(seen)
        alone = {w: _ids(self._tok(w, add_special_tokens=False)) for w in (YES, NO)}
        ok = not problems and got[YES] != got[NO]
        if ok:
            self.yes_no = (got[YES][0][0], got[NO][0][0])
        return {"ok": ok, "problems": problems[:20], "template_reply": {w: [list(x) for x in got[w]] for w in got},
                "alone": alone, "alone_equals_template": ok and all([alone[w]] == [list(x) for x in got[w]]
                                                                     for w in (YES, NO)),
                "n_prompts": len(sample_messages)}

    def set_prefix(self, sample_messages: list[list[dict]]) -> dict:
        """The shared prefix: the longest common token prefix of the sample prompts, less one token (so every prompt
        keeps at least one token of its own). Its cache is computed once."""
        seqs = [self._encode(m) for m in sample_messages]
        pre = common_prefix(seqs)
        pre = pre[:max(0, min(len(pre), min(len(s) for s in seqs) - 1))]
        self._prefix = pre
        self._kv = prefix_kv(self._model, pre, self.torch_device) if pre and self._model is not None else None
        return {"n_prefix_tokens": len(pre), "n_sample": len(seqs), "median_prompt_tokens": sorted(map(len, seqs))[len(seqs) // 2]}

    def score(self, msgs_list: list[list[dict]]) -> list[tuple[float, float]]:
        assert self.yes_no is not None and self._prefix is not None
        t0 = time.time()
        seqs = [self._encode(m) for m in msgs_list]
        n = len(self._prefix)
        cached = [i for i, s in enumerate(seqs) if n and len(s) > n and s[:n] == self._prefix]
        cset = set(cached)
        out: list = [None] * len(seqs)
        if cached:
            res = score_suffixes(self._model, self._kv, n, [seqs[i][n:] for i in cached], *self.yes_no,
                                 self.torch_device, bs=self.bs, pad_id=self.pad_id)
            for i, r in zip(cached, res):
                out[i] = r
        for i in range(len(seqs)):
            if i not in cset:
                out[i] = score_full(self._model, seqs[i], *self.yes_no, self.torch_device)
        self.stats["prompts"] += len(seqs)
        self.stats["uncached"] += len(seqs) - len(cached)
        self.stats["tokens"] += sum(len(s) - (n if i in cset else 0) for i, s in enumerate(seqs))
        self.stats["sec"] += time.time() - t0
        return out

    def reference_scores(self, msgs_list: list[list[dict]]) -> list[tuple[float, float]]:
        return [score_full(self._model, self._encode(m), *self.yes_no, self.torch_device) for m in msgs_list]

    def close(self) -> None:
        import gc

        import torch
        self._model = None
        self._kv = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
