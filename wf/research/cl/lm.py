"""CL scorer: the yes/no readout of an off-the-shelf chat model (notes/research/CL_design.md, section 4).

For a prompt rendered by the model's own chat template with the generation prompt (thinking off), the score is

    L = log p(Yes | prompt) - log p(No | prompt),   mass = p(Yes) + p(No),

read at the first reply position, with "Yes" and "No" the single tokens the template writes as the reply (LS's
tokenization gate, `wf.research.cl.encode`, copied from origin/research/paperA-legit-semantic).

Two batched paths, both checked against one-prompt-at-a-time scoring (`reference`) by the agreement criterion:
  * "prefix" (the causal anchors): W8LM's scorer (origin/research/W8LM, wf/research/w8lm/scorer.py; the functions
    below are copied from it): the prompts' shared prefix (system message and template header) is run once; each batch
    runs only its prompts' remaining tokens, right-padded, on a copy of that cache, with true positions;
  * "padded" (the vision-language checkpoints of the stronger roster, whose caches may not be plain attention caches):
    whole prompts, right-padded, each read at its own last token.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

from wf.research.cl import encode as E
from wf.research.cl.models import ROSTER


def _ids(x) -> list[int]:
    if hasattr(x, "input_ids"):
        x = x.input_ids
    elif hasattr(x, "keys") and "input_ids" in x:
        x = x["input_ids"]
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


# ------------------------------------------------------------------------------------------------ W8LM's prefix path


def _kv_pairs(cache) -> list:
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


def score_padded(model, seqs: list[list[int]], yes: int, no: int, device, bs: int = 8,
                 pad_id: int = 0) -> list[tuple[float, float]]:
    """Whole prompts, right-padded; each read at its own last real token (positions are unaffected by right padding)."""
    import torch
    out: list = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            T = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), T), pad_id, dtype=torch.long)
            att = torch.zeros((len(idx), T), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
                att[r, :len(seqs[i])] = 1
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            rows = torch.stack([logits[r, len(seqs[i]) - 1] for r, i in enumerate(idx)]).float()
            lp = torch.log_softmax(rows, dim=-1)
            for r, i in enumerate(idx):
                a, b = lp[r, yes].item(), lp[r, no].item()
                out[i] = (a - b, math.exp(a) + math.exp(b))
            del logits
    return out


def score_full(model, seq: list[int], yes: int, no: int, device) -> tuple[float, float]:
    """One prompt, whole, no cache, no padding: the reference."""
    import torch
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([seq], device=device)).logits
    lp = torch.log_softmax(logits[0, -1].float(), dim=-1)
    a, b = lp[yes].item(), lp[no].item()
    return a - b, math.exp(a) + math.exp(b)


# ------------------------------------------------------------------------------------------------ the scorer


@dataclass
class Scorer:
    tag: str
    device: str = "cuda"
    bs: int = 32
    load: bool = True
    stats: dict = field(default_factory=lambda: {"prompts": 0, "uncached": 0, "sec": 0.0, "tokens": 0})

    def __post_init__(self):
        from transformers import AutoTokenizer
        self.spec = ROSTER[self.tag]
        self.tok = AutoTokenizer.from_pretrained(self.spec.hf_id, revision=self.spec.revision)
        self.mode = "prefix" if self.spec.model_class == "causal" else "padded"
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.model, self.load_report = None, {}
        self.cands = None
        self._kv, self._prefix = None, None
        if self.load:
            self._load()

    def _load(self) -> None:
        import torch
        import transformers
        if self.spec.model_class == "image_text_to_text":
            from transformers import AutoModelForImageTextToText as Cls
        else:
            from transformers import AutoModelForCausalLM as Cls
        major = int(transformers.__version__.split(".")[0])
        kw = {"dtype" if major >= 5 else "torch_dtype": torch.bfloat16}
        self.model, info = Cls.from_pretrained(self.spec.hf_id, revision=self.spec.revision, device_map=self.device,
                                               output_loading_info=True, **kw)
        self.model.eval()
        missing = list(info.get("missing_keys") or [])
        unexpected = [k for k in (info.get("unexpected_keys") or [])
                      if not (self.spec.unexpected_keys_allowed and re.search(self.spec.unexpected_keys_allowed, k))]
        off = [n for n, p in self.model.named_parameters() if p.device.type != "cuda"]
        self.load_report = {"missing": missing[:10], "unexpected": unexpected[:10], "off_gpu": off[:10],
                            "transformers": transformers.__version__, "torch": torch.__version__}
        if missing or unexpected or off:
            raise SystemExit(f"{self.tag}: loading report not clean: {self.load_report}")
        self.torch_device = torch.device(self.device)

    def ids(self, msgs: list[dict]) -> list[int]:
        """The template's prompt ids (fast path; the tokenization gate checks it equals LS's encode on samples)."""
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            **self.spec.template_kwargs)
        if self.spec.gen_ending and not text.endswith(self.spec.gen_ending):
            raise SystemExit(f"{self.tag}: generation prompt does not end with the pinned ending")
        return _ids(self.tok(text, add_special_tokens=False))

    def tokenization_gate(self, sample: list[list[dict]]) -> dict:
        """LS's gate on the sample, and the fast path's ids equal to LS's encode on every sample prompt."""
        g = E.gate(self.tok, self.spec, sample)
        mism = 0
        if g["ok"]:
            self.cands = tuple(g["candidates"])
            for m in sample:
                ids, _ = E.encode(self.tok, self.spec, m, self.cands)
                mism += int(ids != self.ids(m))
        g["fast_path_mismatches"] = mism
        g["ok"] = bool(g["ok"] and mism == 0)
        return g

    def set_prefix(self, sample: list[list[dict]]) -> dict:
        if self.mode != "prefix":
            return {"mode": self.mode}
        seqs = [self.ids(m) for m in sample]
        pre = common_prefix(seqs)
        pre = pre[:max(0, min(len(pre), min(len(s) for s in seqs) - 1))]
        self._prefix = pre
        self._kv = prefix_kv(self.model, pre, self.torch_device) if pre and self.model is not None else None
        return {"mode": self.mode, "n_prefix_tokens": len(pre), "n_sample": len(seqs)}

    def score(self, msgs_list: list[list[dict]]) -> list[tuple[float, float]]:
        assert self.cands is not None, "run the tokenization gate first"
        t0 = time.time()
        seqs = [self.ids(m) for m in msgs_list]
        out: list = [None] * len(seqs)
        if self.mode == "prefix":
            assert self._prefix is not None, "set the prefix first"
            n = len(self._prefix)
            cached = [i for i, s in enumerate(seqs) if n and len(s) > n and s[:n] == self._prefix]
            if cached:
                res = score_suffixes(self.model, self._kv, n, [seqs[i][n:] for i in cached], *self.cands,
                                     self.torch_device, bs=self.bs, pad_id=self.pad_id)
                for i, r in zip(cached, res):
                    out[i] = r
            rest = [i for i in range(len(seqs)) if out[i] is None]
            for i in rest:
                out[i] = score_full(self.model, seqs[i], *self.cands, self.torch_device)
            self.stats["uncached"] += len(rest)
            self.stats["tokens"] += sum(len(seqs[i]) - n for i in cached) + sum(len(seqs[i]) for i in rest)
        else:
            out = score_padded(self.model, seqs, *self.cands, self.torch_device, bs=self.bs, pad_id=self.pad_id)
            self.stats["tokens"] += sum(len(s) for s in seqs)
        self.stats["prompts"] += len(seqs)
        self.stats["sec"] += time.time() - t0
        return out

    def reference(self, msgs_list: list[list[dict]]) -> list[tuple[float, float]]:
        return [score_full(self.model, self.ids(m), *self.cands, self.torch_device) for m in msgs_list]


def agreement(batched: list[tuple[float, float]], ref: list[tuple[float, float]]) -> dict:
    """Spearman correlation and median absolute difference of L between the batched path and the reference."""
    import numpy as np
    from scipy.stats import spearmanr
    a = np.array([x[0] for x in batched])
    b = np.array([x[0] for x in ref])
    return {"n": len(a), "spearman": float(spearmanr(a, b).statistic), "median_abs": float(np.median(np.abs(a - b))),
            "max_abs": float(np.max(np.abs(a - b)))}
