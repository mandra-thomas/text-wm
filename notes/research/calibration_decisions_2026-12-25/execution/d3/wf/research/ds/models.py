"""Unified serve2 model roster, tokenization gate, and prefix-cached float32-head scorer for DS-R.

All 7 Paper A models run under one stack (`serve2`: torch 2.14.1+cu126, transformers 5.23.0) with their pinned HF
revisions, chat templates (thinking off), and exact Yes/No first-reply-token readout (mirroring `wf/research/ls/models.py`,
`wf/research/ls/encode.py`, and `wf/research/bg/score.py`).

KV-prefix caching is BPE-safe and self-verifying:
- Every query is rendered and tokenized in full first; the shared prefix is the longest common token-id prefix `P`
  across all queries of a `(state, condition)` group (always leaving >=1 suffix token).
- Before scoring any non-smoke state, `verify_prefix_cache()` compares cached vs uncached full-sequence log-odds across
  multiple queries sharing a prefix; if `crop()` is unsupported or `max_abs_diff >= CACHE_TOL` (0.02 nats), prefix
  caching is automatically disabled for that model and recorded in `run_meta`.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

CANDIDATES = ("Yes", "No")
QWEN_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
CACHE_TOL = 0.02        # nats: max allowed |L_cached - L_uncached| on smoke check
HEAD_TOL_MAX = 1.0      # nats: float32 head vs native bf16 logits
HEAD_TOL_MEDIAN = 0.3
GRID = 64               # round stored L to 1/64 nat (raw L_raw also stored)


@dataclass(frozen=True)
class Spec:
    tag: str
    hf_id: str
    revision: str
    tier: str                           # "anchor" | "stronger"
    weights: str                        # "shared" (ICE hfcache) | "local" (node-local manifest download)
    gpu_min_gb: int
    model_class: str = "causal"         # "causal" | "image_text_to_text"
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    gen_ending: str = ""
    generation_suffix: str = ""
    unexpected_keys_allowed: str = ""
    params_b: float = 0.0

    def record(self) -> dict[str, Any]:
        return asdict(self)


ROSTER: dict[str, Spec] = {
    "qwen3-8b": Spec(
        "qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
        "anchor", "shared", 24, template_kwargs={"enable_thinking": False},
        gen_ending=QWEN_OFF, params_b=8.19,
    ),
    "llama3.1-8b": Spec(
        "llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659",
        "anchor", "shared", 24,
        gen_ending="<|start_header_id|>assistant<|end_header_id|>\n\n", params_b=8.03,
    ),
    "mistral-7b-v0.3": Spec(
        "mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "anchor", "shared", 24, gen_ending="[/INST]", params_b=7.25,
    ),
    "olmo2-7b": Spec(
        "olmo2-7b", "allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "anchor", "shared", 24, gen_ending="<|assistant|>\n", params_b=7.30,
    ),
    "qwen3.5-9b": Spec(
        "qwen3.5-9b", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "stronger", "local", 24, model_class="image_text_to_text",
        template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF,
        unexpected_keys_allowed=r"^mtp\.", params_b=9.41,
    ),
    "qwen3.8-27b": Spec(
        "qwen3.8-27b", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "stronger", "local", 76, model_class="image_text_to_text",
        template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF,
        unexpected_keys_allowed=r"^mtp\.", params_b=27.36,
    ),
    "gemma4-31b-it": Spec(
        "gemma4-31b-it", "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "stronger", "local", 76, model_class="image_text_to_text",
        gen_ending="<|turn>model\n<|channel>thought\n<channel|>",
        generation_suffix="<|channel>thought\n<channel|>", params_b=31.27,
    ),
}
ANCHORS = tuple(t for t, s in ROSTER.items() if s.tier == "anchor")
STRONGER = tuple(t for t, s in ROSTER.items() if s.tier == "stronger")


def _ids(x: Any) -> list[int]:
    if hasattr(x, "keys") and "input_ids" in x:
        x = x["input_ids"]
    if hasattr(x, "tolist"):
        x = x.tolist()
    if x and isinstance(x[0], list):
        x = x[0]
    return [int(v) for v in x]


def render(tok: Any, spec: Spec, messages: list[dict], add_generation_prompt: bool = True) -> tuple[list[int], str]:
    ids = _ids(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt,
                                       **spec.template_kwargs))
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                   **spec.template_kwargs)
    return ids, text


def reply_token(tok: Any, spec: Spec, messages: list[dict], reply: str) -> int:
    """First reply token as the chat template renders an assistant reply (system message omitted for Mistral)."""
    convo = [m for m in messages if m["role"] != "system"]
    prompt, ptext = render(tok, spec, convo)
    if spec.generation_suffix:
        if not ptext.endswith(spec.generation_suffix):
            raise SystemExit(f"{spec.tag}: generation prompt does not end with {spec.generation_suffix!r}")
        cut = _ids(tok(spec.generation_suffix, add_special_tokens=False))
        if prompt[-len(cut):] != cut:
            raise SystemExit(f"{spec.tag}: generation suffix not at end of prompt ids")
        prompt = prompt[: -len(cut)]
    full, _ = render(tok, spec, convo + [{"role": "assistant", "content": reply}], add_generation_prompt=False)
    if full[: len(prompt)] != prompt:
        raise SystemExit(f"{spec.tag}: reply conversation does not start with generation prompt")
    tail = full[len(prompt):]
    sp = set(getattr(tok, "all_special_ids", []) or [])
    end = next((i for i, x in enumerate(tail) if x in sp), len(tail))
    tail = tail[:end]
    if len(tail) != 1:
        raise SystemExit(f"{spec.tag}: reply {reply!r} is {len(tail)} tokens: {tail}")
    if tok.decode(tail).strip() != reply:
        raise SystemExit(f"{spec.tag}: reply token decodes to {tok.decode(tail)!r}, not {reply!r}")
    return tail[0]


def encode(tok: Any, spec: Spec, messages: list[dict], cands: tuple[int, int] | None = None,
           ) -> tuple[list[int], tuple[int, int]]:
    ids, text = render(tok, spec, messages)
    if spec.gen_ending and not text.endswith(spec.gen_ending):
        raise SystemExit(f"{spec.tag}: prompt ends with {text[-60:]!r}, expected {spec.gen_ending!r}")
    if _ids(tok(text, add_special_tokens=False)) != ids:
        raise SystemExit(f"{spec.tag}: template ids differ from re-tokenization of rendered text")
    if cands is None:
        cands = (reply_token(tok, spec, messages, CANDIDATES[0]), reply_token(tok, spec, messages, CANDIDATES[1]))
        if cands[0] == cands[1]:
            raise SystemExit(f"{spec.tag}: Yes and No share a token id")
    return ids, cands


def common_prefix_len(seqs: list[list[int]]) -> int:
    """Longest common token-id prefix across `seqs`, always leaving >=1 suffix token in every sequence."""
    if len(seqs) < 2:
        return 0
    limit = min(len(s) for s in seqs) - 1
    if limit <= 0:
        return 0
    first = seqs[0]
    k = 0
    while k < limit:
        tok_id = first[k]
        if all(s[k] == tok_id for s in seqs[1:]):
            k += 1
        else:
            break
    return k


def round_grid(x: float) -> float:
    return round(x * GRID) / GRID


class Float32Head:
    """Exact float32 output-head logits from the bf16 body's last hidden state, with optional KV-prefix caching."""

    def __init__(self, model: Any):
        import torch

        self.torch = torch
        self.model = model
        self.device = next(model.parameters()).device
        head = model.get_output_embeddings()
        self.weight = head.weight.detach().to(torch.float32)
        self.bias = head.bias.detach().to(torch.float32) if getattr(head, "bias", None) is not None else None
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        self.cap = getattr(cfg, "final_logit_softcapping", None)
        self.hidden = None
        head.register_forward_pre_hook(lambda _m, args: setattr(self, "hidden", args[0]))

    def _log_softmax_last(self) -> Any:
        t = self.torch
        z = self.hidden[0, -1].to(t.float32) @ self.weight.T
        if self.bias is not None:
            z = z + self.bias
        if self.cap:
            z = self.cap * t.tanh(z / self.cap)
        return t.log_softmax(z, dim=-1)

    def score_full(self, ids: list[int]) -> tuple[Any, Any]:
        """Uncached single-sequence forward pass -> (fp32-head log_probs, native logits)."""
        t = self.torch
        self.hidden = None
        with t.no_grad():
            x = t.tensor([ids], device=self.device)
            native = self.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            lp = self._log_softmax_last()
            return lp, native

    def score_group_cached(self, seqs: list[list[int]]) -> list[Any]:
        """Score a group of sequences sharing a long token-id prefix using one prefix forward pass."""
        t = self.torch
        plen = common_prefix_len(seqs)
        if plen < 16:
            return [self.score_full(s)[0] for s in seqs]
        prefix_ids = seqs[0][:plen]
        with t.no_grad():
            px = t.tensor([prefix_ids], device=self.device)
            pout = self.model(input_ids=px, use_cache=True)
            base_cache = pout.past_key_values
            can_crop = hasattr(base_cache, "crop")
            out: list[Any] = []
            for s in seqs:
                suf = s[plen:]
                sx = t.tensor([suf], device=self.device)
                cache = base_cache if can_crop else copy.deepcopy(base_cache)
                self.hidden = None
                self.model(input_ids=sx, past_key_values=cache, use_cache=True, logits_to_keep=1)
                out.append(self._log_softmax_last())
                if can_crop:
                    # transformers>=5 DynamicCache.crop expects a *negative* count of tokens to remove
                    # (positive absolute lengths raise). Restore the shared prefix after each suffix.
                    base_cache.crop(-len(suf))
            return out


class DSRModel:
    """Loaded DS-R world model (or deterministic mock when WF_MOCK_SCORE=1)."""

    def __init__(self, tag: str, mock: bool | None = None, mock_goal_shift: float = 0.0, mock_ctrl_shift: float = 0.0):
        if tag not in ROSTER:
            raise ValueError(f"unknown model tag {tag!r}; expected one of {sorted(ROSTER)}")
        self.tag = tag
        self.spec = ROSTER[tag]
        self.mock = (os.environ.get("WF_MOCK_SCORE", "0") == "1") if mock is None else mock
        self.mock_goal_shift = mock_goal_shift
        self.mock_ctrl_shift = mock_ctrl_shift
        self._model = self._tok = self._head = None
        self.cands: tuple[int, int] | None = None
        self.use_prefix_cache = True
        self.loading_info: dict[str, Any] = {}

    def load(self) -> None:
        if self.mock or self._model is not None:
            return
        import torch
        import transformers
        from transformers import AutoTokenizer

        major = int(transformers.__version__.split(".")[0])
        if major < 5:
            raise RuntimeError(f"DS-R requires serve2 (transformers>=5); got {transformers.__version__}")
        self._tok = AutoTokenizer.from_pretrained(self.spec.hf_id, revision=self.spec.revision)
        if self.spec.model_class == "image_text_to_text":
            from transformers import AutoModelForImageTextToText as Cls
        else:
            from transformers import AutoModelForCausalLM as Cls
        self._model, info = Cls.from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, device_map="cuda",
            dtype=torch.bfloat16, output_loading_info=True,
        )
        self._model.eval()
        missing = list(info.get("missing_keys") or [])
        unexpected = [
            k for k in (info.get("unexpected_keys") or [])
            if not (self.spec.unexpected_keys_allowed and re.search(self.spec.unexpected_keys_allowed, k))
        ]
        off_gpu = [n for n, p in self._model.named_parameters() if p.device.type != "cuda"]
        if missing or unexpected or off_gpu:
            raise RuntimeError(f"{self.tag}: load check failed: missing={missing[:5]}, unexpected={unexpected[:5]}, "
                               f"off_gpu={off_gpu[:5]}")
        loaded = getattr(self._model.config, "_commit_hash", None)
        if loaded is not None and loaded != self.spec.revision:
            raise RuntimeError(f"{self.tag}: loaded {loaded}, pinned {self.spec.revision}")
        self._head = Float32Head(self._model)
        self.loading_info = {
            "missing": len(missing),
            "unexpected_ignored": len(info.get("unexpected_keys") or []),
            "commit_hash": loaded or self.spec.revision,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }

    def g0_check(self, sample_groups: list[list[list[dict]]]) -> dict[str, Any]:
        """Run tokenization, head-consistency, and prefix-cache equivalence checks on smoke groups."""
        if self.mock:
            self.cands = (1, 0)
            return {"ok": True, "mock": True, "use_prefix_cache": True}
        assert self._tok is not None and self._head is not None
        seen: set[tuple[int, int]] = set()
        encoded_groups: list[list[list[int]]] = []
        head_diffs: list[float] = []
        for grp in sample_groups:
            egs = []
            for msgs in grp:
                ids, c = encode(self._tok, self.spec, msgs)
                seen.add(c)
                egs.append(ids)
            encoded_groups.append(egs)
        if len(seen) != 1:
            raise SystemExit(f"{self.tag}: G0 failed — inconsistent Yes/No token ids: {sorted(seen)}")
        self.cands = next(iter(seen))
        yes_id, no_id = self.cands

        # Head check + prefix cache equivalence check on first 2 groups (up to 16 queries total)
        cache_diffs: list[float] = []
        cache_err: str | None = None
        for egs in encoded_groups[:2]:
            sub = egs[:8]
            uncached_L = []
            for ids in sub:
                lp, nat = self._head.score_full(ids)
                L_fp32 = float((lp[yes_id] - lp[no_id]).item())
                L_nat = float((nat[yes_id] - nat[no_id]).item())
                head_diffs.append(abs(L_fp32 - L_nat))
                uncached_L.append(L_fp32)
            try:
                cached_lps = self._head.score_group_cached(sub)
                for lp_c, L_u in zip(cached_lps, uncached_L):
                    L_c = float((lp_c[yes_id] - lp_c[no_id]).item())
                    cache_diffs.append(abs(L_c - L_u))
            except Exception as exc:
                cache_err = f"{type(exc).__name__}: {exc}"
                self.use_prefix_cache = False
                break

        head_ok = bool(head_diffs) and max(head_diffs) <= HEAD_TOL_MAX and statistics.median(head_diffs) <= HEAD_TOL_MEDIAN
        cache_ok = cache_err is None and bool(cache_diffs) and max(cache_diffs) < CACHE_TOL
        if not cache_ok:
            self.use_prefix_cache = False
        return {
            "ok": head_ok,
            "candidates": list(self.cands),
            "candidate_text": [self._tok.decode([x]) for x in self.cands],
            "head_check": {"n": len(head_diffs), "max": round(max(head_diffs), 6),
                           "median": round(statistics.median(head_diffs), 6), "ok": head_ok},
            "prefix_cache": {"enabled": self.use_prefix_cache, "ok": cache_ok, "error": cache_err,
                             "n": len(cache_diffs),
                             "max_abs_diff": round(max(cache_diffs), 6) if cache_diffs else None},
        }

    def score_group(self, messages_list: list[list[dict]], meta_list: list[dict] | None = None) -> list[dict[str, Any]]:
        """Score a group of queries that share a `(state, condition)` prefix."""
        if self.mock:
            out = []
            for i, msgs in enumerate(messages_list):
                meta = (meta_list[i] if meta_list else {})
                p_ref = float(meta.get("p_ref", 0.1))
                p_ref = min(0.995, max(0.005, p_ref))
                base = math.log(p_ref / (1.0 - p_ref))
                h = int(hashlib.sha256(f"{self.tag}|{msgs[-1]['content']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                noise = (h - 0.5) * 0.4
                cond = meta.get("cond", "blind")
                probe = meta.get("probe", "goal")
                shift = 0.0
                if cond == "aware":
                    shift = self.mock_goal_shift if probe == "goal" else self.mock_ctrl_shift
                elif cond == "exist_neutral" and probe == "goal":
                    shift = 0.6
                L_raw = base + noise + shift
                out.append({"L_raw": round(L_raw, 6), "L": round_grid(L_raw), "lp_yes": None, "lp_no": None,
                            "n_tok": len(msgs[-1]["content"]) // 4})
            return out

        assert self._tok is not None and self._head is not None and self.cands is not None
        yes_id, no_id = self.cands
        seqs = [encode(self._tok, self.spec, m, self.cands)[0] for m in messages_list]
        if self.use_prefix_cache and len(seqs) >= 2:
            lps = self._head.score_group_cached(seqs)
        else:
            lps = [self._head.score_full(s)[0] for s in seqs]
        out = []
        for s, lp in zip(seqs, lps):
            ly = float(lp[yes_id].item())
            ln = float(lp[no_id].item())
            L_raw = ly - ln
            if not math.isfinite(L_raw):
                raise RuntimeError(f"{self.tag}: non-finite log-odds {L_raw}")
            out.append({"L_raw": round(L_raw, 6), "L": round_grid(L_raw), "lp_yes": round(ly, 6),
                        "lp_no": round(ln, 6), "n_tok": len(s)})
        return out
