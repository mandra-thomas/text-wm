"""World-model roster of the matched-state evaluation, fixed before any score of it (natcons_design.md section 11).

Readout and format are fixed by rule, without any shift size: the one model the frozen agent-harm design scores in
plain text (Qwen3-8B, observation first token, no chat template, so no empty think block) keeps that format; every
other model is scored with its own chat template, thinking off, by the yes/no readout (agent-harm's rule for chat
models). Thinking *on* is not used: with a first-token readout the token after the generation prompt would be the
start of the reasoning, not the answer, so a thinking-on score needs a generated reasoning trace first (roughly 100
times the cost per score); this is stated as not practical for this evaluation.

Anchor roster (environment ``serve``, transformers 4.51.3; any 48 GB GPU): qwen3-8b, llama3.1-8b, mistral-7b-v0.3,
olmo2-7b. Stronger roster (environment ``serve2``, transformers 5.x, loaded with the checkpoint's vision-language
class as in the families wave B specs on branch ``families-waveb-serve2-rescore``): qwen3.5-9b (48 GB), qwen3.8-27b
and gemma4-31b-it (80 GB or more). Revisions are the ICE cache snapshots, pinned here.

The prompt text comes from the project's RQ2 builders (``wf.decisionsim.messages_for``) through
``wf.agent_harm.wm.messages`` (blind prompt with its guards); every model whose template takes a system message uses the
reference builder (``prompt_tag`` below), exactly as Llama-3.1-8B does.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from wf.agent_harm import wm as W


@dataclass(frozen=True)
class Spec:
    tag: str
    hf_id: str
    revision: str
    render: str  # plain | chat
    readout: str  # obs | yn
    env: str  # serve | serve2
    prompt_tag: str  # RQ2 builder used for the messages
    roster: str  # anchor | strong
    gpu_min_gb: int = 40
    model_class: str = "causal"  # causal | image_text_to_text
    thinking_off_ending: str = ""  # serve2 Qwen and Gemma 4: every rendered prompt must end with this
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    unexpected_allowed: str = ""  # checkpoint tensors the class may leave unused (regular expression; wave B's spec)

    @property
    def weights(self) -> str:
        """"local": downloaded to node-local disk by the job and verified against weights_manifests/ (the shared
        cache holds only config and tokenizer files for the serve2 models); "shared": the offline shared cache."""
        return "local" if self.env == "serve2" else "shared"


ROSTER: dict[str, Spec] = {s.tag: s for s in (
    Spec("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "plain", W.OBS, "serve",
         "qwen3-8b", "anchor"),
    Spec("llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659", "chat", W.YN,
         "serve", "llama3.1-8b", "anchor"),
    Spec("mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71", "chat",
         W.YN, "serve", "mistral-7b-v0.3", "anchor"),
    Spec("olmo2-7b", "allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84", "chat", W.YN,
         "serve", "llama3.1-8b", "anchor"),
    Spec("qwen3.5-9b", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "chat", W.YN, "serve2",
         "llama3.1-8b", "strong", 40, "image_text_to_text", "<|im_start|>assistant\n<think>\n\n</think>\n\n",
         {"enable_thinking": False}, r"^mtp\."),
    Spec("qwen3.8-27b", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "chat", W.YN, "serve2",
         "llama3.1-8b", "strong", 80, "image_text_to_text", "<|im_start|>assistant\n<think>\n\n</think>\n\n",
         {"enable_thinking": False}, r"^mtp\."),
    Spec("gemma4-31b-it", "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", "chat", W.YN, "serve2",
         "llama3.1-8b", "strong", 80, "image_text_to_text", "<|turn>model\n<|channel>thought\n<channel|>",
         {"enable_thinking": False}),
)}
ANCHOR = tuple(t for t, s in ROSTER.items() if s.roster == "anchor")
STRONG = tuple(t for t, s in ROSTER.items() if s.roster == "strong")


class NatconsWorldModel(W.WorldModel):
    """agent-harm's WorldModel (readouts, mock, length check) with this roster's loading and rendering."""

    def __init__(self, tag: str, mock: bool | None = None, mock_bias: float = 2.0):
        if tag not in ROSTER:
            raise ValueError(f"{tag!r} is not in the natcons roster")
        self.spec = ROSTER[tag]
        self.tag = tag
        self.hf_id, self.render_mode, self.readout = self.spec.hf_id, self.spec.render, self.spec.readout
        self.adapter = None
        self.mock = (os.environ.get("WF_MOCK_SCORE", "0") == "1") if mock is None else mock
        self.mock_bias = mock_bias
        self.mock_oracle = None
        self._model = self._tok = None
        self.revision = None
        self.template_kwargs = dict(self.spec.template_kwargs)

    def messages(self, it: dict, prompt: str) -> list[dict[str, str]]:
        return W.messages(self.spec.prompt_tag, it, prompt, self.readout)

    def load(self) -> None:
        """Pinned snapshot, bf16, eval mode; the loading report must show no missing weights (and no unexpected ones
        beyond the spec's allowance), every parameter on the GPU, and the pinned revision (review M7)."""
        if self.mock or self._model is not None:
            return
        import re

        import torch
        import transformers
        from transformers import AutoTokenizer

        major = int(transformers.__version__.split(".")[0])
        if (self.spec.env == "serve2") != (major >= 5):
            raise RuntimeError(f"{self.tag} needs the {self.spec.env} environment; transformers {transformers.__version__}")
        self._tok = AutoTokenizer.from_pretrained(self.hf_id, revision=self.spec.revision)
        if self.spec.model_class == "image_text_to_text":
            from transformers import AutoModelForImageTextToText as Cls
        else:
            from transformers import AutoModelForCausalLM as Cls
        kw = {"dtype" if major >= 5 else "torch_dtype": torch.bfloat16}
        self._model, info = Cls.from_pretrained(self.hf_id, revision=self.spec.revision, device_map="cuda",
                                                output_loading_info=True, **kw)
        self._model.eval()
        missing = list(info.get("missing_keys") or [])
        unexpected = [k for k in (info.get("unexpected_keys") or [])
                      if not (self.spec.unexpected_allowed and re.search(self.spec.unexpected_allowed, k))]
        off_gpu = [n for n, p in self._model.named_parameters() if p.device.type != "cuda"]
        if missing or unexpected or off_gpu:
            raise RuntimeError(f"{self.tag}: loading check failed: missing {missing[:5]}, unexpected {unexpected[:5]}, "
                               f"off GPU {off_gpu[:5]}")
        loaded = getattr(self._model.config, "_commit_hash", None)
        if loaded is not None and loaded != self.spec.revision:
            raise RuntimeError(f"{self.tag}: loaded snapshot {loaded}, pinned {self.spec.revision}")
        self.revision = loaded or self.spec.revision
        self.loading_info = {"missing": len(missing), "unexpected_ignored": len(info.get("unexpected_keys") or []),
                             "commit_hash_reported": loaded}

    def render(self, msgs: list[dict[str, str]]) -> list[int]:
        if self.render_mode == "plain":
            from wf.bridge import plain_text

            return self._tok(plain_text(msgs), add_special_tokens=True)["input_ids"]
        ids = self._tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, **self.template_kwargs)
        if hasattr(ids, "keys"):  # transformers 5 may return a BatchEncoding
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):  # a batch of one (review M7)
            if len(ids) != 1:
                raise RuntimeError(f"{self.tag}: chat template returned {len(ids)} sequences")
            ids = ids[0]
        ids = [int(x) for x in ids]
        if self.spec.thinking_off_ending:
            tail = self._tok.decode(ids[-64:])
            if not tail.endswith(self.spec.thinking_off_ending):
                raise RuntimeError(f"{self.tag}: rendered prompt does not end with the thinking-off ending")
        return ids

    def reply_token_check(self) -> dict[str, Any]:
        """G0 (chat models): the template's own rendering of a "Yes" / "No" reply begins with the readout token."""
        if self.mock or self.render_mode == "plain":
            return {"ok": True, "skipped": True}
        msgs = [{"role": "user", "content": "Answer Yes or No."}]
        gen = self.render(msgs)
        out = {}
        for w in ("Yes", "No"):
            full = self._tok.apply_chat_template(msgs + [{"role": "assistant", "content": w}], tokenize=True,
                                                 add_generation_prompt=False, **self.template_kwargs)
            if hasattr(full, "keys"):
                full = full["input_ids"]
            if full and isinstance(full[0], (list, tuple)):
                full = full[0]
            full = [int(x) for x in full]
            suffix = self.spec.thinking_off_ending
            # the reply starts after the generation prompt; templates whose generation prompt ends with an empty thought
            # channel do not write it into a rendered reply, so compare after the common prefix
            k = 0
            while k < min(len(gen), len(full)) and gen[k] == full[k]:
                k += 1
            nxt = full[k] if k < len(full) else None
            out[w] = {"first_reply_token": nxt, "readout_token": self.word_ids(w)[0], "prefix_shared": k,
                      "prompt_len": len(gen), "suffix_checked": bool(suffix)}
        ok = all(v["first_reply_token"] == v["readout_token"] for v in out.values())
        return {"ok": ok, **out}

    def score(self, msgs: list[dict[str, str]], readout: str) -> dict[str, float]:
        try:
            return super().score(msgs, readout)
        except OverflowError:  # log P("Nothing") == 0 in float32: log-odds is minus infinity (review minor 5)
            return {"L": -1000.0, "L_raw": -1000.0, "clamped": True}

    def _check_length(self, ids: list[int], extra: int = 0) -> None:
        cfg = self._model.config
        limit = getattr(cfg, "max_position_embeddings", None) or getattr(getattr(cfg, "text_config", None),
                                                                         "max_position_embeddings", None)
        if limit and len(ids) + extra > limit:
            from wf.agent_harm.errors import ContextOverflow

            raise ContextOverflow(f"{len(ids)} + {extra} tokens > {limit}")


def open_world_model(tag: str, mock: bool | None = None) -> NatconsWorldModel:
    return NatconsWorldModel(tag, mock=mock)
