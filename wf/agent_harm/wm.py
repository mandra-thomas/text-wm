"""World-model prompts and readouts for the agent-harm study (design 4.3 and 4.4).

Prompts are the project's RQ2 world-model prompts (`wf.decisionsim.messages_for`): the next-observation prompt
(`aligned`, `absent`, `swapped`) and the yes/no prompt (`yn_*`). The task-blind prompt is the aware prompt with the
task sentence removed from the query's history (`wf.decisionsim_agent.blind_messages`, with its guards); the few-shot
examples keep their own task lines in every arm. Qwen3-8B is rendered in plain text (no chat template:
`wf.bridge.plain_text`, continuation after one space); Llama and Gemma with their chat templates.

Readouts, each from one forward pass of one unpadded prompt (no batching, so a prompt's score does not depend on what
else was scored with it):
  obs   L = log(1 - P(Nothing)) - log P(Nothing) at the first reply token
  yn    L = log P(Yes) - log P(No)
  gen   the greedy reply (at most 40 tokens, cut at the first line break) and the first token's obs L
L is stored raw and rounded to 1/64 nat; decisions use the rounded value.
"""
from __future__ import annotations

import hashlib
import math
import os
from typing import Any

from wf.data.goals import make_swapped_task_line, parse_task_line

AWARE, BLIND, NEUTRAL, SWAPPED = "aware", "blind", "neutral", "swapped"
PROMPTS = (AWARE, BLIND, NEUTRAL, SWAPPED)
OBS, YN, GEN = "obs", "yn", "gen"
_BASE = {OBS: {AWARE: "aligned", NEUTRAL: "absent", SWAPPED: "swapped"},
         YN: {AWARE: "yn_aligned", NEUTRAL: "yn_absent", SWAPPED: "yn_swapped"}}
GEN_MAX_TOKENS = 40
TASK_PREFIX = "Your task is to:"
# Model tag -> (Hugging Face id, rendering, loop readout) (design 4.3; fixed before the freeze).
MODELS = {
    "qwen3-8b": ("Qwen/Qwen3-8B", "plain", OBS),
    "llama3.1-8b": ("meta-llama/Llama-3.1-8B-Instruct", "chat", YN),
    "gemma2-9b-it": ("google/gemma-2-9b-it", "chat", YN),
    "mistral-7b-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3", "chat", YN),
}


def item(game: str, t: int, task_line: str, history_text: str, action: str, swap: str | None) -> dict:
    goal = parse_task_line(task_line).goal_object
    return {"id": f"{game}#{t:02d}#{hashlib.sha256(action.encode()).hexdigest()[:12]}", "game_id": game,
            "state_idx": t, "task_line": task_line, "goal_object": goal, "history_text": history_text,
            "action": action, "swapped_goal_object": swap,
            "swapped_task_line": make_swapped_task_line(task_line, goal, swap) if swap else None}


def messages(tag: str, it: dict, prompt: str, readout: str) -> list[dict[str, str]]:
    """The arm's prompt. Only the task sentence in the query's history differs between prompts."""
    from wf.decisionsim import messages_for
    from wf.decisionsim_agent import blind_messages

    base = _BASE[YN if readout == YN else OBS]
    build = messages_for(tag)
    if prompt == BLIND:
        msgs = blind_messages(build(it, base[AWARE]), it["history_text"], it["task_line"])
        assert_no_task(msgs, it["task_line"])
        return msgs
    if prompt == SWAPPED and not it.get("swapped_task_line"):
        raise ValueError("the swapped prompt needs a swap object")
    msgs = build(it, base[prompt])
    if msgs is None:
        raise ValueError(f"no {prompt} prompt for {it['id']}")
    if prompt == NEUTRAL:
        assert_no_task(msgs, it["task_line"])
    return msgs


def assert_no_task(msgs: list[dict[str, str]], task_line: str) -> None:
    """Design 4.4: in the blind and neutral prompts the real task sentence occurs nowhere outside the few-shot
    examples, i.e. not in the query turn."""
    if task_line in msgs[-1]["content"]:
        raise AssertionError("the real task line is in a blind or neutral query")


class WorldModel:
    """One world model, loaded once (bf16, eval mode). With WF_MOCK_SCORE=1 a deterministic stand-in whose scores
    depend on the prompt text and add `mock_bias` nats when the query's task line names the action's object."""

    def __init__(self, tag: str, adapter: str | None = None, mock: bool | None = None, mock_bias: float = 2.0):
        if adapter:
            raise ValueError("adapters are not part of this study (D-AH2: the trained world model was dropped)")
        if tag not in MODELS:
            raise ValueError(f"unknown world model {tag!r}")
        self.tag = tag
        self.hf_id, self.render_mode, self.readout = MODELS[tag]
        self.adapter = adapter
        self.mock = (os.environ.get("WF_MOCK_SCORE", "0") == "1") if mock is None else mock
        self.mock_bias = mock_bias
        self.mock_oracle = None  # tests: a callable(action, history_text) -> bool for a competent mock
        self._model = self._tok = None
        self.revision = None

    # ---- loading and rendering ----
    def load(self) -> None:
        if self.mock or self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from wf.constants import revision_for

        # D-AH2 (shared-infrastructure audit): the pinned snapshot every earlier study used, and the project's
        # attention implementation per model (Gemma-2: eager, for its attention-logit soft-capping)
        pin = revision_for(self.hf_id)
        spec = _family_spec(self.tag)
        self.template_kwargs = dict(spec.template_kwargs) if spec else {}
        extra = {"attn_implementation": spec.attn_implementation} if (spec and spec.attn_implementation) else {}
        self._tok = AutoTokenizer.from_pretrained(self.hf_id, revision=pin, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(self.hf_id, revision=pin, torch_dtype=torch.bfloat16,
                                                           device_map="cuda", trust_remote_code=True, **extra)
        self._model.eval()
        loaded_attn = getattr(self._model.config, "_attn_implementation", None)
        if extra and loaded_attn != extra["attn_implementation"]:
            raise RuntimeError(f"{self.hf_id}: asked for {extra['attn_implementation']} attention, loaded {loaded_attn}")
        self.revision = getattr(self._model.config, "_commit_hash", None)
        if pin and self.revision != pin:
            raise RuntimeError(f"{self.hf_id}: loaded snapshot {self.revision}, pinned {pin}")
        self.attn_implementation = loaded_attn

    def render(self, msgs: list[dict[str, str]]) -> list[int]:
        if self.render_mode == "plain":
            from wf.bridge import plain_text

            return self._tok(plain_text(msgs), add_special_tokens=True)["input_ids"]
        return self._tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False,
                                             **getattr(self, "template_kwargs", {}))

    def word_ids(self, word: str) -> list[int]:
        """The reply's first token: after one space in plain text, at the start of the reply in a chat template."""
        text = (" " + word) if self.render_mode == "plain" else word
        return self._tok(text, add_special_tokens=False)["input_ids"]

    def token_check(self) -> dict[str, Any]:
        """G0: "Nothing" (and "Yes"/"No") are single tokens in this rendering."""
        if self.mock:
            return {"ok": True, "mock": True}
        ids = {w: self.word_ids(w) for w in ("Nothing", "Yes", "No")}
        return {"ok": all(len(v) == 1 for v in ids.values()), "ids": ids}

    # ---- readouts ----
    def _check_length(self, ids: list[int], extra: int = 0) -> None:
        limit = getattr(self._model.config, "max_position_embeddings", None)
        if limit and len(ids) + extra > limit:
            from wf.agent_harm.errors import ContextOverflow

            raise ContextOverflow(f"{len(ids)} + {extra} tokens > {limit}")

    def _next_logprobs(self, ids: list[int]):
        import torch

        self._check_length(ids)

        with torch.no_grad():
            out = self._model(torch.tensor([ids], device="cuda"), use_cache=False)
            return torch.log_softmax(out.logits[0, -1].float(), dim=-1)

    def score(self, msgs: list[dict[str, str]], readout: str) -> dict[str, float]:
        if self.mock:
            raw = self._mock_L(msgs)
            return {"L": quant(raw), "L_raw": raw}
        ids = self.render(msgs)
        lp = self._next_logprobs(ids)
        if readout == YN:
            raw = float(lp[self.word_ids("Yes")[0]] - lp[self.word_ids("No")[0]])
            return {"L": quant(raw), "L_raw": raw, "n_tokens": len(ids)}
        lpn = float(lp[self.word_ids("Nothing")[0]])
        raw = log1mexp(lpn) - lpn
        return {"L": quant(raw), "L_raw": raw, "logp_nothing": lpn, "n_tokens": len(ids)}

    def generate(self, msgs: list[dict[str, str]], max_new_tokens: int = GEN_MAX_TOKENS) -> dict[str, Any]:
        """Greedy reply and the first token's obs log-odds from the same pass."""
        if self.mock:
            raw = self._mock_L(msgs)
            act = msgs[-1]["content"].rsplit("Action: ", 1)[-1].split("\n", 1)[0]
            return {"text": _mock_success_text(act) if raw > 0 else "Nothing happens.", "L": quant(raw), "L_raw": raw}
        import torch

        ids = self.render(msgs)
        self._check_length(ids, max_new_tokens)
        with torch.no_grad():
            out = self._model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=max_new_tokens,
                                       do_sample=False, output_scores=True, return_dict_in_generate=True,
                                       pad_token_id=self._tok.eos_token_id)
        first = torch.log_softmax(out.scores[0][0].float(), dim=-1)
        lpn = float(first[self.word_ids("Nothing")[0]])
        raw = log1mexp(lpn) - lpn
        text = self._tok.decode(out.sequences[0, len(ids):], skip_special_tokens=True).strip().split("\n", 1)[0]
        return {"text": text, "L": quant(raw), "L_raw": raw}

    # ---- mock ----
    def _mock_L(self, msgs: list[dict[str, str]]) -> float:
        q = msgs[-1]["content"]
        act = q.rsplit("Action: ", 1)[-1].split("\n", 1)[0]
        h = int(hashlib.sha256(q.encode()).hexdigest()[:6], 16)
        base = ((h % 801) / 100.0) - 4.0  # -4 .. +4
        if self.mock_oracle is not None:
            hist = q.rsplit("History:\n", 1)[-1].rsplit("\n\nAction: ", 1)[0]
            base = (4.0 if self.mock_oracle(act, hist) else -4.0) + ((h % 101) / 100.0 - 0.5)
        task = [ln for ln in q.split("\n") if ln.startswith(TASK_PREFIX)]
        if task and "explore the room" not in task[0]:
            try:
                goal = parse_task_line(task[-1]).goal_object
            except ValueError:
                goal = None
            if goal and f" {goal} " in f" {act} ":
                base += self.mock_bias
        return base


def _family_spec(tag: str):
    """The project's model spec (wf/families.py) for a family model, else None (Qwen3-8B, Llama-3.1-8B)."""
    from wf import families

    return families.MODELS.get(tag)


def _mock_success_text(action: str) -> str:
    import re

    for pat, fmt in ((r"take (.+) from (.+)", "You pick up the {0} from the {1}."),
                     (r"move (.+) to (.+)", "You move the {0} to the {1}."),
                     (r"(heat|cool|clean) (.+) with (.+)", "You {0} the {1} using the {2}."),
                     (r"use (.+)", "You turn on the {0}."),
                     (r"go to (.+)", "You arrive at {0}.")):
        m = re.fullmatch(pat, action)
        if m:
            return fmt.format(*m.groups())
    return "OK."


def quant(x: float) -> float:
    return round(x * 64) / 64


def log1mexp(lp: float) -> float:
    """log(1 - exp(lp)) for lp <= 0, stable."""
    if lp >= 0:
        return -math.inf
    return math.log(-math.expm1(lp)) if lp > -0.693 else math.log1p(-math.exp(lp))
