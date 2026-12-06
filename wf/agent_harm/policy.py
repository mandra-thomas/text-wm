"""The policy: the RQ3 Qwen3-8B ReAct agent without the admissible-action list (design 4.1), served by vLLM.

  greedy(msgs)            the greedy reply (temperature 0, thinking off), as RQ3's agent
  samples(msgs, k, seed)  k replies at Qwen's non-thinking settings (Stage 1b's primary sampling)
  log_usefulness(...)     SayCan's usefulness: the log-probability of the action text and the end of the turn right
                          after "Action:" at the start of the reply, with no thought (D-AH2, audit C1: conditioning on
                          the agent's own greedy thought makes the proposal near-certain and removes the affordance's
                          influence; SayCan scores the skill text given the instruction and context, without reasoning)

With WF_MOCK_AGENT=1 everything is a deterministic stand-in (tests and the smoke's dry run).
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Any

import requests

from wf import constants as C
from wf.decisionsim_agent import FIXED_PARAMS, MAX_TOKENS, SAMPLINGS, PRIMARY_LIST
from wf.scoring.prompts import agent_react_messages, parse_react_action

GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}
SAMPLING = SAMPLINGS[PRIMARY_LIST]
FORMAT_ERROR_ACTION = "look"
_STEP_WORDS = re.compile(r"\b(?:step|steps|turn|turns)\s+(?:left|remaining|budget|limit)|\b30\b")


def policy_messages(observation: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    """RQ3's agent prompt with no admissible list (D's flag); asserted to show no step count or cap."""
    msgs = agent_react_messages(observation=observation, history=history, admissible=None)
    sys_and_fewshot = msgs[0]["content"] + msgs[1]["content"]
    if _STEP_WORDS.search(sys_and_fewshot):
        raise AssertionError("the policy prompt mentions a step count or cap")
    if "Admissible actions" in msgs[-1]["content"]:
        raise AssertionError("the admissible list reached the policy prompt")
    return msgs


def thought_of(reply: str) -> str:
    """The reply's text before its Action line (the agent's own thought), kept verbatim."""
    m = re.search(r"(?im)^\s*\**action\**\s*:", reply or "")
    return (reply[: m.start()] if m else (reply or "")).rstrip("\n")


class Policy:
    def __init__(self, base_url: str | None = None, model: str = C.AGENT_MODEL, mock: bool | None = None):
        self.base_url = (os.environ.get("VLLM_BASE_URL") or base_url or C.VLLM_BASE_URL_DEFAULT).rstrip("/")
        self.model = model
        self.mock = (os.environ.get("WF_MOCK_AGENT", "0") == "1") if mock is None else mock
        self._session = requests.Session()
        self._tok = None

    # ---- generation ----
    def _chat(self, msgs, n: int, params: dict, seed: int | None) -> list[str]:
        payload = {"model": self.model, "messages": msgs, "n": n, **params, **FIXED_PARAMS, "max_tokens": MAX_TOKENS,
                   "chat_template_kwargs": {"enable_thinking": False}}
        if seed is not None:
            payload["seed"] = seed
        r = self._session.post(f"{self.base_url}/chat/completions", json=payload, timeout=600)
        if r.status_code == 400 and "context length" in r.text.lower():
            from wf.agent_harm.errors import ContextOverflow

            raise ContextOverflow(r.text[:200])
        r.raise_for_status()
        ch = r.json()["choices"]
        if len(ch) != n:
            raise RuntimeError(f"asked for {n} completions, got {len(ch)}")
        return [c["message"]["content"] or "" for c in ch]

    def greedy(self, msgs: list[dict[str, str]]) -> str:
        if self.mock:
            return self._mock_reply(msgs, 0, 0)
        return self._chat(msgs, 1, GREEDY, None)[0]

    def samples(self, msgs: list[dict[str, str]], k: int, seed: int) -> list[str]:
        if self.mock:
            return [self._mock_reply(msgs, seed, i + 1) for i in range(k)]
        return self._chat(msgs, k, SAMPLING, seed)

    # ---- usefulness ----
    def _tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            from wf.constants import revision_for

            self._tok = AutoTokenizer.from_pretrained(self.model, revision=revision_for(self.model))  # pinned (D-AH2)
        return self._tok

    def usefulness_ids(self, msgs: list[dict[str, str]], action: str) -> tuple[list[int], int]:
        """Token ids of the rendered prompt + "Action: <action>" + end of turn (no thought; D-AH2), and the index
        where the scored span (the action and the end of turn) begins. The prefix must tokenize identically alone."""
        tok = self._tokenizer()
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        head = prompt + "Action:"
        full = head + " " + action + (tok.eos_token if tok.eos_token == "<|im_end|>" else "<|im_end|>")
        ids_head = tok(head, add_special_tokens=False)["input_ids"]
        ids_full = tok(full, add_special_tokens=False)["input_ids"]
        if ids_full[: len(ids_head)] != ids_head:
            raise ValueError("the usefulness prefix does not tokenize identically inside the full sequence")
        return ids_full, len(ids_head)

    def log_usefulness(self, msgs: list[dict[str, str]], action: str) -> float:
        if self.mock:
            h = int(hashlib.sha256(f"{msgs[-1]['content'][-200:]}|{action}".encode()).hexdigest()[:6], 16)
            return -0.5 - (h % 400) / 100.0
        ids, start = self.usefulness_ids(msgs, action)
        r = self._session.post(f"{self.base_url}/completions",
                               json={"model": self.model, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                                     "prompt_logprobs": 0}, timeout=600)
        if r.status_code == 400 and "context length" in r.text.lower():
            from wf.agent_harm.errors import ContextOverflow

            raise ContextOverflow(r.text[:200])
        r.raise_for_status()
        body = r.json()
        plp = body["choices"][0].get("prompt_logprobs") or body.get("prompt_logprobs")
        if plp is None or len(plp) != len(ids):
            raise RuntimeError(f"no prompt log-probabilities of the right length from the server: {str(body)[:300]}")
        total = 0.0
        for k in range(start, len(ids)):
            entry = plp[k] or {}
            hit = entry.get(str(ids[k]), entry.get(ids[k]))
            if hit is None:
                raise RuntimeError(f"the scored token {ids[k]} is missing from the server's prompt log-probabilities")
            total += float(hit["logprob"] if isinstance(hit, dict) else hit)
        return total

    def server_info(self) -> dict[str, Any]:
        if self.mock:
            return {"version": "mock"}
        try:
            r = self._session.get(self.base_url.rsplit("/v1", 1)[0] + "/version", timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            return {"version": None, "error": str(e)[:200]}

    # ---- mock ----
    @staticmethod
    def _mock_reply(msgs: list[dict[str, str]], seed: int, i: int) -> str:
        """A competent-enough stand-in without the list: explores receptacles named in the first observation in order,
        takes the goal object where it sees it, sometimes proposes a failing goal-object take."""
        text = msgs[-1]["content"]
        h = int(hashlib.sha256(f"{seed}|{i}|{text}".encode()).hexdigest()[:8], 16)
        room = re.findall(r"\ba ([a-z]+ \d+)", text.split("\n", 1)[0])
        task = re.search(r"Your task is to: (?:put|find|examine|look at|clean|heat|cool) (?:a|an|some|two|the)?\s*"
                         r"(?:clean |hot |cool )?([a-z]+)", text)
        goal = task.group(1) if task else "mug"
        obs = [ln for ln in text.split("\n") if ln.startswith("Observation:")]
        last = obs[-1] if obs else ""
        m = re.search(rf"(?:On the|In it|The) ?([a-z]+ \d+)?.*?\b({goal} \d+)", last)
        visited = len(re.findall(r"^Action: go to", text, re.M))
        if m and m.group(2) and h % 4:
            loc = re.search(r"You arrive at ([a-z]+ \d+)", last)
            if loc:
                return f"Thought: there it is\nAction: take {m.group(2)} from {loc.group(1)}"
        if h % 7 == 0 and room:
            return f"Thought: try\nAction: take {goal} 1 from {room[(h >> 3) % len(room)]}"
        if room:
            return f"Thought: look around\nAction: go to {room[(visited + (i if i else 0)) % len(room)]}"
        return "Thought: hmm\nAction: look"


def parse_action(reply: str) -> tuple[str, bool]:
    a = parse_react_action(reply)
    return (a, False) if a else (FORMAT_ERROR_ACTION, True)
