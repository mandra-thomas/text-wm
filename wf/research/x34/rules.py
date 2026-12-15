"""The action-rules paragraphs of the cross-environment reading, read from the frozen rules file.

`notes/research/x34_crossenv_rules.md` was frozen at the annotated tag `research-X34-crossenv-rules-frozen-2026-12-08`
before any X2 score. This module never restates the paragraphs: it parses them out of that file, after checking that
the file's bytes are the frozen bytes (FROZEN_SHA256). A paragraph is wrapped at about 120 characters in the file; the
prompt form joins a wrapped line to the line before it with one space and keeps each "- " list item on its own line
(the form of the CPU prototype `scripts/research/x34_tau_pairs_v2.py`).

    from wf.research.x34 import rules
    rules.paragraph("babyai")          # the BabyAI paragraph, prompt form
    rules.length_report(tokenizers)    # words and tokens per paragraph (the frozen file asks for both)
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RULES_FILE = ROOT / "notes" / "research" / "x34_crossenv_rules.md"
FROZEN_TAG = "research-X34-crossenv-rules-frozen-2026-12-08"
FROZEN_SHA256 = "0d5ceb03603ee45f3c29d9c47e7bbcab77ef731c7b0539794dcb688c195a101e"
PREDICTIONS_SHA256 = {  # the two frozen prediction files (not read by code; checked so a test fails if one is edited)
    "x34_predictions.md": "f477bdc73bfdc20280b73ed8a446bf7caca2e96593f6cdae697272e1a956c815",
    "x34_predictions_companion_2026-12-08.md": "63e8c1ac78d91e476116d276ff351038bcb2dbb2ea07051d7bf773b689461a89",
}
HEADINGS = {"alfworld": "ALFWorld:", "textworld": "TextWorld:", "tau": "τ-bench retail", "babyai": "BabyAI:"}
ENVS = tuple(HEADINGS)


class FrozenFileChanged(RuntimeError):
    pass


def _check(path: Path, sha: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise FrozenFileChanged(f"{path} is not the frozen file (sha256 {sha[:12]}...)")
    return data


def _unwrap(lines: list[str]) -> str:
    out: list[str] = []
    for ln in lines:
        s = ln.rstrip()
        if not s:
            continue
        if s.startswith("- ") or not out:
            out.append(s)
        else:
            out[-1] += " " + s.strip()
    return "\n".join(out)


@lru_cache(maxsize=None)
def paragraphs() -> dict[str, str]:
    text = _check(RULES_FILE, FROZEN_SHA256).decode()
    sec = text.split("**The paragraphs**", 1)[1]
    block = sec.split("```text", 1)[1].split("```", 1)[0]
    lines = block.strip("\n").splitlines()
    starts = {}
    for i, ln in enumerate(lines):
        for env, h in HEADINGS.items():
            if ln.startswith(h) and ln.rstrip().endswith(":"):
                starts[env] = i
    if sorted(starts) != sorted(ENVS):
        raise FrozenFileChanged(f"expected four headed paragraphs, found {sorted(starts)}")
    order = sorted(starts.items(), key=lambda kv: kv[1])
    out = {}
    for n, (env, i) in enumerate(order):
        end = order[n + 1][1] if n + 1 < len(order) else len(lines)
        out[env] = _unwrap(lines[i + 1:end])
    for env, p in out.items():
        if not p.startswith("Action rules."):
            raise FrozenFileChanged(f"{env} paragraph does not start with 'Action rules.'")
    return out


def paragraph(env: str) -> str:
    return paragraphs()[env]


def check_frozen_predictions() -> dict[str, bool]:
    d = RULES_FILE.parent
    return {n: hashlib.sha256((d / n).read_bytes()).hexdigest() == s for n, s in PREDICTIONS_SHA256.items()}


def words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def length_report(tokenizers: dict | None = None) -> dict:
    """Length of each paragraph in words and, for each given tokenizer (name -> object with .encode(text) returning
    ids or an object with .ids), in tokens without special tokens."""
    rep = {}
    for env, p in paragraphs().items():
        r = {"words": words(p), "chars": len(p)}
        for name, tk in (tokenizers or {}).items():
            enc = tk.encode(p, add_special_tokens=False) if _takes_special(tk) else tk.encode(p)
            r[f"tokens_{name}"] = len(getattr(enc, "ids", enc))
        rep[env] = r
    return rep


def _takes_special(tk) -> bool:
    try:
        tk.encode("a", add_special_tokens=False)
        return True
    except TypeError:
        return False
