"""Greedy generation for the two-step presentations (design note, section 4).

Copied from MIT (`wf/research/mit/generate.py`, origin/research/paperA-mitigation at b64f156). Changed: MAX_CHARS from 600
to 1200, because MD allows 160 new tokens and the estimate stands at the end of the text;
and Gemma's batch from 8 to 4, to stay clear of the memory of an 80 GB card. Nothing else.


Prompts are token ids already rendered by the platform's own scorer (LS: wf.research.ls.encode.render with the model's
pinned thinking-off ending; PA-SB: LogoddsScorer._encode). Generation is greedy (no sampling), stops at the model's
end-of-turn tokens or at the method's cap, and is batched with left padding and an attention mask for models whose
layers are all attention layers. Models with linear-attention (recurrent) layers, whose state would carry the padding
(Qwen3.5-9B and Qwen3.8-27B, as in LS's reasoning condition), generate one unpadded sequence at a time.

Batches are formed within one evaluation unit (an LS item or a PA-SB world) in a fixed order, so a resumed run
regenerates exactly the batches it would have made. The text inserted into the scored prompt is the decoded new
tokens without special tokens, with runs of whitespace collapsed to one space; whether the model ended the text
itself ("closed") or hit the cap, and the token count, are recorded.
"""
from __future__ import annotations

from typing import Any

GEN_BATCH = {"qwen3-8b": 16, "llama3.1-8b": 16, "mistral-7b-v0.3": 16, "olmo2-7b-instruct": 16,
             "qwen3.5-9b": 1, "qwen3.8-27b": 1, "gemma4-31b-it": 4}
MAX_CHARS = 1200


def clean(text: str) -> str:
    return " ".join(text.split())[:MAX_CHARS]


TEMPLATE_MARKERS = ("<think>", "</think>", "[INST]", "[/INST]", "<|", "|>", "<turn", "<channel", "channel|>",
                    "<start_of_turn>", "<end_of_turn>")


def markers(tok: Any) -> tuple[str, ...]:
    return tuple(sorted(set(TEMPLATE_MARKERS) | {x for x in (getattr(tok, "all_special_tokens", None) or []) if x},
                        key=len, reverse=True))


def sanitize(text: str, marks: tuple[str, ...]) -> tuple[str, bool]:
    """Remove template marker strings that survived decoding, so an inserted text cannot break the chat template or
    the re-tokenization check (review finding 15; a fixed rule, recorded per text)."""
    out = text
    for m in marks:
        out = out.replace(m, " ")
    out = clean(out)
    return out, out != text


def stop_ids(tok: Any, model: Any) -> list[int]:
    """Every end-of-turn token: the tokenizer's and the generation config's (fine-tuned checkpoints leave some out)."""
    out = set()
    for x in (getattr(tok, "eos_token_id", None), getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(x, int):
            out.add(x)
        elif isinstance(x, (list, tuple)):
            out.update(int(y) for y in x if y is not None)
    if not out:
        raise SystemExit("no end-of-turn token: generation would always run to the cap")
    return sorted(out)


def cut(gen: list[int], stops: list[int], pad: int | None) -> tuple[list[int], bool]:
    """The new tokens up to (not including) the first stop token; closed = a stop token was produced. Padding after
    an early stop in a batch is dropped with it."""
    for i, x in enumerate(gen):
        if x in stops:
            return gen[:i], True
    if pad is not None and pad not in stops:
        while gen and gen[-1] == pad:
            gen = gen[:-1]
    return gen, False


def generate(tok: Any, model: Any, prompts: list[list[int]], max_new: int, batch: int) -> list[dict]:
    """Greedy continuations of `prompts` (lists of ids). Returns, per prompt, {"text", "n_tok", "closed"}."""
    import torch

    stops = stop_ids(tok, model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else stops[0]
    dev = next(model.parameters()).device
    out: list[dict] = []
    for k in range(0, len(prompts), max(1, batch)):
        chunk = prompts[k:k + max(1, batch)]
        n = max(len(p) for p in chunk)
        ids = torch.tensor([[pad] * (n - len(p)) + p for p in chunk], device=dev)
        att = torch.tensor([[0] * (n - len(p)) + [1] * len(p) for p in chunk], device=dev)
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=att, do_sample=False, temperature=None, top_p=None,
                               top_k=None, max_new_tokens=max_new, eos_token_id=stops, pad_token_id=pad)
        for row in g:
            new, closed = cut(row[n:].tolist(), stops, pad)
            text, removed = sanitize(clean(tok.decode(new, skip_special_tokens=True)), markers(tok))
            out.append({"text": text, "n_tok": len(new), "closed": bool(closed), "sanitized": removed})
    return out
