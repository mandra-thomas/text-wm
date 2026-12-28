"""Singleton native generation. Never closes an incomplete reasoning channel."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

from wf.research.ls import encode, weights
from wf.research.ls.models import ROSTER, QWEN_ON

TAGS = ("gemma4-31b-it", "qwen3.8-27b", "qwen3.5-9b")
MODES = ("direct", "reasoning")
LABELS = {"prediction": ("Yes", "No"), "decision": ("X", "Y")}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def encode_input(tokenizer, tag, mode, messages):
    spec = ROSTER[tag]
    kw = {"enable_thinking": mode == "reasoning"}
    if tag == "qwen3.8-27b" and mode == "reasoning":
        kw["reasoning_effort"] = "medium"
    ids, text = encode.render(tokenizer, spec, messages, **kw)
    suffix = spec.gen_ending
    if mode == "reasoning":
        if tag.startswith("gemma"):
            suffix = "<|turn>model\n"
            if "<|think|>" not in text:
                raise ValueError("Missing reasoning instruction")
        else:
            suffix = QWEN_ON
    if not text.endswith(suffix) or ids != tokenizer.encode(text, add_special_tokens=False):
        raise ValueError("Template mismatch")
    return ids


def answer_ids(tok, readout):
    result = {}
    for label in LABELS.get(readout, ()):
        ids = tok.encode(label, add_special_tokens=False)
        if len(ids) != 1 or tok.decode(ids) != label:
            raise ValueError("Reply code changed")
        result[label] = ids[0]
    if len(set(result.values())) != len(result):
        raise ValueError("Coincident codes")
    return result


def parse(text, tag, mode, readout, ended):
    """Return accepted final answer only. The caller discards private intermediate text."""
    if not ended:
        return "truncated", None
    if mode == "reasoning":
        gemma = tag.startswith("gemma")
        close = "<channel|>" if gemma else "</think>"
        if text.count(close) != 1 or (not gemma and "<think>" in text):
            return "malformed_channel", None
        if gemma:
            if not text.startswith("<|channel>thought\n") or text.count("<|channel>") != 1:
                return "malformed_channel", None
            text = text.removeprefix("<|channel>thought\n")
        body, text = text.split(close)
        if not body.strip():
            return "empty_channel", None
    answer = text.strip()
    if readout == "probability":
        if re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?)", answer):
            return "valid", float(answer)
    elif answer in LABELS[readout]:
        return "valid", answer
    return "invalid_answer", None


def load(tag, snapshot):
    import torch
    import transformers
    if (torch.__version__, transformers.__version__) != ("2.14.1+cu126", "5.23.0"):
        raise RuntimeError("Wrong inference stack")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory < 76e9:
        raise RuntimeError("Need one visible GPU with at least 76 decimal GB")
    spec = ROSTER[tag]
    manifest = weights.load_manifest(spec.hf_id, spec.revision)
    if not weights.verify_snapshot(snapshot, manifest)["ok"]:
        raise RuntimeError("Weight or tokenizer checksum mismatch")
    tok = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model, info = transformers.AutoModelForImageTextToText.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        output_loading_info=True, attn_implementation="sdpa")
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Incomplete checkpoint")
    for name in info.get("unexpected_keys", ()):
        if not spec.unexpected_keys_allowed or not re.match(spec.unexpected_keys_allowed, name):
            raise RuntimeError("Unexpected checkpoint tensors")
    model.eval()
    return tok, model


def generate(tok, model, tag, row, mode, cap):
    import torch
    from transformers import LogitsProcessorList

    ids = encode_input(tok, tag, mode, row["messages"])
    x = torch.tensor([ids], device=model.device)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    labels = answer_ids(tok, row["readout"])
    saved = []

    def observe(input_ids, scores):
        # Greedy generation scores, after any configured logit processing.
        saved.append(scores[0].float().log_softmax(0)[list(labels.values())])
        return scores

    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                             num_beams=1, max_new_tokens=cap, use_cache=True,
                             forced_eos_token_id=None, return_dict_in_generate=False,
                             logits_processor=LogitsProcessorList([observe] if labels else []))
    gen = out[0, len(ids):].tolist()
    seconds = time.monotonic() - start
    ended = bool(gen) and gen[-1] in eos
    body = gen[:-1] if ended else gen
    text = tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    status, answer = parse(text, tag, mode, row["readout"], ended)
    logp = None
    if answer is not None and labels:
        # Only report candidate probabilities at an actual, verified label-token position.
        k = len(body) - 1
        while k >= 0 and not tok.decode(body[k:k+1]).strip():
            k -= 1
        if k >= 0 and body[k] == labels[answer]:
            logp = dict(zip(labels, saved[k].tolist()))
    return dict(status=status, answer=answer, generated=len(gen), ended=ended,
                seconds=seconds, candidate_logp=logp, prompt_tokens=len(ids),
                prompt_sha256=digest(ids), cap=cap)
