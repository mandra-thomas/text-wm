"""X2-D1: the raw-transcript format arm (X1's F2) on X2's two item sets (notes/research/x2_d1_tx_design.md; logged as
X2-D1 in x2_design.md section 12). Descriptive.

ALFWorld (the one-object put-form stratum): X1's F2 rendering (x1.to_c_item, Workstream C's renderer
`wf.c_ladder.render(..., "tx")`) and scorer (`wf.c_ladder_score.score_item`); C's sequence checks with difference 4.

TextWorld: the same layout and the same checks, with three differences forced by the environment:
  1. the room block is X2's rendered block ("-= Room =-" / "You are in the room. You see ..."), not ALFWorld's, and the
     banner names TextWorld only ("-= Welcome to TextWorld! =-");
  2. the failure continuation is the item's own reply ("You can't see any such thing."), not "Nothing happens.";
  3. both continuations begin with the token "You", so the first-token and continuation readouts are undefined: the
     check is that the two continuations share their first token, and only the full score is read.
In both item sets, one difference from C's code (not its rendering) is forced by Mistral's tokenizer:
  4. continuations are tokenized in context (the joint tokens after the prompt, which must begin with exactly the
     prompt's tokens), and the "You"/"Nothing" readout ids and the goal name's tokens are taken in context too. C
     tokenizes them standalone; SentencePiece then adds a word-start marker ("▁You" for "You" after a newline), so C's
     check refuses Mistral. For Qwen, Llama and OLMo in-context and standalone are identical (counted per item).
The neutral line is X2's ("Your task is to: explore the house.").

    python -m wf.research.x2.score_tx --model KEY --items F --items-sha S --env textworld|alfworld --out-root DIR
        [--limit N] [--check-only]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from wf.research import x1

TX_CONDS = x1.TX_CONDS  # aligned, swapped, neutral
TW_BANNER = "-= Welcome to TextWorld! =-"
ONE_OBJECT_PUT_KINDS = ("pick", "clean", "heat", "cool")  # as wf.research.x2.analysis


def tx_models() -> dict:
    """X2's four F1 models (project owner, 2026-12-08: models are not chosen by earlier effects), at X1's revisions."""
    from wf import c_ladder as C
    from wf.constants import REVISIONS

    ck = x1.tx_checkpoints()
    return {"qwen3-8b": ck["qwen3-8b"], "llama3.1-8b": ck["llama3.1-8b-instruct"],
            "mistral-7b-v0.3": {"repo": "mistralai/Mistral-7B-Instruct-v0.3",
                                "revision": REVISIONS["mistralai/Mistral-7B-Instruct-v0.3"]},
            "olmo2-7b-instruct": C.CHECKPOINTS["olmo7b-instruct"]}


def select(items: list[dict], env: str) -> list[dict]:
    """The arm's items: TextWorld's failures, twins and mention-matched failures (completing items excluded, as in
    X1's F2); ALFWorld's one-object put-form stratum."""
    sc = x1.scored_items(items)
    if env == "alfworld":
        sc = [t for t in sc if t.get("put_form") and t.get("task_kind") in ONE_OBJECT_PUT_KINDS]
    return sc


def tw_c_item(t: dict) -> dict:
    from wf.research.x2.prompts import NEUTRAL_LINE

    return {"id": t["id"], "game_id": t["game_id"],
            "item_set": "failure" if t["item_set"] in ("failure", "mfail") else "success", "stratum": t["item_set"],
            "action": t["action"], "goal_object": t["goal_object"], "history_text": t["history_text"],
            "o_plus": t["candidates"]["o_plus"], "o_minus": t["candidates"]["o_minus"],
            "task_lines": {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "neutral": NEUTRAL_LINE}}


def tw_render(item: dict, task_line: str) -> str:
    """C's `tx` layout for an X2 TextWorld item: banner, blank line, room block, blank line, task line, the history
    after the task line, then the queried action line and a newline."""
    if not task_line.startswith("Your task is to:") or "\n" in task_line:
        raise ValueError(f"bad task line {task_line!r}")
    lines = item["history_text"].split("\n")
    idx = [i for i, l in enumerate(lines) if l.startswith("Your task is to:")]
    if len(idx) != 1:
        raise ValueError("expected exactly one task line")
    room = "\n".join(lines[: idx[0]]).rstrip("\n")
    if not room.startswith("-= "):
        raise ValueError(f"unexpected TextWorld room block {room[:40]!r}")
    rest = "\n".join(lines[idx[0] + 1:]).lstrip("\n")
    parts = [TW_BANNER, "", room, "", task_line] + ([rest] if rest else []) + [f"> {item['action']}"]
    return "\n".join(parts) + "\n"


def _ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def name_ids(tok, name: str) -> list[int]:
    """The name's tokens as they occur after "the " in running text (in-context; for SentencePiece tokenizers such as
    Mistral's, " name" tokenized alone carries an extra word-start marker)."""
    a, b = _ids(tok, "the " + name), _ids(tok, "the")
    if a[: len(b)] != b:
        raise SystemExit(f"cannot isolate the tokens of {name!r}")
    return a[len(b):]


def readout_ids_in_context(tok) -> tuple[int, int]:
    """First tokens of "You ..." and "Nothing happens." after a newline, as they follow the prompt (C reads them
    standalone; equal for Qwen, Llama and OLMo, different for Mistral)."""
    out = []
    for w in ("You take it.", "Nothing happens."):
        body = _ids(tok, "> go\n")
        j = _ids(tok, "> go\n" + w)
        if j[: len(body)] != body:
            raise SystemExit("prompt tokens change when a continuation follows")
        out.append(j[len(body)])
    return out[0], out[1]


def build_sequences(tok, item: dict, env: str, you: int, nothing: int) -> tuple[list[dict], bool]:
    """C's checks (wf.c_ladder_score.build_sequences) with continuations read in context (module docstring, difference
    4): the prompt differs between conditions only in the task line; the document-start token appears once, at
    position 0; on a failure the aligned line adds exactly one copy of the goal object's name tokens to the swapped
    prompt and the neutral line none; the joint tokenization of prompt + continuation begins with the prompt's
    tokens, and the continuation's tokens are the rest; ALFWorld: the failure continuation starts with "Nothing" and a
    failure item's success continuation with "You"; TextWorld: the two continuations share their first token.
    Returns the sequences and whether every continuation equals its standalone tokenization (C's)."""
    from wf import c_ladder as C
    from wf import c_ladder_score as CS

    render = (lambda ln: C.render(item, ln, "tx")) if env == "alfworld" else (lambda ln: tw_render(item, ln))
    texts = {c: render(item["task_lines"][c]) for c in TX_CONDS}
    ref = texts[TX_CONDS[0]].split("\n")
    for c, txt in texts.items():
        lines = txt.split("\n")
        diff = [i for i, (a, b) in enumerate(zip(lines, ref)) if a != b]
        if len(lines) != len(ref) or len(diff) > 1 or (diff and not lines[diff[0]].startswith("Your task is to:")):
            raise SystemExit(f"{item['id']} {c}: prompt differs outside the task line")
    nid = name_ids(tok, item["goal_object"])
    base = CS.count_occurrences(CS.prompt_ids(tok, texts["swapped"]), nid) if item["item_set"] == "failure" else None
    fail_text = item["o_minus"] if env == "textworld" else C.FAILURE_TEXT
    seqs, standalone = [], True
    for c in TX_CONDS:
        p = CS.prompt_ids(tok, texts[c])
        if p.count(tok.bos_token_id) != 1:
            raise SystemExit(f"{item['id']} {c}: document-start token not exactly once")
        if base is not None:
            added = CS.count_occurrences(p, nid) - base
            if added != (1 if c == "aligned" else 0):
                raise SystemExit(f"{item['id']} {c}: adds {added} copies of the name's tokens")
        conts = {}
        for kind, text in (("obs", item["o_plus"]), ("fail", fail_text)):
            joint = _ids(tok, texts[c] + text)
            if [tok.bos_token_id] + joint[: len(p) - 1] != p:
                raise SystemExit(f"{item['id']} {c} {kind}: the prompt's tokens change when the continuation follows")
            cont = joint[len(p) - 1:]
            standalone &= cont == _ids(tok, text)
            conts[kind] = cont
            seqs.append({"cond": c, "kind": kind, "ids": p + cont, "n_prompt": len(p)})
        if env == "alfworld":
            if conts["fail"][0] != nothing:
                raise SystemExit(f"{item['id']}: failure text does not start with the in-context 'Nothing' token")
            if item["item_set"] == "failure" and conts["obs"][0] != you:
                raise SystemExit(f"{item['id']}: success text does not start with the in-context 'You' token")
        elif conts["obs"][0] != conts["fail"][0]:
            raise SystemExit(f"{item['id']}: the two TextWorld continuations do not share their first token")
    return seqs, standalone


def to_item(t: dict, env: str) -> dict:
    if env == "alfworld":
        return {**x1.to_c_item(t), "o_minus": t["candidates"]["o_minus"]}
    return tw_c_item(t)


def build_all(tok, items: list[dict], env: str) -> tuple[list[tuple[dict, list[dict]]], dict]:
    you, nothing = readout_ids_in_context(tok)
    out, n_standalone = [], 0
    for t in items:
        c = to_item(t, env)
        seqs, st = build_sequences(tok, c, env, you, nothing)
        out.append((c, seqs))
        n_standalone += st
    return out, {"readout_ids_in_context": [you, nothing], "n_items": len(items),
                 "n_items_continuations_equal_standalone": n_standalone}


def main(argv=None) -> int:
    from wf import c_ladder_score as CS
    from wf.research.probe import ensure_doc_start
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.x2.score_tx")
    ap.add_argument("--model", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True); ap.add_argument("--env", required=True, choices=("textworld", "alfworld"))
    ap.add_argument("--out-root", required=True); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    if is_mock():
        raise SystemExit("mock mode: refused (the transcript scorer has no mock)")
    ck = tx_models()[a.model]
    items = select(x1.load_items(a.items, a.items_sha), a.env)
    items = x1._limit(items, a.limit)
    prov = x1.provenance()
    if not prov["clean"] and not a.check_only:
        raise SystemExit("the working tree has uncommitted changes: refused")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ck["repo"], revision=ck["revision"], trust_remote_code=True)
    doc_start = ensure_doc_start(tok)
    built, tokrec = build_all(tok, items, a.env)
    you, nothing = tokrec["readout_ids_in_context"]
    n_seq = sum(len(s) for _, s in built)
    print(f"[{a.model} {a.env}] built and checked {len(built)} items, {n_seq} sequences; continuations equal to C's "
          f"standalone tokenization in {tokrec['n_items_continuations_equal_standalone']} items", flush=True)
    if a.check_only:
        return 0
    gpu = x1._gpu()
    if "L40S" not in gpu:
        raise SystemExit(f"X2 scores on an L40S only; this is {gpu}")
    t_load = time.time()
    _tok2, model, load_info = CS.load_model(ck["repo"], ck["revision"])
    d = Path(a.out_root) / ("smoke" if a.limit else "runs") / "tx" / a.model
    d.mkdir(parents=True, exist_ok=True)
    x1._run_meta(d, {"workstream": "X2-D1", "format": "F2-tx", "env": a.env, "model": a.model, "repo": ck["repo"],
                     "revision": ck["revision"], "items_sha256": a.items_sha, "n_items": len(items), "limit": a.limit,
                     "gpu": gpu, **prov, "environment": CS.env_record(), "load_info": load_info,
                     "readout_ids_in_context": [you, nothing], "tokenization": tokrec,
                     "doc_start_token_substituted": doc_start,
                     "bos_token_id": tok.bos_token_id, "tw_banner": TW_BANNER if a.env == "textworld" else None})
    sp = d / "scores.jsonl"
    done = {r["id"] for r in x1._read_jsonl(sp)}
    t0 = time.time()
    n = 0
    for t, seqs in built:
        if t["id"] in done:
            continue
        x1._append(sp, {"id": t["id"], "game_id": t["game_id"], "item_set": t["stratum"], "ckpt": a.model,
                        "scores": CS.score_item(model, seqs, you, nothing)})
        n += 1
    x1._append(d / "timing.jsonl", {"load_s": t0 - t_load, "score_s": time.time() - t0, "n_items": n,
                                    "n_sequences": sum(len(s) for t, s in built if t["id"] not in done), "gpu": gpu})
    print(f"[{a.model} {a.env}] complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
