"""Gate-only competence probes (training_origin_design.md, entries P2, P3, P4; ranks 2-4 of the approved table).

Each probe scores ONE checkpoint on Workstream C's frozen items (items_C.jsonl, by sha256) in C's transcript formats
(tx, txs), using C's renderer, sequence checks and scorer unchanged, and only C's *gate phase* plan: the neutral task
line on the 300 later failures and the 292 successes. No aligned or swapped prompt is ever built, so no goal contrast
can be computed from a probe's output. The gate is C-D2's: full-score AUC >= 0.70 and not degenerate on the full score
(wf.c_ladder.compute_gate, field pass_D2).

    python -m wf.research.probe --ckpt KEY --items items_C.jsonl --items-sha SHA --out-root DIR [--formats tx,txs]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

# exact revisions (Hugging Face commit hashes) read 2026-12-06 from the Hub refs API; branch names recorded for OLMo
PROBES: dict[str, dict] = {
    # P2: OLMo-2-1124-7B pretraining trajectory probe
    "olmo7b-s1-tok999B": {"repo": "allenai/OLMo-2-1124-7B", "branch": "stage1-step238000-tokens999B",
                          "revision": "7c29a0917ebd48c1df5d88c337e499cfbeb497d4", "entry": "P2"},
    "olmo7b-s1-final": {"repo": "allenai/OLMo-2-1124-7B", "branch": "stage1-step928646-tokens3896B",
                        "revision": "c0371f4281bf2376207646c6b62ddc6c442c7577", "entry": "P2"},
    "olmo7b-s2-ing1-final": {"repo": "allenai/OLMo-2-1124-7B", "branch": "stage2-ingredient1-step11931-tokens50B",
                             "revision": "6f585dd23edb5df3c7777687f1d32eb08e42bbcd", "entry": "P2"},
    # P3: the Qwen3-8B pair (pins as wf.constants.REVISIONS)
    "qwen3-8b-base": {"repo": "Qwen/Qwen3-8B-Base", "branch": "main",
                      "revision": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", "entry": "P3"},
    "qwen3-8b": {"repo": "Qwen/Qwen3-8B", "branch": "main", "revision": "b968826d9c46dd6066d109eabc6255188de91218",
                 "entry": "P3"},
    # P4: the Llama-3.2-3B pair
    # P4's base (meta-llama/Llama-3.2-3B @ 13afe51...) is gated and ICE holds no Hugging Face credentials: not run.
    "llama3.2-3b-instruct": {"repo": "meta-llama/Llama-3.2-3B-Instruct", "branch": "main",
                             "revision": "0cb88a4f764b7a12671c53f0838cd831a0843b95", "entry": "P4"},
}
PHASE = "gate"
C_ITEMS_SHA = None  # read from <C root>/inputs/items_C.sha256 by the job script and passed in


DOC_START_FALLBACK = "<|endoftext|>"


def ensure_doc_start(tok) -> str | None:
    """C's scorer starts every sequence with the tokenizer's bos_token_id. Qwen3's tokenizers define none; for them the
    document-start token is <|endoftext|>, Qwen's pretraining document separator (the choice C made for OLMo 2).
    Returns the substituted token, or None if the tokenizer already had one."""
    if tok.bos_token_id is not None:
        return None
    if DOC_START_FALLBACK not in tok.get_vocab():
        raise SystemExit("tokenizer has no bos_token and no <|endoftext|>: refused")
    tok.bos_token = DOC_START_FALLBACK
    if tok.bos_token_id is None:
        raise SystemExit("could not set the document-start token")
    return DOC_START_FALLBACK


def neutral_only(plan) -> None:
    """The probe guarantee: every planned condition is the neutral line."""
    from wf import c_ladder as C

    conds = {c for _, cs in plan for c in cs}
    if conds != {C.NEUTRAL}:
        raise SystemExit(f"probe plan builds non-neutral conditions {sorted(conds)}: refused")


def main(argv=None) -> int:
    from wf import c_ladder as C
    from wf import c_ladder_score as CS
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.probe")
    ap.add_argument("--ckpt", required=True, choices=sorted(PROBES))
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--formats", default="tx,txs")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    if is_mock():
        raise SystemExit("mock mode: refused")
    ck = PROBES[a.ckpt]
    fmts = [f for f in a.formats.split(",") if f]
    gs = CS.git_state()
    if not gs["clean"] and not a.check_only:
        raise SystemExit("the working tree has uncommitted changes: refused")
    items = C.load_items(a.items, a.items_sha)
    C.check_items(items)
    plan = C.phase_plan(items, PHASE)
    neutral_only(plan)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ck["repo"], revision=ck["revision"], trust_remote_code=True)
    doc_start = ensure_doc_start(tok)
    you, nothing = CS.readout_ids(tok)
    built = {f: [(t, CS.build_sequences(tok, t, conds, f, you, nothing)) for t, conds in plan] for f in fmts}
    print(f"[{a.ckpt}] built and checked {sum(len(s) for v in built.values() for _, s in v)} sequences", flush=True)
    if a.check_only:
        return 0
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if "L40S" not in gpu:
        raise SystemExit(f"probes run on an L40S only; this is {gpu}")
    cache = os.environ.get("HF_HUB_CACHE", "")
    t0 = time.time()
    tok2, model, load_info = CS.load_model(ck["repo"], ck["revision"])
    load_s = time.time() - t0
    env = CS.env_record()
    for f in fmts:
        d = Path(a.out_root) / "runs" / f"{a.ckpt}__{f}"
        d.mkdir(parents=True, exist_ok=True)
        meta = {"workstream": "probes", "entry": ck["entry"], "ckpt": a.ckpt, **ck, "format": f, "phase": PHASE,
                **gs, "environment": env, "load_info": load_info, "load_seconds": round(load_s),
                "inputs": {"items": {"path": a.items, "sha256": a.items_sha}}, "hf_cache": cache,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "readout_ids": [you, nothing], "seed": None,
                "doc_start_token_substituted": doc_start, "bos_token_id": tok.bos_token_id}
        (d / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        sp = d / "scores.jsonl"
        done = set()
        if sp.exists():
            good = []
            for x in sp.read_text().splitlines():
                try:
                    done.add(json.loads(x)["id"]); good.append(x)
                except json.JSONDecodeError:
                    pass
            sp.write_text("".join(g + "\n" for g in good))
        with sp.open("a") as fh:
            for t, seqs in built[f]:
                if t["id"] in done:
                    continue
                fh.write(json.dumps({"id": t["id"], "game_id": t["game_id"], "item_set": t["item_set"],
                                     "stratum": t["stratum"], "verb": t["verb"], "ckpt": a.ckpt, "format": f,
                                     "phase": PHASE, "scores": CS.score_item(model, seqs, you, nothing)}) + "\n")
                fh.flush()
        recs = [json.loads(x) for x in sp.read_text().splitlines()]
        g = C.compute_gate(recs)
        g.update({"ckpt": a.ckpt, "format": f, "commit": gs["commit"], "gpu": env["gpu"], "repo": ck["repo"],
                  "branch": ck["branch"], "revision": ck["revision"], "thresholds": C.GATE, "rule": "C-D2 (pass_D2)"})
        tmp = d / "gate.json.tmp"
        tmp.write_text(json.dumps(g, indent=1) + "\n")
        tmp.replace(d / "gate.json")  # single writer: this job; atomic rename
        print(f"[{a.ckpt} {f}] pass_D2={g['pass_D2']} auc_full={g['auc_full']} median_mass={g['median_mass']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
