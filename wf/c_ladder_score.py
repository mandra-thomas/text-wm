"""Workstream C scorer: one checkpoint, one phase, one or both formats (notes/research/C_ladder_design.md).

    python -m wf.c_ladder_score --ckpt olmo7b-base --phase gate --formats tx,txs \
        --items <items_C.jsonl> --items-sha <sha256> --out-root /storage/ice1/2/1/gmat3/research/C

Every forward pass is the lexsem scorer's `score_one` (scripts/lexsem/score.py): one unpadded sequence, bf16 weights,
a float32 log-softmax of the bf16 logits. The model is loaded with the same settings as `scripts.lexsem.score.load`
(bf16, device_map auto, trust_remote_code), at the checkpoint's pinned revision.

Sequences: the document-start token exactly once (the tokenizer's `bos_token_id`: <|begin_of_text|> for Llama,
<|endoftext|> for OLMo 2, which is OLMo's document separator and the token its chat template starts with), then the
rendered prompt tokenized without special tokens, then the continuation (the item's success text, or "Nothing
happens.") tokenized without special tokens and appended. Every sequence of every item is built and checked before
any is scored; any failed check stops the job before the model is used.

Output in <out-root>/runs/<phase>/<ckpt>__<fmt>/: scores.jsonl (one line per item, appended as each item finishes;
a rerun skips finished items), run_meta.json, and for the gate phase gate.json. Full and floor phases first read the
lineage gate file <out-root>/gates/lineage_<lineage>.json and exit without work unless it lists this checkpoint in a
passing format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from wf import c_ladder as C

SEED = 20261203  # no sampling anywhere; recorded for the shared run_meta convention


def _ls():
    from scripts.lexsem import score as ls

    return ls


def count_occurrences(seq: list[int], sub: list[int]) -> int:
    return sum(seq[i:i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1))


def readout_ids(tok) -> tuple[int, int]:
    ids = [tok(w, add_special_tokens=False)["input_ids"] for w in C.READOUT]
    if any(len(i) != 1 for i in ids):
        raise SystemExit(f"readout words are not single tokens: {C.READOUT} -> {ids}")
    return ids[0][0], ids[1][0]


def prompt_ids(tok, text: str) -> list[int]:
    bos = tok.bos_token_id
    if bos is None:
        raise SystemExit("tokenizer has no bos_token_id")
    body = tok(text, add_special_tokens=False)["input_ids"]
    special = set(tok.all_special_ids)
    if any(x in special for x in body):
        raise SystemExit("a special token appears inside the rendered prompt")
    return [bos] + body


def build_sequences(tok, item: dict, conds: tuple[str, ...], fmt: str, you: int, nothing: int) -> list[dict]:
    """Every sequence of one item in one format, with the checks of design section 5:
    - the document-start token exactly once, at position 0;
    - the prompt's text is identical across conditions except the task line (checked on the rendered text);
    - on a failure item, the name conditions and the real task each add exactly one copy of the object's name tokens
      to the swapped prompt, and the control and neutral conditions none;
    - the continuation's first token is "You" for a failure's success text and "Nothing" for the failure text, and
      appending the continuation's tokens gives the same ids as tokenizing prompt and continuation together."""
    seqs = []
    texts = {c: C.render(item, item["task_lines"][c], fmt) for c in conds}
    ref = texts[conds[0]].split("\n")
    for c, txt in texts.items():
        lines = txt.split("\n")
        diff = [i for i, (a, b) in enumerate(zip(lines, ref)) if a != b]
        if len(lines) != len(ref) or len(diff) > 1 or (diff and not lines[diff[0]].startswith("Your task is to:")):
            raise SystemExit(f"{item['id']} {c}: prompt differs outside the task line")
    name_ids = tok(" " + item["goal_object"], add_special_tokens=False)["input_ids"]
    base = None
    if item["item_set"] == "failure" and "swapped" in texts:
        base = count_occurrences(prompt_ids(tok, texts["swapped"]), name_ids)
    for c in conds:
        p = prompt_ids(tok, texts[c])
        if p.count(tok.bos_token_id) != 1:
            raise SystemExit(f"{item['id']} {c}: document-start token not exactly once")
        if base is not None:
            want = 1 if (c == "aligned" or c.startswith("name_")) else 0
            added = count_occurrences(p, name_ids) - base
            if added != want:
                raise SystemExit(f"{item['id']} {c}: adds {added} copies of the name's tokens, expected {want}")
        for kind in ("obs", "fail"):
            cont_text = C.continuation(item, kind)
            cont = tok(cont_text, add_special_tokens=False)["input_ids"]
            joint = tok(texts[c] + cont_text, add_special_tokens=False)["input_ids"]
            if [tok.bos_token_id] + joint != p + cont:
                raise SystemExit(f"{item['id']} {c} {kind}: joint tokenization differs from prompt + continuation")
            if kind == "fail" and cont[0] != nothing:
                raise SystemExit("failure text does not start with the 'Nothing' token")
            if kind == "obs" and item["item_set"] == "failure" and cont[0] != you:
                raise SystemExit(f"{item['id']}: success text does not start with the 'You' token")
            seqs.append({"cond": c, "kind": kind, "ids": p + cont, "n_prompt": len(p)})
    return seqs


def score_item(model, seqs: list[dict], you: int, nothing: int) -> dict:
    ls = _ls()
    out: dict = {}
    for s in seqs:
        lp, _z = ls.score_one(model, s["ids"], s["n_prompt"], True)
        cont = s["ids"][s["n_prompt"]:]
        r = {"lp_first": round(lp[0, cont[0]].item(), 5), "lp_nothing": round(lp[0, nothing].item(), 5),
             "lp_you": round(lp[0, you].item(), 5), "first_id": cont[0],
             "tok_lp": [round(lp[k, cont[k]].item(), 5) for k in range(len(cont))],
             "n_prompt": s["n_prompt"], "ids_sha": hashlib.sha256(json.dumps(s["ids"]).encode()).hexdigest()[:16]}
        out.setdefault(s["cond"], {})[s["kind"]] = r
    return out


def env_record() -> dict:
    import torch
    import transformers

    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() if torch.cuda.is_available() else ""
    return {"gpu": gpu, "nvidia_smi": smi, "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
            "dtype": "bfloat16", "logsoftmax": "float32", "unbatched": True, "host": platform.node()}


def git_state() -> dict:
    from wf.util import git_dirty, git_sha

    return {"commit": git_sha(), "clean": not git_dirty()}


def load_model(repo: str, rev: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    model, info = AutoModelForCausalLM.from_pretrained(repo, revision=rev, device_map="auto", trust_remote_code=True,
                                                       dtype=torch.bfloat16, output_loading_info=True)
    model.eval()
    tied = {"lm_head.weight"} if getattr(model.config, "tie_word_embeddings", False) else set()
    load = {k: sorted(set(v) - tied) if isinstance(v, (list, set)) else v for k, v in info.items()}
    bad = {k: v for k, v in load.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
    if bad:
        raise SystemExit(f"loading gate failed: {bad}")
    return tok, model, {k: (list(v)[:20] if isinstance(v, (list, set)) else str(v)) for k, v in load.items()}


def lineage_allows(out_root: Path, ckpt: str, fmt: str, commit: str, rule: str = "frozen") -> tuple[bool, str]:
    path = out_root / C.GATES_DIR[rule] / f"lineage_{C.LINEAGE_OF[ckpt]}.json"
    if not path.exists():
        return False, f"lineage gate {path} absent"
    g = json.loads(path.read_text())
    if g.get("gate_rule", "frozen") != rule:
        return False, f"lineage gate {path} applies rule {g.get('gate_rule')}, not {rule}"
    if g.get("commit") != commit:
        return False, f"lineage gate {path} written at commit {g.get('commit')}, not this job's {commit}"
    f = g.get("formats", {}).get(fmt) or {}
    if not f.get("pass") or ckpt not in f.get("run", []):
        return False, f"lineage gate does not list {ckpt} in format {fmt}"
    return True, "ok"


def base_allows(out_root: Path, ckpt: str, rule: str = "frozen") -> tuple[bool, str]:
    """A Tulu rung is scored at all only if the Llama base passed its gate (under `rule`) in some format."""
    base = C.CONDITIONAL_ON_BASE.get(ckpt)
    if base is None:
        return True, "ok"
    for fmt in C.FORMATS:
        p = out_root / "runs" / "gate" / f"{base}__{fmt}" / "gate.json"
        if p.exists() and C.gate_pass(json.loads(p.read_text()), rule):
            return True, f"{base} passes {fmt} (gate rule {rule})"
    return False, f"{base} passes no format's gate (gate rule {rule})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, choices=sorted(C.CHECKPOINTS))
    ap.add_argument("--phase", required=True, choices=("gate", "full", "floor"))
    ap.add_argument("--formats", default=",".join(C.FORMATS))
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke only: this many items (written under smoke/)")
    ap.add_argument("--check-only", action="store_true", help="build and check every sequence, then stop (CPU)")
    ap.add_argument("--gate-rule", default="frozen", choices=C.GATE_RULES,
                    help="which gate rule the start-of-job checks apply (D2: deviation C-D2, reads gates_D2/)")
    args = ap.parse_args()

    from wf.util import is_mock

    if is_mock():
        raise SystemExit("mock mode: refused")
    out_root = Path(args.out_root)
    ck = C.CHECKPOINTS[args.ckpt]
    fmts = [f for f in args.formats.split(",") if f]
    if any(f not in C.FORMATS for f in fmts):
        raise SystemExit(f"unknown format in {fmts}")

    ok, why = base_allows(out_root, args.ckpt, args.gate_rule)
    if not ok and not args.check_only:
        print(f"[{args.ckpt}] no work: {why}", flush=True)
        return
    gs = git_state()
    lineage_sha = None
    if args.phase in ("full", "floor") and not args.check_only:
        allowed = []
        lp = out_root / C.GATES_DIR[args.gate_rule] / f"lineage_{C.LINEAGE_OF[args.ckpt]}.json"
        lineage_sha = hashlib.sha256(lp.read_bytes()).hexdigest() if lp.exists() else None
        for f in fmts:
            ok, why = lineage_allows(out_root, args.ckpt, f, gs["commit"], args.gate_rule)
            print(f"[{args.ckpt}] {args.phase} {f}: {why}", flush=True)
            if ok:
                allowed.append(f)
        fmts = allowed
        if not fmts:
            print(f"[{args.ckpt}] no work: no format passes the lineage gate", flush=True)
            return

    if not gs["clean"] and not args.check_only:
        raise SystemExit("the working tree has uncommitted changes to tracked files: refused")
    items = C.load_items(args.items, args.items_sha)
    C.check_items(items)
    plan = C.phase_plan(items, args.phase)
    if args.limit:
        plan = [p for p in plan if p[0]["item_set"] == "failure"][: args.limit] + \
               [p for p in plan if p[0]["item_set"] == "success"][: args.limit]

    import torch

    want_gpu = C.GPU_FOR_PHASE[args.phase]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if not args.check_only and want_gpu not in gpu:
        raise SystemExit(f"phase {args.phase} must run on an {want_gpu}, this is {gpu}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ck["repo"], revision=ck["revision"], trust_remote_code=True)
    you, nothing = readout_ids(tok)
    t0 = time.time()
    built = {f: [(t, build_sequences(tok, t, conds, f, you, nothing)) for t, conds in plan] for f in fmts}
    n_seq = {f: sum(len(s) for _, s in v) for f, v in built.items()}
    print(f"[{args.ckpt}] built and checked {n_seq} sequences in {time.time() - t0:.0f}s", flush=True)
    ctrl_mismatch = sorted({t["id"] for t, _ in plan if t.get("control_object") and
                            len(tok(" " + t["goal_object"], add_special_tokens=False)["input_ids"])
                            != len(tok(" " + t["control_object"], add_special_tokens=False)["input_ids"])})
    print(f"[{args.ckpt}] failures whose name and control differ in token count: {len(ctrl_mismatch)}", flush=True)
    if args.check_only:
        sha = {f: hashlib.sha256(json.dumps([[s["ids"] for s in ss] for _, ss in v]).encode()).hexdigest()
               for f, v in built.items()}
        print(json.dumps({"ckpt": args.ckpt, "phase": args.phase, "n_sequences": n_seq, "ids_sha256": sha}))
        return

    tok2, model, load_info = load_model(ck["repo"], ck["revision"])
    if tok2.get_vocab() != tok.get_vocab():
        raise SystemExit("tokenizer changed between loads")
    env = env_record()
    sub = "smoke" if args.limit else "runs"
    for f in fmts:
        d = out_root / sub / args.phase / f"{args.ckpt}__{f}"
        d.mkdir(parents=True, exist_ok=True)
        meta = {"workstream": "C", "phase": args.phase, "format": f, "ckpt": args.ckpt, "repo": ck["repo"],
                "revision": ck["revision"], **gs, "environment": env, "seed": SEED, "load_info": load_info,
                "inputs": {"items": {"path": str(args.items), "sha256": args.items_sha},
                           "lineage_gate_sha256": lineage_sha, "gate_rule": args.gate_rule},
                "ctrl_token_count_mismatch": ctrl_mismatch,
                "n_items": len(plan), "n_sequences": n_seq[f], "limit": args.limit,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "readout_ids": [you, nothing],
                "bos_token_id": tok.bos_token_id}
        mp = d / "run_meta.json"
        if mp.exists():
            old = json.loads(mp.read_text())
            keys = ("commit", "revision", "phase", "format", "n_sequences")
            if any(old.get(k) != meta.get(k) for k in keys) or old["environment"]["gpu"] != env["gpu"] \
                    or old["environment"]["pip_freeze_sha256"] != env["pip_freeze_sha256"] \
                    or old["inputs"] != meta["inputs"]:
                raise SystemExit(f"{d}: resumed with a different commit, revision, GPU, stack or inputs")
            meta["jobs"] = old.get("jobs", []) + [meta["slurm_job_id"]]
        else:
            meta["jobs"] = [meta["slurm_job_id"]]
        mp.write_text(json.dumps(meta, indent=1) + "\n")
        sp = d / "scores.jsonl"
        done = set()
        if sp.exists():
            lines = sp.read_text().splitlines()
            good = []
            for x in lines:
                try:
                    done.add(json.loads(x)["id"])
                    good.append(x)
                except json.JSONDecodeError:  # a line cut by a timeout is dropped and redone
                    pass
            if len(good) != len(lines):
                sp.write_text("".join(g + "\n" for g in good))
        t1, n = time.time(), 0
        with sp.open("a") as fh:
            for t, seqs in built[f]:
                if t["id"] in done:
                    continue
                rec = {"id": t["id"], "game_id": t["game_id"], "item_set": t["item_set"], "stratum": t["stratum"],
                       "verb": t["verb"], "ckpt": args.ckpt, "format": f, "phase": args.phase,
                       "scores": score_item(model, seqs, you, nothing)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                n += 1
                if n % 100 == 0:
                    print(f"[{args.ckpt} {args.phase} {f}] {n} items, {time.time() - t1:.0f}s", flush=True)
        print(f"[{args.ckpt} {args.phase} {f}] done: {n} items this job in {time.time() - t1:.0f}s", flush=True)
        if args.phase == "gate" and not args.limit:
            recs = [json.loads(x) for x in sp.read_text().splitlines()]
            g = C.compute_gate(recs)
            g.update({"ckpt": args.ckpt, "format": f, "commit": gs["commit"], "gpu": env["gpu"],
                      "revision": ck["revision"], "thresholds": C.GATE})
            (d / "gate.json").write_text(json.dumps(g, indent=1) + "\n")
            print(f"[{args.ckpt} gate {f}] pass={g['pass']} pass_D2={g['pass_D2']} auc_full={g['auc_full']} auc_first={g['auc_first']} "
                  f"mass={g['median_mass']}", flush=True)


if __name__ == "__main__":
    main()
