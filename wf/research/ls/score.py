"""LS scoring (design note, sections 5 and 8).

    python -m wf.research.ls.score --model TAG --partition smoke|practice|evaluation --root DIR [--n N]

Reads the frozen items (`DIR/items`, SHA-256 from `wf/research/ls/frozen.json`), scores every prompt type of the
partition (`build.PARTITION_ARMS`) for the first N items (default: all), and writes `DIR/<partition>/<model>/`:

- `run_meta.json`: commit, model, revision, spec, environment, GPU (a resumed run refuses any change);
- `tokenization_gate.json`: the gate on every prompt of the first item (all prompts share the template's structure);
  scoring stops if it fails;
- `scores.jsonl`: one record per item (its unit hash, and per prompt type the log-probabilities of "Yes" and "No", the
  top token and its log-probability), appended as each item finishes (checkpoint per unit);
- `timing.jsonl`: load and scoring seconds per invocation;
- `DONE.json`, written atomically (temporary file, then rename) only when every requested item is saved; its
  presence is the marker the job script and the analysis read.

Every sequence is scored alone and unpadded (batch size 1), bf16 weights, float32 log-softmax of the logits at the
next position. A dirty checkout and mock scores are refused for real runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from wf.research.ls import build as B
from wf.research.ls import encode as E
from wf.research.ls.models import ROSTER, Spec

FROZEN = Path(__file__).with_name("frozen.json")


def write_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def repair_tail(path: Path) -> bool:
    """Cut a torn last line (a job killed while writing) so the next append starts on a fresh line (review finding
    14). Returns True if something was cut."""
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    cut = data.rfind(b"\n") + 1
    with path.open("r+b") as f:
        f.truncate(cut)
    return True


def read_jsonl(path: Path) -> list[dict]:
    """Records of a JSONL file; a torn last line (a job killed while writing) is dropped, any other bad line refused."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    out = []
    for i, x in enumerate(lines):
        if not x.strip():
            continue
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise SystemExit(f"{path}: line {i + 1} is not JSON")
    return out


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001 - outside a checkout
            return ""
    return {"commit": run("rev-parse", "HEAD"),
            # untracked files under wf/ or pace/ could be imported or run unnoticed (review finding 20)
            "clean": run("status", "--porcelain", "--untracked-files=normal", "--", "wf", "pace", "scripts") == ""
            and run("status", "--porcelain", "--untracked-files=no") == "",
            "tag": run("describe", "--tags", "--exact-match", "HEAD")}


def frozen() -> dict:
    return json.loads(FROZEN.read_text())


def load_partition(root: Path, partition: str) -> list[dict]:
    fz = frozen()["items"][partition]
    return B.load_items(root / "items" / fz["file"], fz["sha256"])


# ----------------------------------------------------------------------------- the scoring loop (model-free)


def score_units(items: list[dict], arms: tuple[str, ...], out: Path, scorer: Callable[[list[dict]], dict],
                log_every: int = 5) -> int:
    """Score each item not yet saved and append it at once. `scorer(messages)` returns the readout of one prompt.
    A saved item whose prompts differ (unit hash) stops the run."""
    sp = out / "scores.jsonl"
    if repair_tail(sp):
        print(f"{sp}: a torn last line was cut before resuming", flush=True)
    done = {r["item"]: r["unit_hash"] for r in read_jsonl(sp)}
    n_new, t0 = 0, time.time()
    for i, it in enumerate(items):
        h = B.unit_hash(it, arms)
        if it["id"] in done:
            if done[it["id"]] != h:
                raise SystemExit(f"{it['id']}: saved scores were made for different prompts")
            continue
        res = {}
        for pt, msgs in B.unit_prompts(it, arms):
            v = scorer(msgs)
            if not all(math.isfinite(v[k]) for k in ("lp_yes", "lp_no")):
                raise SystemExit(f"{it['id']} {pt.key}: non-finite readout")
            res[pt.key] = v
        append_jsonl(sp, {"item": it["id"], "unit_hash": h, "item_hash": it["item_hash"], "scores": res})
        n_new += 1
        if n_new % log_every == 0:
            print(f"[{i + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    return n_new


def mark_done(out: Path, items: list[dict], arms: tuple[str, ...], meta: dict) -> dict:
    """Write DONE.json only if every requested item is saved with its current prompts."""
    recs = {r["item"]: r for r in read_jsonl(out / "scores.jsonl")}
    want = {t["id"]: B.unit_hash(t, arms) for t in items}
    missing = [i for i in want if i not in recs or recs[i]["unit_hash"] != want[i]]
    if missing:
        raise SystemExit(f"{out}: {len(missing)} items missing or stale; DONE not written")
    n_prompts = len(B.prompt_types(arms))
    bad = [i for i in want if len(recs[i]["scores"]) != n_prompts]
    if bad:
        raise SystemExit(f"{out}: incomplete prompt sets for {bad[:3]}")
    done = {"n_items": len(items), "items": sorted(want), "n_prompts_per_item": n_prompts,
            "scores_sha256": file_sha(out / "scores.jsonl"), **{k: meta[k] for k in ("commit", "model", "revision")}}
    write_atomic(out / "DONE.json", done)
    return done


def check_meta(out: Path, meta: dict) -> None:
    mp = out / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "revision", "items_sha256", "arms", "env", "gpu"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{out}: {k} changed since the saved work ({old.get(k)!r} -> {meta.get(k)!r})")
    write_atomic(mp, meta)


# ----------------------------------------------------------------------------- the model


def load_model(spec: Spec):
    import re

    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, trust_remote_code=True)
    cls = transformers.AutoModelForCausalLM if spec.model_class == "causal" else transformers.AutoModelForImageTextToText
    # attention pinned to SDPA for every model (review finding 20; recorded in run_meta's env)
    model, info = cls.from_pretrained(spec.hf_id, revision=spec.revision, device_map="auto", trust_remote_code=True,
                                      dtype=torch.bfloat16, output_loading_info=True, attn_implementation="sdpa")
    pat = re.compile(spec.unexpected_keys_allowed) if spec.unexpected_keys_allowed else None
    unexpected = [k for k in (info.get("unexpected_keys") or []) if pat is None or not pat.search(k)]
    off_gpu = sorted(k for k, v in (getattr(model, "hf_device_map", None) or {}).items() if str(v) in ("cpu", "disk"))
    problems = ([f"missing: {k}" for k in sorted(info.get("missing_keys") or [])]
                + [f"mismatched: {k}" for k in (info.get("mismatched_keys") or [])]
                + [f"unexpected: {k}" for k in sorted(unexpected)] + [f"off the GPU: {k}" for k in off_gpu])
    if problems:
        raise SystemExit(f"{spec.tag}: loading check failed: {problems[:5]}")
    model.eval()
    load_info = {"n_unexpected_allowed": len(info.get("unexpected_keys") or []) - len(unexpected),
                 "devices": sorted({str(v) for v in (getattr(model, "hf_device_map", None) or {}).values()})}
    return tok, model, load_info


def environment(model: Any = None) -> dict:
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "dtype": "bfloat16", "batch_size": 1, "padding": "none",
            "attn": getattr(getattr(model, "config", None), "_attn_implementation", None)}


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def forward_last(model: Any, ids: list[int], cands: tuple[int, int]) -> dict:
    import torch

    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.tensor([ids], device=dev)
        try:
            logits = model(input_ids=x, logits_to_keep=1).logits[0, -1]
        except TypeError:  # a class without logits_to_keep: full logits, same last position
            logits = model(input_ids=x).logits[0, -1]
    lp = torch.log_softmax(logits.float(), dim=-1)
    top = int(torch.argmax(lp).item())
    return {"lp_yes": round(lp[cands[0]].item(), 6), "lp_no": round(lp[cands[1]].item(), 6), "top": top,
            "lp_top": round(lp[top].item(), 6), "n_tok": len(ids)}


def model_scorer(tok: Any, model: Any, spec: Spec, cands: tuple[int, int]) -> Callable[[list[dict]], dict]:
    def scorer(msgs: list[dict]) -> dict:
        ids, _ = E.encode(tok, spec, msgs, cands)
        return forward_last(model, ids, cands)
    return scorer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ls.score")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--partition", required=True, choices=("smoke", "practice", "evaluation"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=0, help="first N items (default: all)")
    a = ap.parse_args(argv)
    spec = ROSTER[a.model]
    root = Path(a.root)
    items = load_partition(root, a.partition)
    if a.n:
        items = items[: a.n]
    arms = B.PARTITION_ARMS[a.partition]
    out = root / a.partition / a.model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        have = set(json.loads((out / "DONE.json").read_text())["items"])
        if {t["id"] for t in items} <= have:
            print(f"{out}: DONE.json covers the requested items; nothing to do", flush=True)
            return 0
        print(f"{out}: DONE.json covers fewer items than requested; resuming to {len(items)}", flush=True)
    g = git_state()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if os.environ.get("WF_MOCK_SCORE") == "1":
        raise SystemExit("mock scores are never written for LS")
    t_load = time.time()
    tok, model, load_info = load_model(spec)
    meta = {"study": "LS", "partition": a.partition, "model": spec.tag, "revision": spec.revision,
            "spec": spec.record(), "commit": g["commit"], "tag": g["tag"], "arms": list(arms),
            "items_sha256": frozen()["items"][a.partition]["sha256"], "n_items": len(items), "gpu": gpu_name(),
            "env": environment(model), "load": load_info, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    check_meta(out, meta)
    first = [m for _, m in B.unit_prompts(items[0], arms)]
    tg = E.gate(tok, spec, first)
    write_atomic(out / "tokenization_gate.json", tg)
    if not tg["ok"]:
        raise SystemExit(f"tokenization gate failed: {tg['problems'][:3]}")
    cands = tuple(tg["candidates"])
    t0 = time.time()
    n_new = score_units(items, arms, out, model_scorer(tok, model, spec, cands))
    append_jsonl(out / "timing.jsonl", {"load_s": round(t0 - t_load, 1), "score_s": round(time.time() - t0, 1),
                                        "n_items_scored": n_new, "n_prompts_scored": n_new * len(B.prompt_types(arms)),
                                        "gpu": meta["gpu"], "slurm_job_id": meta["slurm_job_id"]})
    done = mark_done(out, items, arms, meta)
    print(f"[{spec.tag}] {a.partition}: {done['n_items']} items complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
