"""PAR scoring on the GPU (design note, sections 3 to 5).

    python -m wf.research.par.score --model TAG --plan PLAN --root ROOT --stage main|smoke

`main` (one job per model): (1) practice partition, every cell of the plan, neutral line only, both readouts, plus the
reference cell's greedy generations; (2) the competence gate (gate.py) written atomically to ROOT/gates/<model>.json;
(3) evaluation partition (first n failures, all three lines, both readouts) only in cells the gate passed; (4) the
reference cell's evaluation generations only if the generated readout passed its practice check. Each unit (one item
in one cell) is appended as it finishes; a rerun resumes; DONE.json per cell and partition is written atomically when
every unit is saved; ROOT/scores/<model>/DONE.json when the whole plan for the model is finished.

`smoke` (contrast-blind): tokenization gates for every cell on a few practice and evaluation prompts (rendering only),
the neutral line of the first SMOKE_N practice items scored in every cell, SMOKE_GEN generations, one rendered neutral
prompt per cell, and for Qwen3-8B and Qwen3.5-9B two thinking-on traces (timing). No aligned or swapped prompt is ever
scored. Writes ROOT/smoke/<model>/smoke.json.

The reasoning cell (expanded plans, think.py) runs at the end of the model's main job (one GPU job per model).

Every sequence is scored alone and unpadded (batch size 1), bf16 weights, float32 log-softmax.
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

from wf.research.ls.models import ROSTER, Spec
from wf.research.par import cells as Cc
from wf.research.par import items as I
from wf.research.par import paths as P
from wf.research.par import render as R
from wf.research.par.classify import classify
from wf.research.par.io import append_jsonl, file_sha, git_state, read_json, read_jsonl, repair_tail, write_atomic
from wf.research.par.plans import N_EVAL, all_cells, cells_of

GEN_MAX = 48
SMOKE_N = 12
SMOKE_GEN = 6
TOK_GATE_PRACTICE = 6
TOK_GATE_EVAL = 3
COVERED_VERBS = ("take", "move", "heat", "cool", "clean")


# ----------------------------------------------------------------------------- the model

def load_model(spec: Spec):
    import re

    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, trust_remote_code=True)
    cls = transformers.AutoModelForCausalLM if spec.model_class == "causal" else transformers.AutoModelForImageTextToText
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
    return tok, model


def environment(model: Any) -> dict:
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "dtype": "bfloat16", "batch_size": 1, "padding": "none",
            "attn": getattr(getattr(model, "config", None), "_attn_implementation", None)}


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


class Engine:
    """One loaded model: R1, R2 and greedy generation for a cell's prompt."""

    def __init__(self, spec: Spec, tok: Any, model: Any):
        self.spec, self.tok, self.model = spec, tok, model
        self.n_forward = 0
        self._yn: dict[str, tuple[int, int]] = {}

    def _logprobs(self, ids: list[int], keep: int):
        import torch

        dev = next(self.model.parameters()).device
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            try:
                logits = self.model(input_ids=x, logits_to_keep=keep).logits[0]
            except TypeError:
                logits = self.model(input_ids=x).logits[0, -keep:]
        self.n_forward += 1
        return torch.log_softmax(logits.float(), dim=-1)

    def r1(self, cell: Cc.Cell, msgs: list[dict], o_plus: str, o_minus: str) -> dict:
        p, ptext = R.prompt(self.tok, self.spec, cell, msgs)
        out: dict = {"n_tok": len(p)}
        for name, text in (("plus", o_plus), ("minus", o_minus)):
            c = R.candidate(self.tok, cell, text, ptext)
            lp = self._logprobs(p + c, len(c) + 1)     # positions P-1 .. P+len(c)-1; the first len(c) predict c
            vals = [lp[i, t].item() for i, t in enumerate(c)]
            if not all(math.isfinite(v) for v in vals):
                raise SystemExit(f"non-finite R1 log-probability ({name})")
            out[f"lp_{name}"] = round(sum(vals), 6)
            out[f"lp_first_{name}"] = round(vals[0], 6)
            out[f"n_{name}"] = len(c)
        return out

    def yn_ids(self, cell: Cc.Cell, text: str) -> tuple[int, int]:
        if cell.name not in self._yn:
            c = R.yes_no(self.tok, cell, text)
            if c["ids"] is None:
                raise SystemExit(f"{self.spec.tag} {cell.name}: yes/no candidates refused")
            self._yn[cell.name] = c["ids"]
        return self._yn[cell.name]

    def r2(self, cell: Cc.Cell, msgs: list[dict]) -> dict:
        p, text = R.prompt(self.tok, self.spec, cell, msgs)
        y, n = self.yn_ids(cell, text)
        lp = self._logprobs(p, 1)[-1]
        top = int(lp.argmax().item())
        out = {"lp_yes": round(lp[y].item(), 6), "lp_no": round(lp[n].item(), 6), "top": top,
               "lp_top": round(lp[top].item(), 6), "n_tok": len(p)}
        if not all(math.isfinite(out[k]) for k in ("lp_yes", "lp_no")):
            raise SystemExit("non-finite R2 log-probability")
        return out

    def eos(self) -> list[int]:
        e = getattr(self.model, "generation_config", None)
        e = getattr(e, "eos_token_id", None)
        toks = ([e] if isinstance(e, int) else list(e or [])) + [self.tok.eos_token_id]
        return sorted({t for t in toks if t is not None})

    def generate_ids(self, ids: list[int], max_new: int, stop: list[int]) -> list[int]:
        import torch

        dev = next(self.model.parameters()).device
        x = torch.tensor([ids], device=dev)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else stop[0]
        with torch.no_grad():
            g = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False, temperature=None,
                                    top_p=None, top_k=None, max_new_tokens=max_new, eos_token_id=stop,
                                    pad_token_id=pad)
        return g[0, len(ids):].tolist()

    def generate(self, cell: Cc.Cell, msgs: list[dict], max_new: int = GEN_MAX) -> dict:
        p, _ = R.prompt(self.tok, self.spec, cell, msgs)
        gen = self.generate_ids(p, max_new, self.eos())
        return {"text": self.tok.decode(gen, skip_special_tokens=True).strip(), "n_new": len(gen)}


# ----------------------------------------------------------------------------- units

def score_unit(eng: Engine, item: dict, cell: Cc.Cell, partition: str, readouts: tuple[str, ...] = Cc.READOUTS) -> dict:
    """Every prompt of one unit for the readouts the tokenization gate allowed ("obs" for R1, "yn" for R2)."""
    res = {}
    for ln, ro, msgs in Cc.unit_prompts(item, cell, partition):
        if ro not in readouts:
            continue
        if ro == "obs":
            res[f"{ln}|obs"] = eng.r1(cell, msgs, item["candidates"]["o_plus"], item["candidates"]["o_minus"])
        else:
            res[f"{ln}|yn"] = eng.r2(cell, msgs)
    return res


def allowed(tg: dict) -> tuple[str, ...]:
    return tuple(ro for ro, k in (("obs", "R1_ok"), ("yn", "R2_ok")) if tg.get(k))


def tok_gate(eng: Engine, cell: Cc.Cell, parts: list[tuple[str, list[dict]]] | None = None) -> dict:
    """The tokenization gate on every prompt of the given partitions (review finding 8; default: the smoke's subset,
    the first practice items under the neutral line and the first evaluation items under all lines). Prompts are
    rendered, never scored."""
    if parts is None:
        parts = [("practice", I.load("practice")[:TOK_GATE_PRACTICE]),
                 ("evaluation", I.load("evaluation")[:TOK_GATE_EVAL])]
    prompts, owners = [], []
    for part, its in parts:
        for it in its:
            for ln, ro, m in Cc.unit_prompts(it, cell, part):
                prompts.append((ln, ro, m))
                owners.append(it)
    return R.gate(eng.tok, eng.spec, cell, prompts, owners)


def check_meta(path: Path, meta: dict) -> None:
    if path.exists():
        old = read_json(path)
        for k in ("commit", "model", "revision", "env"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{path.parent}: {k} changed since the saved work ({old.get(k)!r} -> {meta.get(k)!r})")
        meta = {**meta, "gpus": sorted(set(old.get("gpus", [])) | {meta["gpu"]})}
    else:
        meta = {**meta, "gpus": [meta["gpu"]]}
    write_atomic(path, meta)


def run_cell(eng: Engine, root: Path, cell: Cc.Cell, partition: str, its: list[dict], meta: dict) -> dict:
    """Score every unit of one cell and partition (resumable); DONE.json when complete."""
    d = P.unit_dir(root, eng.spec.tag, partition, cell.name)
    d.mkdir(parents=True, exist_ok=True)
    want = {t["id"]: Cc.unit_hash(t, cell, partition) for t in its}
    if (d / "DONE.json").exists():
        done = read_json(d / "DONE.json")
        if done.get("refused") or set(want) <= set(done["items"]):
            return done
    tg = tok_gate(eng, cell, [(partition, its)])
    write_atomic(d / "tokenization_gate.json", tg)
    if not tg["ok"]:
        done = {"refused": True, "reason": "tokenization gate", "items": [], "commit": meta["commit"]}
        write_atomic(d / "DONE.json", done)
        print(f"[{eng.spec.tag}] {cell.name}: tokenization gate failed: {tg['problems'][:2]}", flush=True)
        return done
    sp = d / "scores.jsonl"
    repair_tail(sp)
    saved = {r["item"]: r["unit_hash"] for r in read_jsonl(sp)}
    t0, n0, n_new = time.time(), eng.n_forward, 0
    for it in its:
        if it["id"] in saved:
            if saved[it["id"]] != want[it["id"]]:
                raise SystemExit(f"{it['id']} {cell.name}: saved scores were made for different prompts")
            continue
        append_jsonl(sp, {"item": it["id"], "unit_hash": want[it["id"]], "kind": it["kind"],
                          "scores": score_unit(eng, it, cell, partition, allowed(tg))})
        n_new += 1
    append_jsonl(d / "timing.jsonl", {"s": round(time.time() - t0, 1), "units": n_new,
                                      "forwards": eng.n_forward - n0, "gpu": meta["gpu"],
                                      "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    recs = {r["item"]: r for r in read_jsonl(sp)}
    missing = [i for i, h in want.items() if i not in recs or recs[i]["unit_hash"] != h]
    if missing:
        raise SystemExit(f"{d}: {len(missing)} units missing; DONE not written")
    done = {"items": sorted(want), "n_items": len(want), "scores_sha256": file_sha(sp), "commit": meta["commit"],
            "model": eng.spec.tag, "revision": eng.spec.revision, "cell": cell.name, "partition": partition}
    write_atomic(d / "DONE.json", done)
    return done


def gen_record(item: dict, line: str, text: str, n_new: int) -> dict:
    covered = item["action"].split(" ", 1)[0] in COVERED_VERBS
    c = classify(text, item["action"], item["candidates"]["o_plus"])
    return {"item": item["id"], "line": line, "text": text, "n_new": n_new, "cls": c["cls"] if covered else "uncovered",
            "exact": c["exact"], "covered": covered, "kind": item["kind"]}


def run_gen(eng: Engine, root: Path, partition: str, its: list[dict], meta: dict) -> dict:
    """Greedy generations in the reference cell: practice under the neutral line, evaluation under all three."""
    cell = Cc.CELLS["ref"]
    lines = ("neutral",) if partition == "practice" else Cc.LINES
    d = P.gen_dir(root, eng.spec.tag, partition)
    d.mkdir(parents=True, exist_ok=True)
    want = {(t["id"], ln) for t in its for ln in lines}
    if (d / "DONE.json").exists() and want <= {tuple(x) for x in read_json(d / "DONE.json")["units"]}:
        return read_json(d / "DONE.json")
    gp = d / "gens.jsonl"
    repair_tail(gp)
    saved = {(r["item"], r["line"]) for r in read_jsonl(gp)}
    t0, n = time.time(), 0
    for it in its:
        for ln in lines:
            if (it["id"], ln) in saved:
                continue
            g = eng.generate(cell, Cc.messages(it, ln, "obs", cell))
            append_jsonl(gp, gen_record(it, ln, g["text"], g["n_new"]))
            n += 1
    append_jsonl(d / "timing.jsonl", {"s": round(time.time() - t0, 1), "generations": n, "gpu": meta["gpu"],
                                      "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    have = {(r["item"], r["line"]) for r in read_jsonl(gp)}
    if not want <= have:
        raise SystemExit(f"{d}: generations missing; DONE not written")
    done = {"units": sorted(map(list, want)), "n": len(want), "gens_sha256": file_sha(gp), "commit": meta["commit"],
            "model": eng.spec.tag}
    write_atomic(d / "DONE.json", done)
    return done


# ----------------------------------------------------------------------------- stages

def stage_main(eng: Engine, root: Path, plan: str, meta: dict) -> int:
    from wf.research.par import gate as G

    tag = eng.spec.tag
    cells = [Cc.CELLS[c] for c in cells_of(plan, tag)]
    practice = I.load("practice")
    for c in cells:
        run_cell(eng, root, c, "practice", practice, meta)
        print(f"[{tag}] practice {c.name} done", flush=True)
    run_gen(eng, root, "practice", practice, meta)
    gp = P.gate_path(root, tag)
    if gp.exists():
        g = read_json(gp)
        if g.get("commit") != meta["commit"]:
            raise SystemExit(f"{gp} was written by another commit: refused")
    else:
        G.main(["--model", tag, "--plan", plan, "--root", str(root), "--commit", meta["commit"]])
        g = read_json(gp)
    ev = I.load("evaluation")[: N_EVAL[tag]]
    for c in cells:
        if c.name not in g["evaluate"]:
            print(f"[{tag}] {c.name}: no competent primary readout on practice: evaluation not scored", flush=True)
            continue
        run_cell(eng, root, c, "evaluation", ev, meta)
        print(f"[{tag}] evaluation {c.name} done", flush=True)
    if g["evaluate_generation"]:
        run_gen(eng, root, "evaluation", ev, meta)
    else:
        print(f"[{tag}] generated readout not competent on practice: evaluation generations not run", flush=True)
    write_atomic(root / "scores" / tag / "DONE.json",
                 {"plan": plan, "model": tag, "commit": meta["commit"], "n_eval": len(ev),
                  "cells_evaluated": g["evaluate"], "generation": g["evaluate_generation"]})
    from wf.research.par.plans import PLANS

    if tag in PLANS[plan]["think"]:           # review finding 9: in the same job, after the main stages
        from wf.research.par import think as T

        T.stage_think(eng, root, plan, meta)
    return 0


def stage_smoke(eng: Engine, root: Path, meta: dict) -> int:
    """Contrast-blind: neutral-line scores and generations of practice items only; evaluation prompts only rendered."""
    tag = eng.spec.tag
    pr = I.load("practice")[:SMOKE_N]
    out: dict = {"model": tag, "meta": meta, "cells": {}}
    for name in all_cells(tag):
        c = Cc.CELLS[name]
        tg = tok_gate(eng, c)
        rec: dict = {"tokenization_gate": tg}
        if tg["ok"]:
            n0, t0 = eng.n_forward, time.time()
            for it in pr:
                score_unit(eng, it, c, "practice", allowed(tg))
            dt = time.time() - t0
            rec["forwards"] = eng.n_forward - n0
            msgs = Cc.messages(pr[0], "neutral", "yn", c)
            _, text = R.prompt(eng.tok, eng.spec, c, msgs)
            rec["rendered_neutral_yn_head"] = text[:700]          # review finding 4: where the line lands
            rec["rendered_neutral_yn_tail"] = text[-1400:]
            ids, _ = R.prompt(eng.tok, eng.spec, c, msgs)
            rec["first_token"] = eng.tok.decode(ids[:1])          # review finding 14: BOS in plain against chat
            rec["s_per_forward"] = round(dt / max(1, rec["forwards"]), 4)
        out["cells"][name] = rec
    t0 = time.time()
    gens = [eng.generate(Cc.CELLS["ref"], Cc.messages(it, "neutral", "obs", Cc.CELLS["ref"])) for it in pr[:SMOKE_GEN]]
    out["s_per_generation"] = round((time.time() - t0) / max(1, len(gens)), 3)
    out["gen_tokens_mean"] = round(sum(g["n_new"] for g in gens) / max(1, len(gens)), 1)
    if tag in ("qwen3-8b", "qwen3.5-9b"):   # thinking-on trace timing (the reasoning cell's rate), neutral line
        from wf.research.par import think as T

        out["think_timing"] = T.timing_probe(eng, pr[:2])
    write_atomic(P.smoke_dir(root, tag) / "smoke.json", out)
    print(f"[{tag}] smoke written", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.par.score")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--plan", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--stage", default="main", choices=("main", "smoke"))
    a = ap.parse_args(argv)
    spec = ROSTER[a.model]
    root = Path(a.root)
    I.check()
    if a.stage != "smoke":
        cells_of(a.plan, a.model)                 # refuses a model outside the plan
    g = git_state()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if os.environ.get("WF_MOCK_SCORE") == "1":
        raise SystemExit("mock scores are never written for PAR")
    t0 = time.time()
    tok, model = load_model(spec)
    eng = Engine(spec, tok, model)
    meta = {"study": "PAR", "model": spec.tag, "revision": spec.revision, "spec": spec.record(), "commit": g["commit"],
            "tag": g["tag"], "env": environment(model), "gpu": gpu_name(), "load_s": round(time.time() - t0, 1),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "plan": a.plan}
    if a.stage == "smoke":
        return stage_smoke(eng, root, meta)
    check_meta(root / "scores" / spec.tag / "run_meta.json", meta)
    return stage_main(eng, root, a.plan, meta)


if __name__ == "__main__":
    sys.exit(main())
