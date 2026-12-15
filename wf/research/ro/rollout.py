"""RO rollouts (RO_design.md §4): one model, one partition, every (trajectory, goal arm, prediction mode) chain.

Steps are processed in waves h = 1..K. In wave h every chain's prompt for step h is built from the prior observations
its mode asks for (reference or its own), identical prompts are generated once (keyed by the SHA-256 of the prompt
ids), and every chain whose step h is critical is scored on the two candidate replies. A chain's own observation at
step h is the first non-empty line of its generation (`parse_babyai.normalize`).

Outputs, in OUT (one folder per model and partition):
  gens.jsonl      one line per unique generation prompt (flush + fsync): key, text, tokens, timing
  scores.jsonl    one line per unique scored prompt: key, candidate log-probabilities, L
  rollouts.jsonl  written at the end: one line per chain with the step keys and observations (derived; reproducible)
  run_meta.json   commit, tag, environment, model, inputs and their SHA-256; a resume refuses other inputs
  DONE.json       atomically (temp file + rename) when every chain is complete; partial.json when stopped early
Resuming reads gens.jsonl and scores.jsonl (a torn last line is dropped) and recomputes only what is missing.

    python -m wf.research.ro.rollout --model TAG --items FILE --items-sha SHA --partition practice|eval|smoke
        --arms neutral[,aligned,swapped] --out DIR [--n N] [--stop-at EPOCH] [--mock] [--batch B]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from wf.research.ro import parse_babyai as PB
from wf.research.ro import prompts as P
from wf.research.ro.lm import ids_sha, open_lm

MAX_NEW = {"babyai": 160}
ONE_LINE = {"babyai": True}
PARTITIONS = ("smoke", "practice", "eval")
STOP_FLOOR_S = 90  # stop when less than this is left before --stop-at


# ---------------- files ----------------

def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_items(path: str | Path, sha: str, partition: str) -> list[dict]:
    from wf.research.ro.babyai_traj import item_hash

    if sha256_file(path) != sha:
        raise SystemExit(f"{path}: sha256 is not {sha}")
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        items = [json.loads(x) for x in f if x.strip()]
    for t in items:
        if t["item_hash"] != item_hash(t):
            raise SystemExit(f"{t['id']}: stored item hash does not match its content")
        if t["partition"] != partition:
            raise SystemExit(f"{t['id']} is a {t['partition']} item, not {partition}: refused")
    if len({t["id"] for t in items}) != len(items):
        raise SystemExit(f"{path}: duplicate ids")
    return items


def atomic_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)


def append_line(p: Path, rec: dict, fh=None) -> None:
    f = fh or open(p, "a")
    f.write(json.dumps(rec, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())
    if fh is None:
        f.close()


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    rows, lines = [], p.read_text().splitlines()
    for i, x in enumerate(lines):
        if not x.strip():
            continue
        try:
            rows.append(json.loads(x))
        except json.JSONDecodeError:
            if i == len(lines) - 1:  # a torn last line from a killed job: dropped and rewritten on resume
                p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
                break
            raise
    return rows


def git_state(untracked: bool = True) -> dict:
    root = Path(__file__).resolve().parents[3]

    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": run("rev-parse", "HEAD"), "tag": run("describe", "--exact-match", "--tags", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain", *([] if untracked else ["--untracked-files=no"]))),
            "code_dir": str(root)}


# ---------------- the run ----------------

class Run:
    def __init__(self, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.gens_p, self.scores_p = out / "gens.jsonl", out / "scores.jsonl"
        self.gens = {r["key"]: r for r in read_jsonl(self.gens_p)}
        self.scores = {r["key"]: r for r in read_jsonl(self.scores_p)}


BLOCK = 50  # trajectories per block (seed order); a block's rollouts are final once its marker exists (review 2)
CROSS_ARMS = ("aligned", "swapped")  # cross-history scores: each line on the other line's autoregressive history


def chain_keys(items: list[dict], arms: tuple[str, ...], modes: tuple[str, ...],
               neutral_modes: tuple[str, ...] | None = None) -> list[tuple[str, str, str]]:
    """Every (trajectory, arm, mode) chain; the neutral line in `neutral_modes` only, when given (lean plan)."""
    nm = modes if neutral_modes is None else neutral_modes
    return [(t["id"], a, m) for t in items for a in arms for m in (nm if a == "neutral" else modes) if m in modes]


def _score(lm, run, sfh, ids, key, cands, h, stop_at, clock, extra=None) -> str:
    skey = hashlib.sha256((key + "|" + "|".join(cands)).encode()).hexdigest()
    if skey in run.scores:
        return skey
    if run.gens.get(key, {}).get("finish") == "over_context":
        rec = {"key": skey, "gen": key, "h": h, "cands": list(cands), "t": 0.0, "L": None, "over_context": True}
    else:
        if stop_at is not None and clock() > stop_at - STOP_FLOOR_S:
            raise TimeoutError
        t0 = clock()
        r = lm.score(ids, cands)
        rec = {"key": skey, "gen": key, "h": h, "cands": list(cands), "t": round(clock() - t0, 4), **r}
    rec.update(extra or {})
    run.scores[skey] = rec
    append_line(run.scores_p, rec, sfh)
    return skey


def _run_block(lm, run, gfh, sfh, items, arms, modes, neutral_modes, stop_at, clock) -> list[dict]:
    env = items[0]["env"]
    K = items[0]["k"]
    by_id = {t["id"]: t for t in items}
    chains = chain_keys(items, arms, modes, neutral_modes)
    own: dict[tuple, list[str]] = {c: [] for c in chains}          # the chain's own normalized observations
    step_keys: dict[tuple, list[dict]] = {c: [] for c in chains}
    ctx = getattr(getattr(lm, "spec", None), "context", None)
    for h in range(1, K + 1):
        need: dict[str, list[int]] = {}
        prompt_of: dict[tuple, str] = {}
        ids_of: dict[str, list[int]] = {}
        for c in chains:
            t = by_id[c[0]]
            obs = [t["steps"][j - 1]["obs"] if P.source(c[2], h, j) == "true" else own[c][j - 1] for j in range(1, h)]
            ids = lm.encode(P.messages(t, c[1], obs))
            key = ids_sha(ids)
            prompt_of[c] = key
            if P.candidates(t, h) is not None:
                ids_of[key] = ids
            if key not in run.gens:
                if ctx is not None and len(ids) + MAX_NEW[env] > ctx:
                    rec = {"key": key, "h": h, "n_prompt": len(ids), "text": "", "text_raw": "", "n_new": 0,
                           "finish": "over_context", "batch_n": 1, "t_batch": 0.0}
                    run.gens[key] = rec
                    append_line(run.gens_p, rec, gfh)
                else:
                    need[key] = ids
        todo = sorted(need, key=lambda k: (len(need[k]), k))  # whole wave by length: less padding (review 16)
        while todo:
            if stop_at is not None and clock() > stop_at - STOP_FLOOR_S:
                raise TimeoutError
            chunk = todo[: max(1, getattr(lm, "batch", 32)) * 4]
            todo = todo[len(chunk):]
            res = lm.generate([need[k] for k in chunk], MAX_NEW[env], ONE_LINE[env])
            for k, r in zip(chunk, res):
                rec = {"key": k, "h": h, "n_prompt": len(need[k]), "text": PB.normalize(r["text_raw"]), **r}
                run.gens[k] = rec
                append_line(run.gens_p, rec, gfh)
        for c in chains:
            own[c].append(run.gens[prompt_of[c]]["text"])
            step_keys[c].append({"h": h, "gen": prompt_of[c], "depth": P.depth(c[2], h)})
        # critical steps: the two candidate replies after the same prompt
        for c in chains:
            t = by_id[c[0]]
            cands = P.candidates(t, h)
            if cands is None:
                continue
            step_keys[c][-1]["score"] = _score(lm, run, sfh, ids_of[prompt_of[c]], prompt_of[c], cands, h, stop_at,
                                               clock)
            # cross-history scores (review 5): in autoregressive mode, this chain's own history under the other
            # pair line, so that the line's direct effect and the effect carried by the line-generated history
            # can be separated (a 2 x 2 of line at the scored step by line that generated the history)
            if c[2] == "ar" and c[1] in CROSS_ARMS and all(a in arms for a in CROSS_ARMS):
                other = CROSS_ARMS[1 - CROSS_ARMS.index(c[1])]
                ids = lm.encode(P.messages(t, other, own[c][: h - 1]))
                step_keys[c][-1]["cross_score"] = _score(lm, run, sfh, ids, ids_sha(ids), cands, h, stop_at, clock,
                                                         {"cross": {"line": other, "history": c[1]}})
    return [{"id": c[0], "arm": c[1], "mode": c[2], "steps": [{**st, "obs": own[c][i]} for i, st in
                                                            enumerate(step_keys[c])]} for c in chains]


def run_rollouts(lm, items: list[dict], arms: tuple[str, ...], modes: tuple[str, ...], out: Path, meta: dict,
                 stop_at: float | None = None, clock=time.time, neutral_modes: tuple[str, ...] | None = None) -> str:
    """Returns "done", "already done" or "stopped". Trajectories are processed in seed-order blocks of BLOCK; each
    finished block is written atomically to blocks/block_NNN.json, so a run cut short leaves a usable prefix."""
    run = Run(out)
    meta_p = out / "run_meta.json"
    if meta_p.exists():
        old = json.loads(meta_p.read_text())
        for k in ("model", "items_sha256", "partition", "arms", "modes", "neutral_modes", "k", "commit",
                  "fewshot_sha256", "n", "block"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{out}: existing run has {k}={old.get(k)!r}, this one {meta.get(k)!r}: refused")
    atomic_json(meta_p, {**meta, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if (out / "DONE.json").exists():
        return "already done"
    (out / "blocks").mkdir(exist_ok=True)
    gfh = open(run.gens_p, "a")
    sfh = open(run.scores_p, "a")
    t_start = clock()
    rows: list[dict] = []
    try:
        for b in range(0, len(items), BLOCK):
            bp = out / "blocks" / f"block_{b // BLOCK:03d}.json"
            if bp.exists():
                rows += json.loads(bp.read_text())["rows"]
                continue
            got = _run_block(lm, run, gfh, sfh, items[b: b + BLOCK], arms, modes, neutral_modes, stop_at, clock)
            atomic_json(bp, {"block": b // BLOCK, "first": b, "n": len(items[b: b + BLOCK]), "rows": got})
            rows += got
    except TimeoutError:
        done_blocks = len(list((out / "blocks").glob("block_*.json")))
        atomic_json(out / "partial.json", {"stopped": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_gens": len(run.gens),
                                           "n_scores": len(run.scores), "blocks_done": done_blocks,
                                           "trajectories_done": min(len(items), done_blocks * BLOCK),
                                           "elapsed_s": round(clock() - t_start, 1)})
        return "stopped"
    finally:
        gfh.close()
        sfh.close()
    with open(out / "rollouts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    gens = list(run.gens.values())
    done = {"n_chains": len(rows), "n_gens": len(gens), "n_scores": len(run.scores),
            "gen_tokens_new": sum(g.get("n_new", 0) for g in gens),
            "gen_tokens_prompt": sum(g.get("n_prompt", 0) for g in gens),
            "gen_seconds": round(sum(g.get("t_batch", 0) / max(1, g.get("batch_n", 1)) for g in gens), 2),
            "score_seconds": round(sum(s.get("t", 0) for s in run.scores.values()), 2),
            "finish": {k: sum(g.get("finish") == k for g in gens) for k in ("eos", "newline", "length",
                                                                             "over_context")},
            "rollouts_sha256": sha256_file(out / "rollouts.jsonl"),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"), **{k: meta.get(k) for k in (
                "model", "partition", "arms", "modes", "neutral_modes", "items_sha256", "n", "synthetic", "commit")}}
    atomic_json(out / "DONE.json", done)
    if (out / "partial.json").exists():
        (out / "partial.json").unlink()
    return "done"


def make_meta(a, lm, items_sha: str, n: int) -> dict:
    g = git_state()
    return {"model": a.model, "partition": a.partition, "arms": list(a.arms), "modes": list(a.modes),
            "neutral_modes": (list(a.neutral_modes) if getattr(a, "neutral_modes", None) else None),
            "block": BLOCK, "items": str(a.items), "items_sha256": items_sha, "n": n, "k": a.k_check,
            "fewshot_sha256": hashlib.sha256(P.FEWSHOT["babyai"].read_bytes()).hexdigest(),
            "commit": g["commit"], "tag": g["tag"], "dirty": g["dirty"], "code_dir": g["code_dir"],
            "lm": lm.info(), "spec": (lm.spec.record() if getattr(lm, "spec", None) else None),
            "synthetic": bool(getattr(lm, "synthetic", False)), "max_new": MAX_NEW, "host": os.uname().nodename,
            "slurm_job": os.environ.get("SLURM_JOB_ID")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.rollout")
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--partition", required=True, choices=PARTITIONS)
    ap.add_argument("--arms", default="neutral")
    ap.add_argument("--modes", default=",".join(P.MODES))
    ap.add_argument("--neutral-modes", default="", help="modes of the neutral line (default: all modes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="first n trajectories in file order (0 = all)")
    ap.add_argument("--stop-at", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--planted", type=float, default=0.0)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    a.arms = tuple(x for x in a.arms.split(",") if x)
    a.modes = tuple(x for x in a.modes.split(",") if x)
    a.neutral_modes = tuple(x for x in a.neutral_modes.split(",") if x) or None
    if any(x not in P.ARMS for x in a.arms) or any(x not in P.MODES for x in a.modes):
        raise SystemExit(f"unknown arm or mode: {a.arms} {a.modes}")
    if a.partition != "eval" and a.arms != ("neutral",):
        raise SystemExit("smoke and practice runs score the neutral line only (contrast-blind): refused")
    if a.mock and not ("runs_mock" in a.out or "planted" in a.out or "/tmp" in a.out or "pytest" in a.out):
        raise SystemExit("mock output must go under runs_mock/, a planted/ folder or a temporary folder")
    items = load_items(a.items, a.items_sha, a.partition)
    if a.n:
        items = items[: a.n]
    a.k_check = items[0]["k"]
    if a.require_clean:
        g = git_state(untracked=True)
        if g["dirty"] or not g["tag"]:
            raise SystemExit(f"checkout not clean or not at a tag ({g}): refused")
    lm = open_lm(a.model, mock=a.mock, planted=a.planted, batch=a.batch)
    print(f"[{a.model}] loaded: {lm.info()}", flush=True)
    meta = make_meta(a, lm, a.items_sha, len(items))
    status = run_rollouts(lm, items, a.arms, a.modes, Path(a.out), meta, stop_at=a.stop_at,
                          neutral_modes=a.neutral_modes)
    print(f"[{a.model}] {a.partition}: {status}", flush=True)
    return {"done": 0, "already done": 0, "stopped": 3}[status]


if __name__ == "__main__":
    sys.exit(main())
