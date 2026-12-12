"""W8LM closed loop: W8's planner (wf.research.w8.planner, unchanged) driven by a language model's yes/no scores
(notes/research/W8LM_design.md, sections 3 and 6).

A *scorer* is any function from a list of chat prompts to a list of (L, mass); the language model's is
`ChatYesNo.score`, the tests' is an exact-probability scorer with planted biases. A *transform* maps L to the log-odds
the planner reads: the per-model calibration map (primary) or the identity (raw, secondary).

On top of W8's lockstep loop, each run records, per episode, its *first divergence* from the oracle: the first planner
step at which the action chosen from the model's probabilities differs from the action the same planner would choose
from the exact interventional probabilities on the same history. At that step only, the same six takes are scored
again under the OTHER condition's prompt (with the task line if the run is without it, and the reverse), and the
decision those scores would give is recorded. Before the first divergence the run's history equals the oracle's, so
the episode's whole loss against the oracle follows from that one choice (design section 6.3).

Episodes run in blocks of BLOCK; each (model, variant, condition, block) is written whole with a DONE marker naming the
commit and the episodes' specification hashes, and a rerun skips it (per-unit resume).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from wf.research.w8 import planner as PL
from wf.research.w8.sim import PRIMARY, git_head
from wf.research.w8lm import prompts as PR

BLOCK = 100
MAIN_SEED = 4027        # W8 used 2026 to 2029, W8b 3027 to 3029; W8LM's main set is 4027, its smoke set 4127
SMOKE_SEED = 4127
N_TARGET = 1000         # episodes per model and condition, primary variant (W8 section 8, step 4)
N_MIN = 300             # fewer complete paired episodes: the primary test is "not computed"
N_RAW_TARGET = 500      # secondary (raw scores) variant
SMOKE_EPISODES, SMOKE_RAW = 20, 10   # smoke loop: episodes per condition, calibrated and raw


def params() -> PL.Params:
    return PL.Params(**PRIMARY)


def main_specs(n: int = N_TARGET) -> list:
    return PL.make_specs(params(), MAIN_SEED, n)


def other(cond: str) -> str:
    return "without" if cond == "with" else "with"


def sigmoid(x):
    return PL.sigmoid(x)


def run_block(score, transform, specs: list, cond: str, log: list | None = None) -> list:
    """Closed loop over `specs` with the model asked under `cond`. Returns W8's per-episode records, each with its log
    (per step: action, observation, p_hat, exact probabilities), `L` (the raw score per step), and `div` (the first
    divergence from the oracle, or None)."""
    prm = params()
    div: dict = {}
    raw: dict = {}

    def predict(states):
        uniq: dict = {}
        rows = []
        for st in states:
            row = []
            for q in st.queries():
                m = PR.planner_messages(st.goal, st.hist, q, cond)
                h = PR.msg_hash(m)
                uniq.setdefault(h, m)
                row.append(h)
            rows.append(row)
        keys = list(uniq)
        sc = dict(zip(keys, score([uniq[k] for k in keys])))
        if log is not None:
            log.extend({"h": k, "L": sc[k][0], "mass": sc[k][1]} for k in keys)
        out, pending = [], []
        for st, row in zip(states, rows):
            L = np.array([sc[h][0] for h in row])
            mass = np.array([sc[h][1] for h in row])
            p_hat = sigmoid(transform(L))
            raw.setdefault(st.spec.eid, []).append({"L": [float(x) for x in L], "mass": [float(x) for x in mass]})
            if st.spec.eid not in div:
                exact = PL.exact_take_probs(prm.gen, st.goal, st.hist, st.goal)
                dec, odec = st.decide(p_hat), st.decide(exact)
                if dec != odec:
                    kind = None
                    if dec[0] == "take" and exact[dec[2] - 1] <= 1e-12:
                        kind = PL.settled_kind(st.know, st.goal, dec[2])
                    div[st.spec.eid] = {"t": prm.H - st.steps_left, "action": list(dec), "oracle_action": list(odec),
                                        "p_hat": [float(x) for x in p_hat], "exact": [float(x) for x in exact],
                                        "L": [float(x) for x in L], "settled_kind": kind,
                                        "steps_left": st.steps_left, "takes_left": st.takes_left}
                    pending.append(st)
            out.append(p_hat)
        if pending:                                                       # the other condition, same states
            cu: dict = {}
            crow = []
            for st in pending:
                r = []
                for q in st.queries():
                    m = PR.planner_messages(st.goal, st.hist, q, other(cond))
                    h = PR.msg_hash(m)
                    cu.setdefault(h, m)
                    r.append(h)
                crow.append(r)
            ck = list(cu)
            cs = dict(zip(ck, score([cu[k] for k in ck])))
            if log is not None:
                log.extend({"h": k, "L": cs[k][0], "mass": cs[k][1], "cf": True} for k in ck)
            for st, r in zip(pending, crow):
                Lc = np.array([cs[h][0] for h in r])
                pc = sigmoid(transform(Lc))
                d = div[st.spec.eid]
                d["other_L"] = [float(x) for x in Lc]
                d["other_p_hat"] = [float(x) for x in pc]
                d["other_action"] = list(st.decide(pc))
        return out

    recs = PL.run_lockstep(specs, prm, predict)
    for r in recs:
        r["div"] = div.get(r["eid"])
        r["L"] = raw.get(r["eid"], [])
        r["condition"] = cond
    return recs


# ------------------------------------------------------------------------------------------------ files


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def read_json(path: Path):
    try:
        return json.load(open(path))
    except Exception:  # noqa: BLE001  (absent or torn)
        return None


def read_jsonl(path: Path) -> list:
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def block_paths(root: Path, variant: str, cond: str, b: int) -> tuple[Path, Path]:
    d = Path(root) / variant / cond
    return d / f"block_{b:02d}.jsonl", d / f"block_{b:02d}.DONE"


def run_blocks(root: Path, variant: str, score, transform, specs: list, blocks: list, deadline: float | None,
               commit: str | None = None, prompt_log: bool = True, prior_block_sec: float = 0.0) -> dict:
    """Blocks in order; for each block, the run without the task line, then with it. Stops before a block whose
    expected time would pass `deadline` (epoch seconds): the longest block run so far, or `prior_block_sec` (the
    smoke's measured time for a block) before any has run. Blocks already finished at this commit are skipped and do not
    count as run. Returns timing."""
    commit = commit if commit is not None else git_head()
    tim = {"blocks_done": [], "block_sec": [], "stopped_for_time": False, "prior_block_sec": prior_block_sec}
    for b in blocks:
        sl = specs[b * BLOCK:(b + 1) * BLOCK]
        hashes = [PL.spec_hash(s, params()) for s in sl]
        todo = []
        for cond in ("without", "with"):
            path, done = block_paths(root, variant, cond, b)
            dj = read_json(done)
            if not (dj and dj.get("commit") == commit and dj.get("specs") == hashes):
                todo.append(cond)
        if not todo:
            tim["blocks_done"].append(b)
            continue
        expect = max(tim["block_sec"]) if tim["block_sec"] else prior_block_sec
        if deadline is not None and time.time() + expect > deadline:
            tim["stopped_for_time"] = True
            break
        t0 = time.time()
        for cond in todo:
            path, done = block_paths(root, variant, cond, b)
            plog: list = []
            recs = run_block(score, transform, sl, cond, plog if prompt_log else None)
            write_jsonl(path, recs)
            if prompt_log:
                write_jsonl(path.with_name(path.stem + "_prompts.jsonl"), plog)
            write_json(done, {"commit": commit, "specs": hashes, "n": len(recs), "sec": round(time.time() - t0, 1)})
        tim["blocks_done"].append(b)
        tim["block_sec"].append((time.time() - t0) * 2 / len(todo))      # a half block (resume) counts as half
    return tim


def load_condition(root: Path, variant: str, cond: str, commit: str | None = None) -> dict:
    """block -> records, for every block whose DONE marker is present (and names `commit`, if given)."""
    out = {}
    d = Path(root) / variant / cond
    if not d.exists():
        return out
    for done in sorted(d.glob("block_*.DONE")):
        dj = read_json(done) or {}
        if commit is not None and dj.get("commit") != commit:
            continue
        b = int(done.stem.split("_")[1])
        recs = read_jsonl(done.with_suffix(".jsonl"))
        if len(recs) == dj.get("n") and [r["spec"] for r in recs] == dj.get("specs"):
            out[b] = recs
    return out


def paired_records(root: Path, variant: str, commit: str | None = None) -> tuple[list, list]:
    """Episodes present in both conditions, paired by block and specification hash (complete blocks only)."""
    w, wo = load_condition(root, variant, "with", commit), load_condition(root, variant, "without", commit)
    A, B = [], []
    for b in sorted(set(w) & set(wo)):
        if [r["spec"] for r in w[b]] != [r["spec"] for r in wo[b]]:
            raise ValueError(f"block {b}: the two conditions ran different episodes")
        A.extend(w[b]); B.extend(wo[b])
    return A, B
