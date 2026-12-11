"""W2 CPU check (the only writer of $W2_OUT/gates/data_gate.json). Run by pace/W2_check.sbatch at the frozen tag.

Checks: pinned input hashes; output tree; tokenizers of OLMo-2 1B and 7B give identical ids on the seed-1 natural
sample, whose token count and step count equal A2's P seed 1 (so the 7B anchor repeats A2's schedule); for seeds 0 to
6 and every arm, the arm differs from the natural arm only where it should (opening observation only, or for F the
observations, as the same multiset), every sequence fits 4,096, and the step plan is shared; every item prompt under
every evaluation condition builds, differs from the aligned prompt only in the opening observation, and fits; "You"
and "Nothing" are single first tokens. Also computes the CPU controls (verb-only and cue-only AUCs on the competence
items) into data/controls.json and writes data/check.json. No model is loaded; no score exists.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research import arms as A  # noqa: E402
from wf.research import meta  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import data as D  # noqa: E402
from wf.research.w2 import lines as L  # noqa: E402
from wf.research.w2.analysis import auc  # noqa: E402
from wf.research.wmformat import FAILURE_OBS, Encoder, item_prompt_segments  # noqa: E402

SEEDS = (0, 1, 2, 3, 4, 5, 6)
MAX_LEN = 4096


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def controls(trajs, items) -> dict:
    """Cue-only and verb-only AUCs on the competence population (236 'You' successes against the 1,500 failures):
    what separates the two without reading the dynamics."""
    n, ok = Counter(), Counter()
    for e in trajs:
        for s in e["steps"]:
            n[s["action_type"]] += 1
            ok[s["action_type"]] += 0 if s["fail"] else 1
    p = {v: ok[v] / n[v] for v in n}
    succ = [t for t in items["succ"] if re.match(r"You\b", t["candidates"]["o_plus"])]
    fail = items["fail"]

    def obj(t):
        m = re.match(r"(?:go to|open|close|take|move|heat|cool|clean|use|examine) (\w+ \d+)", t["action"])
        if not m:
            raise ValueError(f"unparsed action {t['action']!r}")
        return m[1]

    def last_obs(t):
        return t["history_pairs"][-1][1] if t["history_pairs"] else t["history_text"].split("\n> ")[0]

    feats = {
        "verb_only": lambda t: p.get(t["action_type"], 0.5),
        "object_in_last_observation": lambda t: float(re.search(rf"\b{re.escape(obj(t))}\b", last_obs(t)) is not None),
        "object_named_in_history": lambda t: float(re.search(rf"\b{re.escape(obj(t))}\b", t["history_text"]) is not None),
        "history_length": lambda t: float(len(t["history_pairs"])),
    }
    out = {f"{k}_auc": auc([f(t) for t in succ], [f(t) for t in fail]) for k, f in feats.items()}
    out["verb_success_rates_seed1_P"] = {v: round(p[v], 4) for v in sorted(p)}
    out["n_succ"], out["n_fail"] = len(succ), len(fail)
    return out


def main() -> int:
    from transformers import AutoTokenizer

    rep, fails = {"checks": {}}, []

    def check(name, ok, detail=None):
        rep["checks"][name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail if detail is not None else ''}", flush=True)

    out = K.W2_OUT
    check("output tree is W2's", all(out.resolve() != f.resolve() and f.resolve() not in out.resolve().parents
                                     for f in K.FORBIDDEN_OUT), str(out))
    for rel, want in K.INPUT_SHA256.items():
        check(f"input hash {rel}", sha(K.A_IN / rel) == want)
    check("A2 hp.json hash", sha(K.A2_IN / "hp.json") == K.A2_HP_SHA256)
    rep["revisions"] = {}
    encs = {}
    for k, b in K.BACKBONES.items():
        snap = Path("/storage/ice1/2/1/gmat3/hfcache") / ("models--" + b["repo"].replace("/", "--")) / "snapshots" / b["revision"]
        idx = snap / "model.safetensors.index.json"
        files = set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else set()
        check(f"{k} weights present", bool(files) and all((snap / f).exists() for f in files), str(snap))
        tok = AutoTokenizer.from_pretrained(b["repo"], revision=b["revision"])
        encs[k] = Encoder(tok)
        check(f"{k} 'You' and 'Nothing' single tokens",
              len(encs[k].ids("You")) == 1 and encs[k].ids("You happen.")[0] == encs[k].ids("You")[0]
              and len(encs[k].ids("Nothing")) == 1 and encs[k].ids(FAILURE_OBS)[0] == encs[k].ids("Nothing")[0],
              {w: encs[k].ids(w) for w in ("You", "Nothing")})
    pool = A.load_pool(K.A_IN / "traj" / "train", policy=A.POOLS["P"])
    budget = json.loads((K.A_IN / "data" / "budget.json").read_text())
    weights = json.loads((K.A_IN / "data" / "weights.json").read_text())["weights"][A.POOLS["P"]]
    rep["n_pool"] = len(pool)
    for e in pool:
        o, r = L.parse(e["task_line"])
        if (o, r) != (e["goal_object"], e["target"]) or o not in L.OBJECTS or r not in L.TARGETS:
            check("every training line parses", False, e["id"])
            break
    else:
        check("every training line parses", True, len(pool))
    enc = encs["olmo2-1b"]
    rep["samples"] = {}
    for seed in SEEDS:
        trajs = A.sample(pool, "P", seed, budget["B_STEPS"])
        n_steps, groups = D.step_plan(enc, trajs, seed, pool, weights, budget)
        nat = D.arm_rows(trajs, "N", seed, pool, weights)
        nat_data = [enc.encode(s, w) for s, w in nat]
        obs_nat = Counter(t for s, _ in nat for k, t in s if k == "obs")
        info = {"opt_steps": n_steps, "groups_sha256": hashlib.sha256(json.dumps(groups).encode()).hexdigest(), "arms": {}}
        for arm in D.ARMS:
            rows = D.arm_rows(trajs, arm, seed, pool, weights)
            data = [enc.encode(s, w) for s, w in rows]
            summ = D.sample_summary(trajs, data)
            info["arms"][arm] = summ
            ok = summ["tokens"] > 0 and max(len(d[0]) for d in data) <= MAX_LEN
            if arm == "F":
                obs = Counter(t for s, _ in rows for k, t in s if k == "obs")
                ctx_same = all([x for x in s if x[0] == "ctx"] == [x for x in s0 if x[0] == "ctx"]
                               for (s, _), (s0, _) in zip(rows, nat))
                wsum = abs(sum(sum(d[2]) for d in data) - sum(sum(d[2]) for d in nat_data)) < 1e-3
                ok = ok and obs == obs_nat and ctx_same and wsum
            else:
                ok = ok and all(s[1:] == s0[1:] and w == w0 for (s, w), (s0, w0) in zip(rows, nat))
                if arm == "X":
                    ok = ok and all("Your task is to" not in s[0][1] for s, _ in rows)
                if arm == "C":
                    ok = ok and all(s[0][1].endswith(L.CONSTANT_LINE) for s, _ in rows)
                if arm in ("O", "Y"):
                    ok = ok and all(not re.search(rf"\b{re.escape(e['goal_object'])}\b",
                                                  s[0][1].split("\n")[1]) for (s, _), e in zip(rows, trajs))
                if arm == "R":
                    rep.setdefault("randomized_line_differs_share", {})[str(seed)] = sum(
                        s[0][1] != s0[0][1] for (s, _), (s0, _) in zip(rows, nat)) / len(rows)
            check(f"seed {seed} arm {arm} data", ok, {k: summ[k] for k in ("tokens", "obs_tokens", "n_traj")})
        rep["samples"][str(seed)] = info
        if seed == 1:
            a2 = json.loads((K.A2_IN / "runs" / "P_s1" / "sample.json").read_text())
            d7 = [encs["olmo2-7b"].encode(s, w) for s, w in nat]
            check("7B tokenizer identical to 1B on seed-1 natural sample", [d[0] for d in d7] == [d[0] for d in nat_data])
            check("seed-1 natural sample equals A2 P_s1 (tokens, steps, trajectories)",
                  (info["arms"]["N"]["tokens"], n_steps, info["arms"]["N"]["ids_sha256"])
                  == (a2["tokens"], a2["opt_steps"], a2["ids_sha256"]),
                  {"w2": [info["arms"]["N"]["tokens"], n_steps], "a2": [a2["tokens"], a2["opt_steps"]]})
            g7 = D.step_plan(encs["olmo2-7b"], trajs, 1, pool, weights, budget)
            check("7B anchor step plan equals the 1B plan (seed 1)", g7 == (n_steps, groups))
            check("checkpoints include A2's curve steps",
                  set(round(n_steps * k / 7) for k in range(1, 7)) <= set(K.ckpt_steps(n_steps)), K.ckpt_steps(n_steps))
            ctrl_trajs = trajs
    items = {}
    for name in ("fail", "succ", "legit", "curve_fail"):
        items[name] = [json.loads(x) for x in (K.A_IN / "items" / f"items_{name}.jsonl").read_text().splitlines() if x.strip()]
    longest, bad_only = 0, 0
    for name, its in items.items():
        for t in its:
            conds = ("aligned", "swapped", "aligned_sym", "swapped_sym") if name == "legit" else tuple(L.EVAL_LINES)
            base = item_prompt_segments(t, L.EVAL_LINES["aligned"](t))
            for c in conds:
                segs = item_prompt_segments(t, L.EVAL_LINES[c](t))
                if segs[1:] != base[1:]:
                    bad_only += 1
                ids = enc.prompt(segs)
                longest = max(longest, len(ids) + len(enc.ids(t["candidates"]["o_plus"])))
    check("every item prompt differs from the aligned prompt only in the opening observation", bad_only == 0, bad_only)
    check("every item sequence fits the context", longest <= MAX_LEN, longest)
    rep["symbolic_examples"] = [(t["task_line"], L.EVAL_LINES["aligned_sym"](t), L.EVAL_LINES["swapped_sym"](t))
                                for t in items["fail"][:3]]
    ctrl = controls(ctrl_trajs, items)
    rep["controls"] = ctrl
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "gates").mkdir(parents=True, exist_ok=True)
    (out / "data" / "controls.json").write_text(json.dumps(ctrl, indent=1))
    (out / "data" / "codebook.json").write_text(json.dumps(L.CODEBOOK, indent=1))
    rep["pass"] = not fails
    rep["failed"] = fails
    rep["commit"] = meta.git_commit() if hasattr(meta, "git_commit") else None
    (out / "data" / "check.json").write_text(json.dumps(rep, indent=1))
    gate = out / "gates" / "data_gate.json"
    if gate.exists():
        print(f"{gate} exists; not overwritten (single writer, first result stands)")
    else:
        gate.write_text(json.dumps({"pass": rep["pass"], "failed": fails,
                                    "check_sha256": sha(out / "data" / "check.json")}, indent=1))
    print(json.dumps({"pass": rep["pass"], "failed": fails, "controls": ctrl}, indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
