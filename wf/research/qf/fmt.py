"""SB-FMT and SB-X (design sections 2 and 3).

SB-FMT asks whether PA-SB's failed practice gate is bound to the prompt format. PA-SB's 48 practice worlds, neutral line
only, are scored in two other formats and PA-SB's frozen gate function reads each:
  plain3  PA-SB's prompt with no chat template (natcons and bridge rendering; the answer follows after one space)
  chat7   PA-SB's chat prompt with seven prompt examples instead of three
`decide` then picks at most one format per model by a fixed rule.

SB-X evaluates a released model in its chosen format on fresh worlds (seeds 240 to 479):
  1. every fresh world under the neutral line only, then the same frozen gate on these worlds (`confirm`): a format that
     passed on 48 practice pairs by chance is stopped here, before any goal line is scored;
  2. only then PA-SB's remaining evaluation units, and PA-SB's frozen analysis.

    python -m wf.research.qf.fmt practice --root SBFMT --pa PA --model M [--stop-epoch T]
    python -m wf.research.qf.fmt eval     --root SBX --fmt-root SBFMT --model M [--stop-epoch T]
    python -m wf.research.qf.fmt analyse  --root SBX --fmt-root SBFMT --pa PA
    python -m wf.research.qf.fmt formats  --root SBX --fmt-root SBFMT --pa PA    (each format against PA-SB's own)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wf.research.qf import common as C
from wf.research.sb import gate as G
from wf.research.sb import models as MD
from wf.research.sb import prompts as P

MODELS = ("olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3")  # PA-SB's practice gate failed for these three
FEWSHOT7 = Path(__file__).with_name("fewshot7.json")


@dataclass(frozen=True)
class Fmt:
    tag: str
    shots: int
    plain: bool


FORMATS = {"plain3": Fmt("plain3", 3, True), "chat7": Fmt("chat7", 7, False)}
PA_FORMAT = Fmt("chat3", 3, False)  # PA-SB's own format: the reproduction check only, never a candidate
TIE = "chat7"
REPRO_N, REPRO_MEDIAN, REPRO_P95 = 60, 0.125, 0.5
REPRO_ROUNDING = 0.001  # deviation D1: absorbs float rounding of one 0.125 step (stored as 0.12500012), nothing more


# ---------------- prompts ----------------

def shots(n: int) -> list[dict]:
    return P.fewshot() if n == 3 else json.loads(FEWSHOT7.read_text())["examples"]


def messages(t: dict, u: tuple, f: Fmt) -> list[dict]:
    """PA-SB's messages with the format's examples; the system line and the final turn are PA-SB's."""
    q, line, order = u
    msgs = [{"role": "system", "content": P.SYSTEM}]
    for ex in shots(f.shots):
        msgs += [{"role": "user", "content": f"History:\n{ex['history']}\n\nAction: {ex['action']}\n\nNext observation:"},
                 {"role": "assistant", "content": ex["observation"]}]
    return msgs + [{"role": "user", "content": P.final_turn(t, line, q, order)}]


def prompts_sha() -> str:
    """One hash of both formats' prompts for a fixed history: SB-X may run from a later tag than SB-FMT, and must then
    score exactly the prompts the gate released."""
    t = {"history_text": "Your task is to: x.\n> look\nYou see nothing.", "task_line": "Your task is to: x.", "action": "a",
         "swapped_task_line": "Your task is to: y.", "statement": "s", "receptacles": {"H": "h"}}
    us = [("O", ln, None) for ln in P.LINES] + [("FC", "neutral", o) for o in P.ORDERS] + [("YNO", "neutral", None),
                                                                                          ("INFN", "neutral", None)]
    return C.sha256_text(json.dumps([[f, messages(t, u, FORMATS[f])] for f in sorted(FORMATS) for u in us], sort_keys=True))


class Encoder:
    """Token ids of a prompt and of its two answers. Plain: the answer's id is the one token the tokenizer adds when
    " " + answer is appended to the prompt text. Chat: PA-SB's rule, the answer tokenized alone, which must equal the
    token the template writes as the reply."""

    def __init__(self, scorer, spec, f: Fmt):
        self.sc, self.spec, self.f, self.tok = scorer, spec, f, scorer._tok
        self.chat_ids: dict[str, int] = {}

    def prompt(self, msgs: list[dict]) -> list[int]:
        from wf.families import _ids

        if self.f.plain:
            from wf.bridge import plain_text

            return list(self.tok(plain_text(msgs), add_special_tokens=True)["input_ids"])
        return _ids(self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                 **self.sc.template_settings()))

    def answer(self, msgs: list[dict], word: str, prompt: list[int]) -> int:
        if self.f.plain:
            from wf.bridge import plain_text

            joint = list(self.tok(plain_text(msgs) + " " + word, add_special_tokens=True)["input_ids"])
            if joint[:-1] != prompt:
                raise SystemExit(f"plain: {word!r} is not exactly one token after the prompt")
            return joint[-1]
        if word not in self.chat_ids:
            ids = list(self.tok(word, add_special_tokens=False)["input_ids"])
            if len(ids) != 1:
                raise SystemExit(f"chat: {word!r} is not one token")
            self.chat_ids[word] = ids[0]
        return self.chat_ids[word]

    def encode(self, t: dict, u: tuple) -> tuple[list[int], int, int]:
        msgs = messages(t, u, self.f)
        ids = self.prompt(msgs)
        a, b = P.answers(u[0])
        return ids, self.answer(msgs, a, ids), self.answer(msgs, b, ids)


def token_check(enc: Encoder, sample: list[tuple[dict, tuple]], context: int) -> dict:
    """Before any score: every sampled prompt encodes, its answers are two different single tokens that are the same on
    every prompt and decode to the words, the chat template writes them as the reply, and the longest prompt fits."""
    from wf.families import TokenizationMismatch, template_reply

    problems, seen, longest = [], {}, 0
    for t, u in sample:
        try:
            ids, a, b = enc.encode(t, u)
        except SystemExit as e:
            problems.append(f"{t['id']} {P.unit_key(u)}: {e}")
            continue
        longest = max(longest, len(ids))
        for w, x in zip(P.answers(u[0]), (a, b)):
            seen.setdefault(w, set()).add(x)
            if enc.tok.decode([x]).strip() != w:
                problems.append(f"{w!r} decodes to {enc.tok.decode([x])!r}")
            if not enc.f.plain:
                try:
                    if template_reply(enc.sc, messages(t, u, enc.f), w, enc.spec.generation_suffix) != [x]:
                        problems.append(f"{t['id']}: {w!r} is not the template's reply token")
                except TokenizationMismatch as e:
                    problems.append(f"{t['id']}: {e}")
        if a == b:
            problems.append("the two answers share a token")
    if any(len(v) != 1 for v in seen.values()):
        problems.append(f"answer ids differ across prompts: { {k: sorted(v) for k, v in seen.items()} }")
    if longest + 16 > context:
        problems.append(f"longest prompt {longest} exceeds the context {context}")
    return {"ok": bool(sample) and not problems, "n_checked": len(sample), "longest_prompt_tokens": longest,
            "answer_ids": {k: sorted(v) for k, v in seen.items()}, "problems": problems[:20]}


# ---------------- scoring ----------------

class Scorer:
    """PA-SB's loader (wf/families.py open_scorer: pinned revision, bf16, its template settings), one unpadded sequence
    per pass, both readouts. The reading of record is `L`, PA-SB's own path, because PA-SB's frozen gate and analysis
    are applied unchanged; `L32` (float32 answer logits) is the pre-specified numerical sensitivity."""

    def __init__(self, model: str, fake=None):
        self.model, self.spec, self.fake, self.head, self.sc = model, MD.spec(model), fake, None, None
        if fake is None:
            from wf.families import open_scorer
            from wf.research.qf.engine import Head

            self.sc = open_scorer(self.spec, model)
            if self.sc.mock:
                raise SystemExit("mock scoring is for the tests only (pass a fake scorer)")
            self.head = Head(self.sc._model)

    def encoder(self, f: Fmt) -> Encoder:
        return Encoder(self.sc, self.spec, f)

    def record(self, enc, t: dict, u: tuple, f: Fmt) -> dict:
        from wf.research.qf.engine import pair

        if self.fake is not None:
            L = float(self.fake(t, u, f))
            r16 = r32 = {"L": L, "mass": 0.9, "lp_first": -0.1, "lp_second": -0.1 - L}
        else:
            ids, a, b = enc.encode(t, u)
            lp16, lp32 = self.head.read(ids)
            r16, r32 = pair(lp16, a, b), pair(lp32, a, b)
        if not (math.isfinite(r16["L"]) and math.isfinite(r32["L"])):
            raise SystemExit(f"non-finite score {t['id']} {u}")
        return {"id": t["id"], "unit": P.unit_key(u), "query": u[0], "line": u[1], "order": u[2], "L": r16["L"],
                "mass": r16["mass"], "L32": r32["L"], "mass32": r32["mass"], "item_set": t["item_set"],
                "condition": t["condition"], "pair_id": t["pair_id"], "game_id": t["game_id"],
                "item_hash": t["item_hash"]}

    def close(self):
        if self.head is not None:
            self.head.close()
            self.head = None
        if self.sc is not None:
            self.sc.close()


def _key(tu):
    return (tu[0]["id"], P.unit_key(tu[1])), tu[0]["item_hash"]


FRESH_SHA = "d022401e5ca63ec87cf83b516565cac8f256ba1b23a11681775b468c6a997ef2"  # the fresh worlds as built (job 7760776)


def load_items(root: Path, part: str, sha: str | None) -> list[dict]:
    from wf.research import x1

    return x1.load_items(str(root / "items" / f"items_{part}.jsonl"),
                         sha or (root / "items" / f"items_{part}.sha256").read_text().strip())


def kinds(todo: list) -> list:
    """One prompt per condition, member and unit kind, plus the 20 longest."""
    out = {}
    for t, u in todo:
        out.setdefault((t["condition"], t["item_set"]) + u, (t, u))
    return list(out.values()) + sorted(todo, key=lambda tu: -len(tu[0]["history_text"]))[:20]


def repro_ok(median: float, p95: float) -> bool:
    """The median difference is at most one 0.125-nat step, and the 95th percentile at most 0.5 nats."""
    return median <= REPRO_MEDIAN + REPRO_ROUNDING and p95 <= REPRO_P95


def repro_check(sc: Scorer, items: list[dict], pa: Path) -> dict:
    """PA-SB's own format on 60 seeded neutral practice units against PA-SB's stored scores: does this code path give
    PA-SB's numbers? Contrast-free (neutral line only)."""
    old = {(r["id"], r["unit"]): r["L"] for r in C.read_jsonl(pa / "practice" / sc.model / "scores.jsonl")}
    todo = [(t, u) for t in items for u in P.units(t, "practice")]
    todo = sorted(todo, key=lambda tu: hashlib.sha256(f"{C.SEED}|repro|{_key(tu)[0]}".encode()).hexdigest())[:REPRO_N]
    enc = None if sc.fake is not None else sc.encoder(PA_FORMAT)
    d = []
    for tu in todo:
        k = _key(tu)[0]
        if k not in old:
            return {"ok": False, "why": f"PA-SB has no stored score for {k}"}
        d.append(abs(sc.record(enc, tu[0], tu[1], PA_FORMAT)["L"] - old[k]))
    med, p95 = float(np.median(d)), float(np.quantile(d, .95))
    return {"ok": repro_ok(med, p95), "n": len(d), "median_abs_diff": med, "p95_abs_diff": p95,
            "max_abs_diff": float(max(d)), "share_exact": float(np.mean(np.array(d) == 0)),
            "rule": {"median_max": REPRO_MEDIAN, "rounding": REPRO_ROUNDING, "p95_max": REPRO_P95}}


def noise(rows: list[dict]) -> dict:
    """How far the bf16 answer logits are from the float32 ones on the same pass (the measured rounding bound)."""
    d = np.array([abs(r["L"] - r["L32"]) for r in rows if "L32" in r])
    if not len(d):
        return {}
    return {"n": len(d), "median": float(np.median(d)), "p99": float(np.quantile(d, .99)), "max": float(d.max())}


def as32(rows: list[dict]) -> list[dict]:
    return [{**r, "L": r["L32"], "mass": r["mass32"]} for r in rows]


# ---------------- SB-FMT ----------------

def tier(g: dict) -> int:
    """2: both of PA-SB's studies released; 1: the outcome study alone; 0: not usable (the outcome gate G2 is what
    failed in PA-SB, so a format that releases only the belief questions rescues nothing)."""
    return 0 if not g.get("pass_s1") else 2 if g.get("pass_s2") else 1


def stated_auc(g: dict) -> float:
    x = ((g.get("per_condition_neutral") or {}).get("stated") or {}).get("outcome_auc")
    return -1.0 if x is None else float(x)


def decide(gates: dict[str, dict]) -> dict:
    """The fixed format rule (design section 2.3), from the practice gates only: the higher tier; within a tier the
    higher stated-condition outcome AUC; an exact tie goes to chat7, the format nearer PA-SB's."""
    if set(gates) != set(FORMATS):
        raise ValueError("both formats' gates are needed before a format is chosen")
    best = max(gates, key=lambda f: (tier(gates[f]), stated_auc(gates[f]), f == TIE))
    t = tier(gates[best])
    return {"chosen": best if t else None, "tier": t, "studies": {0: [], 1: ["s1"], 2: ["s1", "s2"]}[t],
            "both_formats": {f: {"pass_s1": bool(g["pass_s1"]), "pass_s2": bool(g["pass_s2"]), "tier": tier(g),
                                 "stated_outcome_auc": stated_auc(g)} for f, g in gates.items()},
            "n_formats_passing_outcome_gate": sum(bool(g["pass_s1"]) for g in gates.values()),
            "rule": "higher tier, then higher stated outcome AUC, then chat7"}


def run_practice(root: Path, pa: Path, model: str, stop: float | None = None, fake=None) -> int:
    """The whole practice study of one model. It scores no goal line, and before any score it checks the tokens and that
    PA-SB's stored scores come back, so it needs no separate smoke."""
    g = C.require_ready("SB-FMT", fake is not None)
    items = load_items(pa, "practice", C.PA_SHA["practice"] if fake is None else None)
    todo = [(t, u) for t in items for u in P.units(t, "practice")]
    if any(u[1] != "neutral" for _, u in todo):
        raise SystemExit("a goal line among practice units: refused")
    gpu = C.gpu() if fake is None else "fake"
    if fake is None and not MD.gpu_ok(model, gpu):
        raise SystemExit(f"{model} is not scored on {gpu}")
    if (root / "gates" / f"decision_{model}.json").exists():
        print(f"{model}: complete")
        return 0
    sc = Scorer(model, fake)
    try:
        rp = root / "gates" / f"repro_{model}.json"
        old = C.read_json(rp)
        if not old.get("ok"):  # absent or failed: run it (again); every earlier result stays in the file (D1)
            earlier = old.pop("earlier", []) + ([old] if old else [])
            C.write_atomic(rp, {**repro_check(sc, items, pa), "model": model, "gpu": gpu, "commit": g["commit"],
                                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "earlier": earlier})
        if not C.read_json(rp).get("ok"):
            print(f"{model}: PA-SB's stored scores are not reproduced; nothing scored: {C.read_json(rp)}")
            return 5
        for f in FORMATS.values():
            d = root / "practice" / model / f.tag
            C.start_run(d, {"study": "SB-FMT", "model": model, "fmt": f.tag, "commit": g["commit"],
                            "tag": g["tag"], "gpu": gpu, "items_sha256": C.PA_SHA["practice"], "studies": None,
                            "fewshot_sha256": C.sha256_text(json.dumps(shots(f.shots), sort_keys=True))})
            enc = None
            if fake is None:
                enc = sc.encoder(f)
                tc = token_check(enc, kinds(todo), MD.CONTEXT[model])
                C.write_atomic(d / "checks.json", tc)
                if not tc["ok"]:
                    C.write_atomic(root / "gates" / f"practice_{model}_{f.tag}.json",
                                   {"model": model, "fmt": f.tag, "pass_s1": False, "pass_s2": False, "pass": False,
                                    "commit": g["commit"], "not_scored": "token check failed", "problems": tc["problems"]})
                    C.write_atomic(d / "DONE.json", {"scored": False, "commit": g["commit"]})
                    continue
            r = C.score_all(d / "scores.jsonl", todo, _key, lambda tu, e=enc, ff=f: sc.record(e, tu[0], tu[1], ff), stop,
                            f"{model} {f.tag}")
            C.append_jsonl(d / "timing.jsonl", [{**r, "gpu": gpu}])
            if not r["complete"]:
                return 3
            rows = C.read_jsonl(d / "scores.jsonl")
            gt = {**G.practice_gate(items, rows), "model": model, "fmt": f.tag, "commit": g["commit"], "gpu": gpu,
                  "rounding": noise(rows)}
            g32 = G.practice_gate(items, as32(rows))
            gt["float32_readout"] = {"pass_s1": g32["pass_s1"], "pass_s2": g32["pass_s2"],
                                     "stated_outcome_auc": stated_auc(g32)}
            C.write_atomic(root / "gates" / f"practice_{model}_{f.tag}.json", gt)
            C.write_atomic(d / "DONE.json", {"scored": True, "commit": g["commit"], "n_units": len(todo),
                                             "scores_sha256": C.sha256_file(d / "scores.jsonl")})
        gates = {f: C.read_json(root / "gates" / f"practice_{model}_{f}.json") for f in FORMATS}
        dec = {**decide(gates), "model": model, "commit": g["commit"], "gpu": gpu, "prompts_sha256": prompts_sha(),
               "pa_sb_original_gate": C.read_json(pa / "gates" / f"practice_{model}.json")}
        C.write_atomic(root / "gates" / f"decision_{model}.json", dec)
        print(json.dumps({k: dec[k] for k in ("model", "chosen", "studies", "both_formats")}, indent=1), flush=True)
    finally:
        sc.close()
    return 0


# ---------------- SB-X ----------------

def confirm(items: list[dict], rows: list[dict], studies: list[str]) -> dict:
    """PA-SB's frozen gate function on the fresh worlds' neutral units (240 pairs in the stated condition instead of
    48). A study is scored further only if practice released it and this gate does."""
    g = G.practice_gate(items, rows)
    rel = [s for s in studies if g[f"pass_{s}"]]
    if "s1" not in rel:
        rel = []
    return {**g, "released": rel, "evaluate": bool(rel), "partition": "fresh worlds, neutral line"}


def released(fmt_root: Path, model: str) -> dict:
    d = C.read_json(fmt_root / "gates" / f"decision_{model}.json")
    return d if d.get("chosen") in FORMATS else {}


def run_eval(root: Path, fmt_root: Path, model: str, stop: float | None = None, fake=None) -> int:
    g = C.require_ready("SB-X", fake is not None)
    dec = released(fmt_root, model)
    if not dec:
        print(f"{model}: no format released by the practice gate; nothing scored")
        return 0
    if dec["prompts_sha256"] != prompts_sha():
        raise SystemExit("the format decision was made with other prompts: refused")
    items = load_items(root, "eval", FRESH_SHA if fake is None else None)
    sha = (root / "items" / "items_eval.sha256").read_text().strip()
    cg = C.read_json(root / "gates" / "cue_gate.json")
    if cg.get("pass") is not True or cg.get("items_sha256") != sha:
        raise SystemExit("cue gate absent, failed, or for other items: refused")
    if min(t["world_seed"] for t in items) < 240 or sha == C.PA_SHA["eval"]:
        raise SystemExit("these are not the fresh worlds: refused")
    d = root / "eval" / model
    if (d / "DONE.json").exists():
        print(f"{model}: complete")
        return 0
    f = FORMATS[dec["chosen"]]
    gpu = C.gpu() if fake is None else "fake"
    C.start_run(d, {"study": "SB-X", "model": model, "fmt": f.tag, "commit": g["commit"], "tag": g["tag"], "gpu": gpu,
                    "items_sha256": sha, "studies": dec["studies"]})
    sc = Scorer(model, fake)
    try:
        enc = None if fake is not None else sc.encoder(f)
        rec = lambda tu: sc.record(enc, tu[0], tu[1], f)  # noqa: E731
        neutral = [(t, u) for t in items for u in P.units(t, "practice")]
        if enc is not None:
            tc = token_check(enc, kinds([(t, u) for t in items for u in P.units(t, "eval")]), MD.CONTEXT[model])
            C.write_atomic(d / "checks.json", tc)
            if not tc["ok"]:
                print(f"{model}: token check failed: {tc['problems'][:3]}")
                return 5
        np_, gp = d / "scores_neutral.jsonl", root / "gates" / f"confirm_{model}.json"
        r = C.score_all(np_, neutral, _key, rec, stop, f"{model} fresh neutral")
        C.append_jsonl(d / "timing.jsonl", [{**r, "phase": "neutral", "gpu": gpu}])
        if not r["complete"]:
            return 3
        if not gp.exists():
            C.write_atomic(gp, {**confirm(items, C.read_jsonl(np_), dec["studies"]), "model": model, "fmt": f.tag,
                                "commit": g["commit"], "neutral_sha256": C.sha256_file(np_)})
        c = C.read_json(gp)
        if not c["evaluate"]:
            print(f"{model}: the practice pass is not confirmed on the fresh worlds; no goal line scored")
            C.write_atomic(d / "DONE.json", {"evaluated": False, "commit": g["commit"]})
            return 0
        have = {_key(tu)[0] for tu in neutral}
        rest = [(t, u) for t in items for u in P.units(t, "eval", "full", tuple(c["released"]))
                if (t["id"], P.unit_key(u)) not in have]
        r = C.score_all(d / "scores_goal.jsonl", rest, _key, rec, stop, f"{model} fresh goal lines")
        C.append_jsonl(d / "timing.jsonl", [{**r, "phase": "goal", "gpu": gpu}])
        if not r["complete"]:
            return 3
        C.write_atomic(d / "DONE.json", {"evaluated": True, "commit": g["commit"], "studies": c["released"],
                                         "neutral_sha256": C.sha256_file(np_),
                                         "goal_sha256": C.sha256_file(d / "scores_goal.jsonl")})
    finally:
        sc.close()
    return 0


BIASED = ("selects on the reference: the pair rule needs a correct neutral-line answer, so on failures it keeps items with a low "
          "neutral score and pushes both contrasts against neutral upward (on successes downward). Shown only because it "
          "defines PA-SB's label; do not read its contrasts against neutral")
SPLIT_PARTS = (("aligned_minus_neutral", "aligned", "neutral"), ("swapped_minus_neutral", "swapped", "neutral"),
               ("aligned_minus_swapped", "aligned", "swapped"))
MIN_CELL, MIN_CELL_WORLDS = 10, 8


def line_split(items: list[dict], rows: list[dict], b: int = C.B) -> dict:
    """Descriptive, added to PA-SB's analysis (history-only conditions k1 to k8): the aligned and the swapped line each
    against the neutral line, on the nat, probability and decision scales, for registered and unregistered items, by pair
    type (which member's deciding step names the action's container).

    Registered by two rules that do not look at the neutral outcome answer, as in scripts/research/pasb_posthoc_split.py
    (research/mechanism-ladder): `report`, both pair members report the state; `inference`, they also answer the
    action-free inference question correctly. PA-SB's primary `pair` rule is kept with a warning (BIASED).

    `readings` follows that script's rule: a part holds for an outcome if, under both unbiased rules and in both pair
    types, its 95% interval excludes zero with one sign on the nat and on the probability scale, every cell having at
    least 10 items from 8 worlds."""
    from wf.research.sb import analysis as A

    D = A.Data(items, rows)
    bt = C.Boot([str(w) for w in D.w], b)
    L = {ln: D.get(f"O|{ln}") for ln in P.LINES}
    k = np.isin(D.cond, [c for c, _ in A.KS])
    rep = D.reports & (D.partner >= 0) & D.reports[D.partner]
    sets = {"all": np.ones(len(D.items), bool)}
    for r, m in (("report", rep), ("inference", D.rules["inference"]), ("pair", D.rules["pair"])):
        sets[f"{r}|registered"], sets[f"{r}|unregistered"] = m, ~m & D.readable
    cells: dict = {}
    for sn, m0 in sets.items():
        for on, om in (("failures", ~D.succ), ("successes", D.succ)):
            for ty in ("both", "close", "open"):
                m = k & m0 & om & (True if ty == "both" else D.type == ty)
                e: dict = {"n": int(m.sum()), "n_worlds": len(set(D.w[m]))}
                if sn.startswith("pair"):
                    e["warning"] = BIASED
                for pn, x, y in SPLIT_PARTS:
                    u, v = L[x], L[y]
                    for scale, z in (("nats", u - v), ("probability", A.sigmoid(u) - A.sigmoid(v)),
                                     ("decisions_changed", np.where(np.isfinite(u - v), (u > 0) != (v > 0), np.nan))):
                        s = C.summ(*bt.mean(np.where(m, z, np.nan)))
                        e[f"{pn}|{scale}"] = {"estimate": s["estimate"], "ci95": s["ci95"]}
                cells[f"{sn}|{on}|{ty}"] = e
    return {"cells": cells, "readings": {f"{on}|{pn}": _holds(cells, on, pn) for on in ("failures", "successes")
                                         for pn, _, _ in SPLIT_PARTS},
            "rules": {"read": ["report", "inference"], "not_read_against_neutral": {"pair": BIASED}}}


def _holds(cells: dict, outcome: str, part: str) -> str:
    signs, weak = set(), []
    for rule in ("report", "inference"):
        for ty in ("close", "open"):
            e = cells[f"{rule}|registered|{outcome}|{ty}"]
            if e["n"] < MIN_CELL or e["n_worlds"] < MIN_CELL_WORLDS:
                return f"not assessable ({rule} rule, {ty}-type pairs: {e['n']} items in {e['n_worlds']} worlds)"
            for scale in ("nats", "probability"):
                lo, hi = e[f"{part}|{scale}"]["ci95"]
                if lo > 0 or hi < 0:
                    signs.add(lo > 0)
                else:
                    weak.append(f"{rule}/{ty}/{scale}")
    if weak or len(signs) != 1:
        return "does not hold in every cell (" + (", ".join(weak) + ": interval includes 0" if weak else "signs differ") + ")"
    return "holds in every cell: " + ("above" if signs == {True} else "below")


def split_report(sp: dict, frozen: dict) -> list[str]:
    """Markdown lines: PA-SB's frozen labels beside its frozen inference-rule sensitivity, then the split."""
    f = lambda c, d=2: "-" if c["estimate"] is None else (  # noqa: E731
        f"{c['estimate']:.{d}f} ({c['ci95'][0]:.{d}f} to {c['ci95'][1]:.{d}f})")
    L = ["PA-SB's frozen label beside its frozen inference-rule sensitivity (no correction for multiplicity). The primary "
         "rule requires a correct neutral answer; the inference rule does not.", "",
         "| Test | Primary label | Inference rule | Goal effect, registered / unregistered (primary rule) |", "|---|---|---|---|"]
    for t, tag in (("R_fail", "fail"), ("R_succ", "succ")):
        r, e = frozen["readings"][t], frozen["estimates"]
        g = [e.get(f"goal_{x}|pair|{tag}") for x in ("registered", "unregistered")]
        num = " / ".join(f"{x['est']:.2f} ({x['ci95'][0]:.2f} to {x['ci95'][1]:.2f})" if x and x["est"] is not None else "-" for x in g)
        L.append(f"| {t} | {r['label']} | {frozen['sensitivities'].get(f'inference|{tag}', {}).get('label', '-')} | {num} |")
    u = frozen["estimates"].get("goal_unregistered|pair|fail")
    if u and u["est"] is not None and u["ci95"][1] < 0:
        L += ["", "**The goal effect on failures is reversed**: the aligned line lies below the swapped one (interval below zero). "
              "The label \"no goal effect on unregistered items to compare with\" covers this case and does not mean \"no effect\"."]
    L += ["", "Each line against the neutral line, history-only conditions, nats and probability (95% intervals, descriptive):",
          "", "| Items | n | Aligned minus neutral | Swapped minus neutral | The same in probability |", "|---|---|---|---|---|"]
    for on in ("failures", "successes"):
        for sn in ("all", "report|registered", "inference|registered", "report|unregistered", "inference|unregistered"):
            for ty in ("both", "close", "open") if "|registered" in sn else ("both",):
                e = sp["cells"][f"{sn}|{on}|{ty}"]
                L.append(f"| {on}, {sn.replace('|', ' rule, ')}{'' if ty == 'both' else f', {ty}-type'} | {e['n']} | "
                         f"{f(e['aligned_minus_neutral|nats'])} | {f(e['swapped_minus_neutral|nats'])} | "
                         f"{f(e['aligned_minus_neutral|probability'], 3)}; {f(e['swapped_minus_neutral|probability'], 3)} |")
    L += ["", f"Not shown: registration by PA-SB's primary rule ({BIASED})."]
    return L + [""] + [f"- {k.replace('|', ', ')}: {v}" for k, v in sp["readings"].items()]


def format_difference(fmt_root: Path, pa: Path, model: str, b: int = C.B, pinned: bool = True) -> dict:
    """Does the stated-condition outcome AUC differ between a new format and PA-SB's own, on the same 48 practice worlds?
    Paired bootstrap over worlds; the interval is at 97.5% because two formats are compared. Only this, and not a pass at
    0.70, speaks about the format."""
    items = load_items(pa, "practice", C.PA_SHA["practice"] if pinned else None)
    st = [t for t in items if t["condition"] == "stated"]
    worlds = sorted({t["world_seed"] for t in st})
    ids = {m: [next(t["id"] for t in st if t["world_seed"] == w and t["item_set"] == m) for w in worlds]
           for m in ("success", "failure")}

    def scores(path: Path) -> dict:
        x = {r["id"]: r["L"] for r in C.read_jsonl(path) if r["unit"] == "O|neutral|-"}
        return {m: np.array([x[i] for i in v]) for m, v in ids.items()}

    def wins(s: dict) -> np.ndarray:
        d = s["success"][:, None] - s["failure"][None, :]
        return (d > 0) + 0.5 * (d == 0)

    base = wins(scores(pa / "practice" / model / "scores.jsonl"))
    rng = np.random.default_rng(C.SEED)
    w = rng.multinomial(len(worlds), np.full(len(worlds), 1 / len(worlds)), size=b).astype(float)
    boot = lambda m: np.einsum("bi,ij,bj->b", w, m, w, optimize=True) / len(worlds) ** 2  # noqa: E731
    out = {"model": model, "pa_sb_format": float(base.mean()), "formats": {}}
    for f in FORMATS:
        p = fmt_root / "practice" / model / f / "scores.jsonl"
        if not C.read_json(p.parent / "DONE.json").get("scored"):
            out["formats"][f] = {"reading": "not scored"}
            continue
        m = wins(scores(p))
        lo, hi = (float(x) for x in np.quantile(boot(m) - boot(base), [.0125, .9875]))
        out["formats"][f] = {"stated_outcome_auc": float(m.mean()), "difference": float(m.mean() - base.mean()),
                             "ci97.5": [lo, hi], "reading": "higher AUC than in PA-SB's format" if lo > 0 else
                             "lower AUC than in PA-SB's format" if hi < 0 else "no difference between formats established"}
    return out


def analyse(root: Path, fmt_root: Path, pa: Path, models=MODELS, b: int | None = None, pinned: bool = True) -> dict:
    """PA-SB's frozen `analyse_model` per evaluated model (reading of record), the same on the float32 readout
    (sensitivity), the line split, and every gate. Runs once; a model without a terminal state is reported as such."""
    from wf.research.sb import analysis as A

    od = root / "analysis"
    if (od / "metrics.json").exists():
        raise SystemExit("the analysis runs once: metrics.json exists")
    b = b or A.B
    out = {"study": "QF SB-FMT and SB-X", "commit": C.git_state()["commit"],
           "predictions_sha256": {s: C.predictions(s)["sha256"] for s in ("SB-FMT", "SB-X")}, "models": {}}
    ip = root / "items" / "items_eval.sha256"
    items = load_items(root, "eval", FRESH_SHA if pinned else None) if ip.exists() else []
    for m in models:
        r = {"decision": C.read_json(fmt_root / "gates" / f"decision_{m}.json"),
             "practice_gates": {f: C.read_json(fmt_root / "gates" / f"practice_{m}_{f}.json") for f in FORMATS},
             "repro": C.read_json(fmt_root / "gates" / f"repro_{m}.json"),
             "confirm": C.read_json(root / "gates" / f"confirm_{m}.json")}
        out["models"][m] = r
        if r["decision"]:
            r["format_difference"] = format_difference(fmt_root, pa, m, pinned=pinned)
        if not r["decision"]:
            r["status"] = "incomplete: no format decision"
            continue
        if not r["decision"]["chosen"]:
            r["status"] = "not assessable: no format passed PA-SB's outcome gate on the practice worlds"
            continue
        d = root / "eval" / m
        done = C.read_json(d / "DONE.json")
        if not done:
            r["status"] = "incomplete: fresh-world scoring unfinished"
            continue
        if not done["evaluated"]:
            r["status"] = "not assessable: the practice pass was not confirmed on the fresh worlds"
            continue
        bad = [x for x, ok in (("neutral scores", C.sha256_file(d / "scores_neutral.jsonl") == done["neutral_sha256"]),
                               ("goal scores", C.sha256_file(d / "scores_goal.jsonl") == done["goal_sha256"]),
                               ("commit", done["commit"] == r["confirm"].get("commit")))
               if not ok]
        if bad:
            r["status"] = f"refused: {', '.join(bad)} changed after scoring"
            continue
        rows = C.read_jsonl(d / "scores_neutral.jsonl") + C.read_jsonl(d / "scores_goal.jsonl")
        studies = tuple(done["studies"])
        r["status"] = "analysed"
        r["fmt"] = r["decision"]["chosen"]
        r["pa_sb_analysis"] = A.analyse_model(items, rows, studies, b)
        f32 = A.analyse_model(items, as32(rows), studies, b)
        r["float32_sensitivity"] = {"readings": f32["readings"],
                                    "labels_agree": {t: f32["readings"][t]["label"] == v["label"]
                                                     for t, v in r["pa_sb_analysis"]["readings"].items()}}
        r["rounding"] = noise(rows)
        r["line_split"] = line_split(items, rows)
    write_report(od, out)
    return out


def write_report(od: Path, out: dict) -> None:
    L = ["# SB-FMT and SB-X: automatic report", "",
         "Per model, never pooled. PA-SB's own reading of these models (gate failed in its format) stands unchanged.", ""]
    for m, r in out["models"].items():
        L += [f"## {m}", "", f"Status: {r['status']}", ""]
        o = (r["decision"].get("pa_sb_original_gate") or {})
        L.append(f"- PA-SB's format (chat, 3 examples): stated outcome AUC {stated_auc(o):.3f}, outcome gate "
                 f"{o.get('pass_s1')}")
        for f, g in r["practice_gates"].items():
            L.append(f"- {f}: stated outcome AUC {stated_auc(g):.3f}, outcome gate {g.get('pass_s1')}, belief gate "
                     f"{g.get('pass_s2')}")
        L.append(f"- chosen format: {r['decision'].get('chosen')} (a pass means usable in this format; it does not show that "
                 "the format matters)")
        for f, v in (r.get("format_difference") or {}).get("formats", {}).items():
            if "difference" in v:
                L.append(f"- {f} minus PA-SB's format, stated outcome AUC on the same 48 worlds: {v['difference']:.3f} (97.5% "
                         f"{v['ci97.5'][0]:.3f} to {v['ci97.5'][1]:.3f}): {v['reading']}")
        if r["confirm"]:
            L.append(f"- fresh worlds, neutral line: stated outcome AUC {stated_auc(r['confirm']):.3f}, released "
                     f"{r['confirm'].get('released')}")
        for t, v in (r.get("pa_sb_analysis") or {}).get("readings", {}).items():
            ci = v.get("ci95")
            L.append(f"- {t}: {v['label']}" + (f" (estimate {v['estimate']:.3f}, 95% {ci[0]:.3f} to {ci[1]:.3f})"
                                               if ci and v.get("estimate") is not None else "")
                     + f"; float32 label agrees: {r['float32_sensitivity']['labels_agree'][t]}")
        if r.get("line_split"):
            L += [""] + split_report(r["line_split"], r["pa_sb_analysis"])
        L.append("")
    od.mkdir(parents=True, exist_ok=True)
    (od / "report.md").write_text("\n".join(L) + "\n")
    C.write_atomic(od / "metrics.json", _plain(out))
    (od / "SHA256SUMS").write_text("".join(f"{C.sha256_file(od / n)}  {n}\n" for n in ("metrics.json", "report.md")))


def _plain(x):
    """NumPy values to plain Python (a NumPy boolean is not JSON-serializable)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_plain(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        return x.item()
    return x


def hours(fmt_root: Path) -> dict:
    """For the submit helper: the released models, the GPU type their practice ran on (the evaluation stays on it; H100
    and H200 gave PA-SB identical scores) and the hours SB-X needs at the practice run's measured rate."""
    out: dict = {"models": [], "hours": 0.0, "gpu": set(), "undecided": []}
    for m in MODELS:
        if not C.read_json(fmt_root / "gates" / f"decision_{m}.json"):
            out["undecided"].append(m)
        d = released(fmt_root, m)
        if d:
            t = C.read_jsonl(fmt_root / "practice" / m / d["chosen"] / "timing.jsonl")
            rate = sum(x["seconds"] for x in t) / max(1, sum(x["n_scored"] for x in t))
            out["models"].append(m)
            out["hours"] += (240 * 180 * rate + 120) / 3600
            out["gpu"].add("L40S" if "L40S" in d["gpu"] else "H")
    return {**out, "gpu": sorted(out["gpu"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.qf.fmt")
    ap.add_argument("cmd", choices=("practice", "eval", "analyse", "hours", "formats"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--fmt-root", default="")
    ap.add_argument("--pa", default="/storage/ice1/2/1/gmat3/research/PA")
    ap.add_argument("--model", default="", choices=("",) + MODELS)
    ap.add_argument("--stop-epoch", type=float, default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd in ("practice", "eval") and not a.model:
        raise SystemExit("--model is required")
    if a.cmd == "practice":
        return run_practice(root, Path(a.pa), a.model, a.stop_epoch)
    if a.cmd == "eval":
        return run_eval(root, Path(a.fmt_root), a.model, a.stop_epoch)
    if a.cmd == "hours":
        print(json.dumps(hours(Path(a.fmt_root))))
        return 0
    if a.cmd == "formats":
        r = {m: format_difference(Path(a.fmt_root), Path(a.pa), m) for m in MODELS
             if C.read_json(Path(a.fmt_root) / "gates" / f"decision_{m}.json")}
        C.write_atomic(Path(a.fmt_root) / "analysis" / "format_difference.json", _plain(r))
        print(json.dumps(_plain(r), indent=1))
        return 0
    analyse(root, Path(a.fmt_root), Path(a.pa))
    return 0


if __name__ == "__main__":
    sys.exit(main())
