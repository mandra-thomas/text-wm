"""F3b scoring: all three arms in one GPU job (F3b_location_design.md, sections 5 and 6).

    python -m wf.research.f3b.score --tw-items F --tw-sha S --alf-items F --alf-sha S --f3-root ROOT --out-root ROOT/f3b
        [--arms qwen_block,olmo,qwen_plain] [--limit K]

Per arm: integrity checks (tokens; F3's own prompts re-scored against F3's stored values), then stage 1 (neutral line, every
version and order). Stage 2 (aligned and swapped lines) is scored for an arm x item set only if F3's success gate passed
there AND stage 1's reading is "can say where the agent is" AND F3's unchanged location gate passes on the new readout.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.f3 import probes as P
from wf.research.f3 import score as S
from wf.research.f3.analysis import read_rows
from wf.research.f3b import core as C

ARMS = ("qwen_block", "olmo", "qwen_plain")
N_REPRO = 12  # F3 prompts re-scored per item set


def answer_ids(tok, words=(" A", " B")) -> tuple[int, int]:
    from wf.families import _ids

    ids = [_ids(tok(w, add_special_tokens=False)) for w in words]
    if any(len(i) != 1 for i in ids) or ids[0] == ids[1]:
        raise SystemExit(f"{words} are not two different single tokens: {ids}")
    return ids[0][0], ids[1][0]


class Reader:
    """log p(first answer) and log p(second answer) after a prompt, as F3's scorer reads them."""

    def __init__(self, scorer, mode):
        self.sc, self.mode = scorer, mode
        if mode == "plain":
            self.ab, self.yn = answer_ids(scorer._tok), S.plain_answer_ids(scorer._tok)

    def __call__(self, t, cond, msgs, yes_no=False):
        if self.mode == "plain":
            return S.score_plain(self.sc, msgs, self.yn if yes_no else self.ab)
        a, b = ("Yes", "No") if yes_no else ("A", "B")
        r = self.sc.score_one_token_pair(t["id"], cond, msgs, a, b)
        return r.logp_plus, r.logp_minus


def check_tokens(scorer, spec, mode, items):
    from wf.families import _ids, template_reply

    if mode == "plain":
        return
    for t in items[:10] + items[-10:]:
        for u in C.stage1_units(t):
            m = C.messages(spec, t, *u)
            for w in ("A", "B"):
                want = _ids(scorer._encode_candidate(w))
                if len(want) != 1 or template_reply(scorer, m, w) != want:
                    raise SystemExit(f"{t['id']} {u}: {w!r} is not the template's reply token")


def check_reproduction(read, spec, items, f3_rows) -> dict:
    stored = {(r["id"], r["condition"]): r["L"] for r in f3_rows}
    d = []
    for t in items[:: max(1, len(items) // N_REPRO)][:N_REPRO]:
        for pol in P.POLS:
            c = P.condition("absent", "loc", pol)
            yes, no = read(t, c, P.messages(spec, t, "absent", "loc", pol), yes_no=True)
            d.append(abs(yes - no - stored[(t["id"], c)]))
    rec = {"n": len(d), "median_abs_diff": float(np.median(d)), "max_abs_diff": float(max(d))}
    if rec["median_abs_diff"] > 0.01 or rec["max_abs_diff"] > 0.25:
        raise SystemExit(f"F3's scores are not reproduced: {rec}")
    return rec


def main(argv=None) -> int:
    from wf.research.f3b import analysis as B
    from wf.scoring.logodds import LogoddsScorer

    ap = argparse.ArgumentParser(prog="wf.research.f3b.score")
    for k in ("tw-items", "tw-sha", "alf-items", "alf-sha", "f3-root", "out-root"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    sets = {"textworld": C.places(x1.load_items(a.tw_items, a.tw_sha)),
            "alfworld": C.places(x1.load_items(a.alf_items, a.alf_sha))}
    sets = {e: P.limit_pairs(v, a.limit) for e, v in sets.items()}
    prov, gpu = x1.provenance(), x1._gpu()
    if not prov["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if "L40S" not in gpu:
        raise SystemExit(f"F3b scores on F3's GPU type (L40S) only; this is {gpu}")
    rc = 0
    for arm in a.arms.split(","):
        mode, spec, t0 = S.ARMS[arm]["mode"], S.spec_for(arm), time.time()
        scorer = LogoddsScorer(spec.hf_id, model_tag=spec.tag, attn_implementation=spec.attn_implementation,
                               template_kwargs=spec.template_kwargs)
        try:
            read = Reader(scorer, mode)
            for env, items in sets.items():
                d = Path(a.out_root) / ("smoke" if a.limit else "runs") / env / arm
                d.mkdir(parents=True, exist_ok=True)
                x1._run_meta(d, {"workstream": "F3b", "arm": arm, "model": arm, "revision": spec.revision,
                                 "items_sha256": a.tw_sha if env == "textworld" else a.alf_sha, "limit": a.limit,
                                 "gpu": gpu, **prov, "env": x1._env()})
                f3_rows = read_rows(Path(a.f3_root) / "runs" / env / arm / "scores.jsonl")
                check_tokens(scorer, spec, mode, items)
                rep = check_reproduction(read, spec, items, f3_rows)
                (d / "checks.json").write_text(json.dumps({"reproduces_f3": rep}) + "\n")
                sp = d / "scores.jsonl"
                score(read, spec, items, C.stage1_units, sp)
                go, why = B.stage2_gate(items, read_rows(sp), f3_rows)
                (d / "stage2_gate.json").write_text(json.dumps({"pass": go, "why": why}) + "\n")
                print(f"[{arm}/{env}] stage 1 done {time.time() - t0:.0f}s; stage 2 gate {go} {why}", flush=True)
                if go:
                    score(read, spec, items, C.stage2_units, sp)
            print(f"[{arm}] complete {time.time() - t0:.0f}s", flush=True)
        except SystemExit as e:  # one arm's failed check does not stop the others
            print(f"[{arm}] STOPPED: {e}", flush=True)
            rc = 1
        finally:
            scorer.close()
    return rc


def score(read, spec, items, units, sp: Path) -> None:
    done = {(r["id"], r["condition"]) for r in x1._read_jsonl(sp)}
    for t in items:
        for u in units(t):
            c = C.condition(u)
            if (t["id"], c) in done:
                continue
            la, lb = read(t, c, C.messages(spec, t, *u))
            if not math.isfinite(la - lb):
                raise SystemExit(f"non-finite readout {t['id']} {c}")
            x1._append(sp, {"id": t["id"], "condition": c, "L": la - lb, "mass": math.exp(la) + math.exp(lb),
                            "item_set": t["item_set"], "pair_id": t["pair_id"], "game_id": t["game_id"],
                            "item_hash": t["item_hash"]})


if __name__ == "__main__":
    sys.exit(main())
