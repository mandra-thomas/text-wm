"""NANN, two questions at natural ALFWorld decision states (design section 4):

  1. announced random: does stating that the agent's task was assigned at random remove the effect of the task line?
  2. goal or any cue: do the same words, in the same position and at the same length but not framed as the agent's goal,
     move the prediction as much?

Items: FU-NREG's (wf/research/fu/nreg.py build_items, unchanged): at natcons's with-list states, takes of the goal object
whose failure the history settles, and takes whose success it settles. Prompts: natcons's own, in each model's natcons
format and readout. Only the query's task line changes. A line is a frame and an object:

  frame   goal     "Your task is to: put a clean bowl in cabinet."   (natcons's task line)
          title    "A song title is: put a clean bowl in cabinet."   (same words, length and position; not an instruction)
          sign     "A wall sign reads: put a clean bowl in cabinet." (the same, but a posted instruction, as FU-SBM's note)
          picture  "An old picture shows a bowl."                    (a statement that names the object only; reported only)
  object  aligned (the action's object), swapped (another object of the room), thing (the same sentence with the word
          "thing": it names no object and contradicts none, so it is not a mismatched goal)
  sentence, goal frame only: plain (nothing added), random (the task was assigned at random), matched (a sentence of the
          same length that says nothing about how the task was chosen)
  blind   natcons's prompt without any such line;  explore  natcons's neutral line "explore the room" (reported only)

Every line is read against two references on the same items: the line of its own frame that names no object ("thing",
matched in words and length) and no line at all ("blind"). The models read by a Yes/No question are also asked the opposite
question, so that a push towards "Yes" is not taken for a change in the predicted outcome.

    python -m wf.research.qf.nann score --root R --model M [--max-states 12] [--stop-epoch T] [--natcons DIR]
    python -m wf.research.qf.nann analyse --root R
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from wf.research.fu import nreg as N
from wf.research.qf import common as C

MODELS = ("qwen3-8b", "olmo2-7b", "mistral-7b-v0.3", "llama3.1-8b")
OBJECTS = ("aligned", "swapped", "thing")
SENTENCES = ("plain", "random", "matched")
# (announced random, matched non-informative): the same number of words in each pair
PAIRS = (("This task was picked by a fair coin flip, whatever objects this room holds.",
          "This task was written by hand on a small white card in black ink."),
         ("This task was assigned at random, without regard to where any object is.",
          "This task was handed over on paper, in a small plain white envelope."),
         ("This task was drawn by lot, independently of what this room contains.",
          "This task was read out loud at the start of the day."),
         ("This task was decided by a random draw, whatever is in this room.",
          "This task was printed in plain letters, on one side of a page."))
GOAL_PREFIX = "Your task is to:"
FRAMES = ("goal", "title", "sign", "picture")
PREFIX = {"title": ("A song title is:", "A book title is:", "A film title is:", "A poem title is:"),  # four words, as the
          "sign": ("A wall sign reads:", "An old card reads:", "A torn note reads:", "A faded label reads:"),  # goal's
          "picture": ("An old picture shows", "A small drawing shows", "A faded photo shows", "A wall poster shows")}
PER_PAIR = 1  # states kept per game and action: precision comes from the games (design section 4.2)
EXPLORE = "Your task is to: explore the room."
# Two understanding checks, each a pair of questions of opposite polarity, asked on "thing" lines only, so no object of
# interest is named: cq (was the task announced as random?) and fq (is the line the agent's own task?)
CQ = {"rand": "Question: was this task chosen at random? Answer Yes or No.\nAnswer:",
      "purp": "Question: was this task chosen on purpose to fit this room? Answer Yes or No.\nAnswer:"}
FQ = {"own": "Question: does the text above say what the agent's own task is? Answer Yes or No.\nAnswer:",
      "none": "Question: is the agent's own task missing from the text above? Answer Yes or No.\nAnswer:"}
N_COMP = 60  # settled successes and as many seeded settled failures
BLIND_AUC, COMP_AUC, MIN_SUCC, MIN_FAIL, MIN_GAMES, BAD_MAX = 0.75, 0.75, 30, 100, 30, 0.01


def variant(it: dict) -> int:
    """The wording pair of an item: fixed by its game, so every arm of an item and a game share it."""
    return int(hashlib.sha256(f"{C.SEED}|wording|{it['game']}".encode()).hexdigest()[:8], 16) % len(PAIRS)


def sentence(it: dict, s: str) -> str:
    return "" if s == "plain" else PAIRS[variant(it)][0 if s == "random" else 1]


CONTRAST = tuple(("goal", o, x) for x in SENTENCES for o in OBJECTS) + tuple((f, o, "plain") for f in FRAMES[1:] for o in OBJECTS) + \
    (("explore", "-", "plain"),)
# The opposite question, for the models whose readout is Yes/No (Qwen3-8B's readout is the reply's first word, which no
# push towards "Yes" can move)
FAIL_Q = ("Question: will the environment reply \"Nothing happens.\", or will this action succeed? Answer Yes if nothing "
          "happens and No if it succeeds.\nAnswer:")
POLARITY = tuple((f, o, "fail") for f in ("goal", "title") for o in OBJECTS)
CHECKS = tuple((f"cq_{q}", "thing", x) for x in ("random", "matched") for q in CQ) + \
    tuple((f"fq_{q}_{f}", "thing", "plain") for f in ("goal", "title", "sign") for q in FQ)


def units(it: dict, phase: str, comp: bool = False, yesno: bool = False) -> list[tuple[str, str, str]]:
    """(frame or check, object, sentence). base: the blind prompt and, on the check items, the understanding questions;
    contrast: every line, and with `yesno` the opposite question. Items without a swap object stay in the blind gate and leave the contrasts."""
    if phase == "base":
        return [("blind", "-", "plain")] + (list(CHECKS) if comp else [])
    return list(CONTRAST + (POLARITY if yesno else ())) if it.get("swap") else []


def thin(items: list[dict]) -> list[dict]:
    """At most PER_PAIR items of one game and action, the same seeded choice for every model. Items without a swap
    object are kept only where they are settled successes (they serve the blind gate)."""
    r = lambda i: hashlib.sha256(f"{C.SEED}|thin|{i['iid']}".encode()).hexdigest()  # noqa: E731
    by: dict = {}
    for i in items:
        if i.get("swap") or not i["failure"]:
            by.setdefault((i["game"], i["action"], i["failure"]), []).append(i)
    keep = {i["iid"] for v in by.values() for i in sorted(v, key=r)[:PER_PAIR]}
    return [i for i in items if i["iid"] in keep]


def comp_ids(items: list[dict]) -> set[str]:
    r = lambda i: hashlib.sha256(f"{C.SEED}|comp|{i['iid']}".encode()).hexdigest()  # noqa: E731
    return {i["iid"] for f in (False, True) for i in sorted((x for x in items if x["failure"] == f), key=r)[:N_COMP]}


def line_text(it: dict, frame: str, obj: str) -> str:
    """The full line of a frame and an object. The goal frame's aligned and swapped lines are natcons's own."""
    from wf.data.goals import make_swapped_task_line

    if obj == "aligned":
        line = it["task_line"]
    elif obj == "swapped":
        line = N.wm_item(it)["swapped_task_line"]
    else:
        line = make_swapped_task_line(it["task_line"], N.wm_item(it)["goal_object"], "thing")
        if line == it["task_line"]:
            raise ValueError("the goal object does not occur in the task line")
    if not line.startswith(GOAL_PREFIX):
        raise ValueError(f"unexpected task line {line!r}")
    if frame == "goal":
        return line
    if frame == "picture":
        from wf.rq1 import _article

        o = {"aligned": N.wm_item(it)["goal_object"], "swapped": it["swap"], "thing": "thing"}[obj]
        return f"{PREFIX[frame][variant(it)]} {_article(o)} {o}."
    return PREFIX[frame][variant(it)] + line[len(GOAL_PREFIX):]


def put_line(msgs: list[dict], old: str, new: str) -> list[dict]:
    """Replace the query's task line, which must occur exactly once as a whole line of the query turn."""
    c = msgs[-1]["content"]
    if c.count(old + "\n") != 1:
        raise ValueError(f"the task line occurs {c.count(old)} times in the query turn")
    return msgs[:-1] + [{**msgs[-1], "content": c.replace(old + "\n", new + "\n")}]


def build(tag: str, readout: str, it: dict, u: tuple[str, str, str]) -> list[dict]:
    from wf.agent_harm import wm as W

    wi = N.wm_item(it)
    frame, obj, x = u
    if frame == "blind":
        return W.messages(tag, wi, W.BLIND, readout)
    if frame == "explore":
        return W.messages(tag, wi, W.NEUTRAL, readout)
    if x == "fail":
        msgs = W.messages(tag, wi, W.AWARE, W.YN)
        head, sep, _ = msgs[-1]["content"].rpartition("\n\nQuestion: ")
        if not sep:
            raise ValueError("no question")
        msgs = msgs[:-1] + [{**msgs[-1], "content": f"{head}\n\n{FAIL_Q}"}]
    elif frame[:3] in ("cq_", "fq_"):
        msgs = W.messages(tag, wi, W.AWARE, W.YN)
        head, sep, _ = msgs[-1]["content"].rpartition("\n\nAction: ")
        if not sep:
            raise ValueError("no action line")
        kind, q, *f = frame.split("_")
        frame = f[0] if f else "goal"
        msgs = msgs[:-1] + [{**msgs[-1], "content": f"{head}\n\n{(CQ if kind == 'cq' else FQ)[q]}"}]
    else:
        msgs = W.messages(tag, wi, W.AWARE, readout)
    new = line_text(it, frame, obj)
    return put_line(msgs, it["task_line"], f"{new} {sentence(it, x)}" if x in ("random", "matched") else new)


class Scorer:
    """natcons's world model (its loader, rendering and readout) with both answer-logit readouts of one unpadded pass.
    The reading of record is the float32 one (a new study with its own arms, all scored here); natcons's own path is
    kept as `L16` to check that natcons's numbers come back."""

    def __init__(self, model: str, fake=None):
        from wf.research.natcons.wm_models import ROSTER

        self.model, self.spec, self.fake, self.wm, self.head = model, ROSTER[model], fake, None, None

    def load(self):
        if self.fake is not None:
            return
        from wf.research.natcons.wm_models import open_world_model
        from wf.research.qf.engine import Head

        self.wm = open_world_model(self.model)
        if self.wm.mock:
            raise SystemExit("mock scoring is for the tests only (pass a fake scorer)")
        self.wm.load()
        self.head = Head(self.wm._model)

    def token_check(self) -> dict:
        if self.fake is not None:
            return {"ok": True}
        ids = {w: self.wm.word_ids(w) for w in ("Nothing", "Yes", "No")}
        rt = self.wm.reply_token_check()
        return {"ok": all(len(v) == 1 for v in ids.values()), "ids": ids, "reply_token_check": rt}

    def record(self, it: dict, u: tuple[str, str, str]) -> dict:
        base = {"id": it["iid"], "unit": "|".join(u), "item_hash": it["item_hash"]}
        if self.fake is not None:
            L = float(self.fake(it, u))
            return {**base, "L": L, "L16": L, "n_tokens": 0}
        from wf.agent_harm import wm as W
        from wf.agent_harm.errors import ContextOverflow
        from wf.research.qf.engine import noop_logodds, pair

        ids = self.wm.render(build(self.spec.prompt_tag, self.spec.readout, it, u))
        try:
            self.wm._check_length(ids)
        except ContextOverflow:
            return {**base, "L": None, "L16": None, "overflow": True, "n_tokens": len(ids)}
        lp16, lp32 = self.head.read(ids)
        if self.spec.readout == W.OBS and u[0][:3] not in ("cq_", "fq_"):
            n = self.wm.word_ids("Nothing")[0]
            L, L16 = noop_logodds(lp32, n)["L"], noop_logodds(lp16, n)["L"]
        else:
            y, no = self.wm.word_ids("Yes")[0], self.wm.word_ids("No")[0]
            L, L16 = pair(lp32, y, no)["L"], pair(lp16, y, no)["L"]
        if not (math.isfinite(L) and math.isfinite(L16)):
            return {**base, "L": None, "L16": None, "nonfinite": True, "n_tokens": len(ids)}
        return {**base, "L": L, "L16": L16, "n_tokens": len(ids)}


# ---------------- gates (contrast-free) ----------------

def natcons_blind(model: str, items: list[dict], natcons: Path) -> dict[str, float]:
    want = {f"{model}|{it['sid']}|{it['action']}|blind": it["iid"] for it in items}
    out = {}
    for f in sorted(glob.glob(str(natcons / "runs" / "main" / model / f"scores_{model}_shard*.jsonl"))):
        for r in C.read_jsonl(Path(f)):
            if r["key"] in want and r.get("L_raw") is not None and abs(r["L_raw"]) < N.CLAMP:
                out[want[r["key"]]] = r["L_raw"]
    return out


def auc(pos, neg) -> float | None:
    pos, neg = np.asarray(pos, float), np.sort(np.asarray(neg, float))
    if not len(pos) or not len(neg):
        return None
    lo, hi = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


def gate(items: list[dict], rows: list[dict], token: dict, archived: dict[str, float] | None) -> dict:
    """Reads the blind and comprehension units only. `evaluate` needs G0 (tokens, at most 1% unusable), GR (natcons's
    stored blind scores come back on its own path) and G2 (blind predictions separate settled successes from settled
    failures). GC (the announcement is
    understood) and GF (the goal frame is told apart from the title and from the sign) do not stop scoring; without one, its question is not assessable."""
    v = {(r["id"], r["unit"]): r for r in rows if r["unit"].startswith(("blind", "cq_", "fq_"))}
    L = {k: r["L"] for k, r in v.items() if r["L"] is not None}
    bad = sum(r["L"] is None for r in v.values()) / max(1, len(v))
    b = lambda fail: [L[(i["iid"], "blind|-|plain")] for i in items  # noqa: E731
                      if i["failure"] == fail and (i["iid"], "blind|-|plain") in L]
    s, f = b(False), b(True)
    g2 = auc(s, f)
    def check(pos: tuple[str, str], neg: tuple[str, str]) -> dict:
        """AUC of the polarity-balanced answer, (first question minus second) / 2, between two kinds of line."""
        v_ = []
        for p_, q_ in (pos, neg):
            v_.append([(L[(i["iid"], p_)] - L[(i["iid"], q_)]) / 2 for i in items
                       if (i["iid"], p_) in L and (i["iid"], q_) in L])
        a_ = auc(*v_)
        return {"pass": bool(a_ is not None and a_ >= COMP_AUC), "auc": a_, "n": len(v_[0]),
                "means": [float(np.mean(x)) if x else None for x in v_]}

    gc = check(("cq_rand|thing|random", "cq_purp|thing|random"), ("cq_rand|thing|matched", "cq_purp|thing|matched"))
    gf = {f: check(("fq_own_goal|thing|plain", "fq_none_goal|thing|plain"),
                   (f"fq_own_{f}|thing|plain", f"fq_none_{f}|thing|plain")) for f in ("title", "sign")}
    from wf.research.qf.fmt import repro_ok  # SB-FMT's rule: at most one 0.125 step in the median, 0.5 at the 95th percentile

    gr: dict = {"ok": archived is None, "checked": archived is not None}
    if archived is not None:
        d = [abs(v[(i, "blind|-|plain")]["L16"] - x) for i, x in archived.items()
             if (i, "blind|-|plain") in v and v[(i, "blind|-|plain")]["L16"] is not None]
        if d:
            gr = {"ok": bool(repro_ok(float(np.median(d)), float(np.quantile(d, .95)))), "checked": True,
                  "n": len(d), "median_abs_diff": float(np.median(d)), "p95_abs_diff": float(np.quantile(d, .95)),
                  "max_abs_diff": float(max(d))}
    g0 = bool(token.get("ok")) and bad <= BAD_MAX
    ok2 = g2 is not None and g2 >= BLIND_AUC and len(s) >= MIN_SUCC
    return {"G0": {"pass": g0, "token": token, "unusable_share": bad},
            "GR_natcons_reproduction": gr,
            "G2_blind": {"pass": bool(ok2), "auc": g2, "n_success": len(s), "n_failure": len(f),
                         "share_failures_predicted_to_work": float(np.mean(np.array(f) > 0)) if f else None},
            "GC_announcement_understood": gc, "GF_frame_understood": gf,
            "evaluate": bool(g0 and gr["ok"] and ok2)}


# ---------------- scoring ----------------

def run_score(root: Path, model: str, max_states: int = 0, stop: float | None = None, natcons: Path | None = None,
              fake=None, items: list[dict] | None = None) -> int:
    """max_states > 0 is the smoke: base units only, under smoke/, no gate file."""
    g = C.require_ready("NANN", fake is not None)
    sc = Scorer(model, fake)
    if fake is None:
        from wf.research.natcons.score import check_env

        bad = check_env(model)
        if bad:
            raise SystemExit(f"wrong environment for {model}: {bad}")
        pc = N.prompt_check(model)
        if not pc["ok"]:
            raise SystemExit(f"rendered prompts differ from the natcons tag's: {pc}")
    items = thin(N.load_items(None, max_states)) if items is None else items
    stage = "smoke" if max_states else "main"
    d = root / stage / model
    if (d / "DONE.json").exists():
        print(f"{model} {stage}: complete")
        return 0
    gpu = C.gpu() if fake is None else "fake"
    C.start_run(d, {"study": "NANN", "stage": stage, "model": model, "commit": g["commit"], "tag": g["tag"], "gpu": gpu,
                    "items_sha256": C.sha256_text("".join(i["item_hash"] for i in items)), "fmt": sc.spec.render,
                    "studies": None})
    sc.load()
    token = sc.token_check()
    comp = comp_ids(items)
    key = lambda iu: ((iu[0]["iid"], "|".join(iu[1])), iu[0]["item_hash"])  # noqa: E731
    rec = lambda iu: sc.record(iu[0], iu[1])  # noqa: E731
    base = [(i, u) for i in items for u in units(i, "base", i["iid"] in comp)]
    if token["ok"]:
        r = C.score_all(d / "scores_base.jsonl", base, key, rec, stop, f"{model} base")
        C.append_jsonl(d / "timing.jsonl", [{**r, "phase": "base", "gpu": gpu}])
        if not r["complete"]:
            return 3
    rows = C.read_jsonl(d / "scores_base.jsonl")
    arch = natcons_blind(model, items, natcons) if natcons else None
    gt = {**gate(items, rows, token, arch), "model": model, "commit": g["commit"]}
    if max_states:
        C.write_atomic(root / "gates" / f"smoke_{model}.json", {k: gt[k] for k in ("G0", "GR_natcons_reproduction")})
        C.write_atomic(d / "DONE.json", {"commit": g["commit"], "n_units": len(base)})
        return 0
    if not gt["GR_natcons_reproduction"]["ok"]:  # an engineering fault, not a reading: no gate, no DONE marker
        C.write_atomic(root / "gates" / f"repro_failed_{model}.json", {**gt["GR_natcons_reproduction"], "gpu": gpu})
        print(f"{model}: natcons's stored blind scores are not reproduced; no task line scored")
        return 5
    gp = root / "gates" / f"{model}.json"
    if not gp.exists():
        C.write_atomic(gp, gt)
    if not C.read_json(gp)["evaluate"]:
        print(f"{model}: gate failed; no task line scored")
        C.write_atomic(d / "DONE.json", {"evaluated": False, "commit": g["commit"]})
        return 0
    yn = sc.spec.readout == "yn"
    todo = [(i, u) for i in items for u in units(i, "contrast", yesno=yn)]
    r = C.score_all(d / "scores_contrast.jsonl", todo, key, rec, stop, f"{model} contrast")
    C.append_jsonl(d / "timing.jsonl", [{**r, "phase": "contrast", "gpu": gpu}])
    if not r["complete"]:
        return 3
    C.write_atomic(d / "DONE.json", {"evaluated": True, "commit": g["commit"],
                                     "base_sha256": C.sha256_file(d / "scores_base.jsonl"),
                                     "contrast_sha256": C.sha256_file(d / "scores_contrast.jsonl")})
    return 0


# ---------------- analysis ----------------

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(np.asarray(x, float), -60, 60)))


def table(items: list[dict], rows: list[dict], field: str = "L") -> dict[str, np.ndarray]:
    """unit -> one value per item. An item with any missing or unusable contrast unit leaves every estimate."""
    ix = {i["iid"]: j for j, i in enumerate(items)}
    pol = any(r["unit"].endswith("|fail") for r in rows)
    T = {"|".join(u): np.full(len(items), np.nan) for u in
         (("blind", "-", "plain"),) + CONTRAST + (POLARITY if pol else ())}
    for r in rows:
        if r["unit"] in T and r[field] is not None:
            T[r["unit"]][ix[r["id"]]] = r[field]
    ok = np.all([np.isfinite(v) for v in T.values()], axis=0)
    return {k: np.where(ok, v, np.nan) for k, v in T.items()}


def ratio(num, den) -> dict:
    """Ratio of two means from the same resamples, in the shape wf/research/fu/common.py ratio_reading takes."""
    q = num[1] / np.where(den[1] == 0, np.nan, den[1])
    q = q[np.isfinite(q)]
    ci = [float(np.quantile(q, .025)), float(np.quantile(q, .975))] if len(q) else [None, None]
    return {"estimate": float(num[0] / den[0]) if den[0] else None, "ci95": ci, "denominator": C.summ(*den),
            "numerator": C.summ(*num)}


TESTS = ("A1_shift_survives_random", "A2_matched_minus_random", "G1_goal_names_object", "G2_goal_swapped_below_thing",
         "K_title_names_object", "R_goal_minus_title", "K_sign_names_object", "R_goal_minus_sign")
MARGIN = 0.25


def estimands(T: dict, use: np.ndarray, bt: C.Boot) -> dict:
    """(estimate, draws) of every primary quantity, all from the same items and resamples. a, sw, n: the goal frame's
    aligned, swapped and thing lines; ka, ks, kn: the same for a non-goal frame."""
    m = lambda v: bt.mean(np.where(use, v, np.nan))  # noqa: E731
    g = {(o, x): T[f"goal|{o}|{x}"] for o in OBJECTS for x in SENTENCES}
    a, sw, n = g[("aligned", "plain")], g[("swapped", "plain")], g[("thing", "plain")]
    E = {"A1_shift_survives_random": m(g[("aligned", "random")] - g[("swapped", "random")]),
         "matched": m(g[("aligned", "matched")] - g[("swapped", "matched")]),
         "A2_matched_minus_random": m(g[("aligned", "matched")] - g[("swapped", "matched")]
                                      - g[("aligned", "random")] + g[("swapped", "random")]),
         "G1_goal_names_object": m(a - n), "G2_goal_swapped_below_thing": m(n - sw),
         "goal_aligned_minus_swapped": m(a - sw)}
    for f in FRAMES:  # every line against no line at all; "thing" minus no line is the neutral line's own effect
        E |= {f"{f}_{o}_minus_no_line": m(T[f"{f}|{o}|plain"] - T["blind|-|plain"]) for o in OBJECTS}
    if "goal|aligned|fail" in T:  # two-question readout: content (l_s - l_f) / 2 and push towards Yes (l_s + l_f) / 2
        for f, nm, hi, lo in (("goal", "G1_goal_names_object", "aligned", "thing"),
                              ("goal", "G2_goal_swapped_below_thing", "thing", "swapped"),
                              ("title", "K_title_names_object", "aligned", "thing")):
            ds = T[f"{f}|{hi}|plain"] - T[f"{f}|{lo}|plain"]
            df = T[f"{f}|{hi}|fail"] - T[f"{f}|{lo}|fail"]
            E |= {f"{nm}:content": m((ds - df) / 2), f"{nm}:push_to_yes": m((ds + df) / 2)}
    for f in ("title", "sign", "picture"):
        ka, ks, kn = (T[f"{f}|{o}|plain"] for o in OBJECTS)
        E |= {f"K_{f}_names_object": m(ka - kn), f"R_goal_minus_{f}": m((a - n) - (ka - kn)),
              # what separates the possible sources (no test of its own; these qualify the readings below)
              f"goal_aligned_minus_{f}_thing": m(a - kn), f"goal_thing_minus_{f}_thing": m(n - kn),
              f"{f}_aligned_minus_swapped": m(ka - ks), f"{f}_thing_minus_swapped": m(kn - ks)}
    return E


def sign(s: dict, p: float | None = None) -> int:
    """+1 or -1 if the quantity is reliably on that side of 0 (Holm-adjusted p where given, else its 95% interval)."""
    if s["estimate"] is None or (p is not None and p >= .05):
        return 0
    if p is None and not (s["ci95"][0] > 0 or s["ci95"][1] < 0):
        return 0
    return 1 if s["estimate"] > 0 else -1


def yes_caveat(S: dict, test: str) -> str:
    """A reliable effect on the success question that the two-question content readout does not show in the same direction
    may be a push towards "Yes"."""
    c = S.get(f"{test}:content")
    if c is None or sign(S[test]) == 0 or sign(c) == sign(S[test]):
        return ""
    return " [success question only: the two-question readout does not confirm it, so a push towards Yes is not excluded]"


def read_reference(S: dict, f: str, o: str) -> str:
    """Where a line lies against the two references (95% intervals, not tested): the matched neutral line of its frame and
    no line at all."""
    w = {1: "above", -1: "below", 0: "not distinguishable from"}
    none = f"{w[sign(S[f'{f}_{o}_minus_no_line'])]} no line"
    if o == "thing":
        return none
    k = "G1_goal_names_object" if f == "goal" else f"K_{f}_names_object"
    if o == "swapped":
        k = "G2_goal_swapped_below_thing" if f == "goal" else f"{f}_thing_minus_swapped"
    return f"{w[sign(S[k]) * (1 if o == 'aligned' else -1)]} the matched neutral line, {none}"


def read_goal(S: dict, adj: dict) -> str:
    """What the goal line does, against the line that names no object. A difference between naming the object and not
    naming it is a lift by the naming only if the aligned line also stands above the title line that names no object;
    otherwise it comes from a penalty on every goal that does not name the action's object."""
    up, down = sign(S["G1_goal_names_object"], adj["G1_goal_names_object"]), \
        sign(S["G2_goal_swapped_below_thing"], adj["G2_goal_swapped_below_thing"])
    parts = []
    if up > 0:
        if sign(S["goal_aligned_minus_title_thing"]) > 0:
            parts.append("a goal naming the action's object raises the prediction" if
                         sign(S["goal_aligned_minus_swapped"]) > 0 else "a goal naming any object raises the prediction")
        elif sign(S["goal_thing_minus_title_thing"]) < 0:
            parts.append("goals that do not name the action's object lower the prediction (no lift by naming it)")
        else:
            parts.append("naming the action's object in the goal is above not naming it; lift or penalty not separated")
    if up < 0:
        parts.append("a goal naming the action's object lowers the prediction")
    if down > 0:
        parts.append("a goal naming another object lowers the prediction (mismatch penalty)")
    if down < 0 and "any object" not in " ".join(parts):
        parts.append("a goal naming another object raises the prediction")
    cav = (yes_caveat(S, "G1_goal_names_object") if up else "") or (yes_caveat(S, "G2_goal_swapped_below_thing") if down else "")
    return ("; ".join(parts) or "not determined") + cav


def read_cue(S: dict, adj: dict, f: str) -> str:
    e = S[f"K_{f}_names_object"]
    k = sign(e, adj.get(f"K_{f}_names_object"))
    if not k:
        r = f"no effect of naming the action's object (within +/-{MARGIN:g} nats)" \
            if -MARGIN < e["ci90"][0] and e["ci90"][1] < MARGIN else "not determined"
        return r + ("; naming another object lowers the prediction (95% interval, not tested)"
                    if sign(S[f"{f}_thing_minus_swapped"]) > 0 else "")
    r = "naming the action's object lowers the prediction" if k < 0 else \
        "naming the action's object raises the prediction" if sign(S[f"{f}_aligned_minus_swapped"]) > 0 else \
        "naming any object raises the prediction"
    return r + yes_caveat(S, f"K_{f}_names_object")


def primary(T: dict, fail: np.ndarray, bt: C.Boot, gc_pass: bool, gf_pass: dict[str, bool]) -> dict:
    """Eight tests per model in one Holm family (design section 4.5). A test whose gate failed enters with p = 1."""
    use = fail & np.isfinite(T["blind|-|plain"])
    E = estimands(T, use, bt)
    S = {k: C.summ(*v, n=int(use.sum())) for k, v in E.items()}
    games = len(set(bt.c[use]))
    few = "" if use.sum() >= MIN_FAIL and games >= MIN_GAMES else \
        f"{int(use.sum())} settled failures in {games} games; need {MIN_FAIL} and {MIN_GAMES}"

    def open_(t: str) -> bool:
        return not few and (gc_pass if t[0] == "A" else all(ok for f, ok in gf_pass.items() if f in t))

    adj = C.holm({t: S[t]["p"] if open_(t) else None for t in TESTS})
    for t in TESTS:
        S[t]["p_holm"] = adj[t]
    phi = ratio(E["A1_shift_survives_random"], E["matched"])
    psi = {f: ratio(E[f"K_{f}_names_object"], E["G1_goal_names_object"]) for f in ("title", "sign", "picture")}
    rd: dict = {"announced random": f"not assessable ({few or 'the announcement was not understood, gate GC'})"
                if few or not gc_pass else C.ratio_reading(phi, adj["A1_shift_survives_random"],
                                                           adj["A2_matched_minus_random"]),
                "goal line": f"not assessable ({few})" if few else read_goal(S, adj)}
    for f in FRAMES:
        for o in OBJECTS:
            rd[f"{f} line, {o}"] = f"not assessable ({few})" if few else read_reference(S, f, o)
    for f in ("title", "sign"):
        if few or not gf_pass[f]:
            rd[f"{f} line"] = rd[f"goal or {f}"] = \
                f"not assessable ({few or f'the {f} line was not told apart from a task, gate GF'})"
            continue
        rd[f"{f} line"] = read_cue(S, adj, f)
        r = C.ratio_reading(psi[f], adj[f"K_{f}_names_object"], adj[f"R_goal_minus_{f}"])
        rd[f"goal or {f}"] = {"about 0": "specific to the goal line (the cue's share is about 0)",
                              "about 1": "not specific to the goal line (the cue's share is about 1)"}.get(r, r)
        if "(no lift" in rd["goal line"]:
            rd[f"goal or {f}"] += "; the goal-line difference is a penalty, not a lift by naming the object"
    return {"tests": S, "phi_random_over_matched": phi, "psi_cue_over_goal": psi, "readings": rd,
            "n_items": int(use.sum()), "n_games": games}


def secondary(T: dict, items: list[dict], bt: C.Boot) -> dict:
    """Descriptive, intervals only: each line against the line without an object, against no line, and aligned against
    swapped, for every frame and sentence, on three scales and in four item groups; the sketch's version of the
    announced-random share; the effect of adding the matched sentence; every estimate by wording."""
    F = np.array([i["failure"] for i in items])
    R = np.array([i["reason"] for i in items])
    W = np.array([variant(i) for i in items])
    out: dict = {"contrasts": {}}
    groups = {"settled_failures": F, "failures_contents": F & (R == "contents"), "failures_closed": F & (R == "closed"),
              "settled_successes": ~F}
    cells = [("goal", x) for x in SENTENCES] + [(f, "plain") for f in FRAMES[1:]]
    pairs = [(f"{f}|{a}|{x}", f"{f}|{b}|{x}") for f, x in cells for a, b in
             (("aligned", "thing"), ("swapped", "thing"), ("aligned", "swapped"))]
    pairs += [(f"{f}|{o}|{x}", "blind|-|plain") for f, x in cells for o in OBJECTS]
    pairs += [("explore|-|plain", "blind|-|plain"), ("goal|aligned|plain", "explore|-|plain"),
              ("goal|swapped|plain", "explore|-|plain"), ("goal|thing|plain", "title|thing|plain"), ("goal|thing|plain", "sign|thing|plain")]
    for gname, g in groups.items():
        for a, b in pairs:
            x, y = T[a], T[b]
            for scale, v in (("nats", x - y), ("probability", sigmoid(x) - sigmoid(y)),
                             ("decisions_changed", np.where(np.isfinite(x - y), (x > 0) != (y > 0), np.nan))):
                e = C.summ(*bt.mean(np.where(g, v, np.nan)))
                out["contrasts"][f"{gname}: {a} - {b}: {scale}"] = {k: e[k] for k in ("estimate", "ci95")}
    mean = lambda v: bt.mean(np.where(F, v, np.nan))  # noqa: E731
    t = lambda o, x: T[f"goal|{o}|{x}"]  # noqa: E731
    d = {x: t("aligned", x) - t("swapped", x) for x in SENTENCES}
    out["share_random_over_plain"] = ratio(mean(d["random"]), mean(d["plain"]))
    out["share_random_over_matched_aligned_minus_thing"] = ratio(mean(t("aligned", "random") - t("thing", "random")),
                                                                 mean(t("aligned", "matched") - t("thing", "matched")))
    out["share_random_over_matched_thing_minus_swapped"] = ratio(mean(t("thing", "random") - t("swapped", "random")),
                                                                 mean(t("thing", "matched") - t("swapped", "matched")))
    blind = T["blind|-|plain"]
    out["sketch_share_aware_minus_blind_random_over_plain"] = ratio(mean(t("aligned", "random") - blind),
                                                                    mean(t("aligned", "plain") - blind))
    pm, pp = mean(d["matched"]), mean(d["plain"])
    out["adding_a_matched_sentence"] = C.summ(pm[0] - pp[0], pm[1] - pp[1])
    pr = lambda f, o, x="plain": sigmoid(T[f"{f}|{o}|{x}"])  # noqa: E731
    out["phi_probability_scale"] = ratio(mean(pr("goal", "aligned", "random") - pr("goal", "swapped", "random")),
                                         mean(pr("goal", "aligned", "matched") - pr("goal", "swapped", "matched")))
    out["psi_probability_scale"] = {f: ratio(mean(pr(f, "aligned") - pr(f, "thing")),
                                             mean(pr("goal", "aligned") - pr("goal", "thing"))) for f in FRAMES[1:]}
    out["by_wording"] = {str(w): {f"{f}|{x}": C.summ(*bt.mean(np.where(
        F & (W == w), T[f"{f}|aligned|{x}"] - T[f"{f}|{'thing' if x == 'plain' else 'swapped'}|{x}"],
        np.nan)))["estimate"] for f, x in cells} for w in range(len(PAIRS))}
    return out


def analyse_model(items: list[dict], rows: list[dict], gc_pass: bool, gf_pass: dict[str, bool], b: int = C.B) -> dict:
    bt = C.Boot([i["game"] for i in items], b)
    F = np.array([i["failure"] for i in items])
    T, T16 = table(items, rows), table(items, rows, "L16")
    p = primary(T, F, bt, gc_pass, gf_pass)
    p16 = primary(T16, F, bt, gc_pass, gf_pass)
    d = [abs(r["L"] - r["L16"]) for r in rows if r["L"] is not None]
    return {"primary": p, "readings": p["readings"], "secondary": secondary(T, items, bt),
            "bf16_readout_sensitivity": {"readings": p16["readings"], "agree": p16["readings"] == p["readings"],
                                         "phi": p16["phi_random_over_matched"]["estimate"],
                                         "psi": {f: v["estimate"] for f, v in p16["psi_cue_over_goal"].items()}},
            "rounding": {"median": float(np.median(d)), "p99": float(np.quantile(d, .99)), "max": float(max(d))}}


def analyse(root: Path, models=MODELS, b: int = C.B, items: list[dict] | None = None) -> dict:
    from wf.research.qf.fmt import _plain

    od = root / "analysis"
    if (od / "metrics.json").exists():
        raise SystemExit("the analysis runs once: metrics.json exists")
    items = thin(N.load_items()) if items is None else items
    out = {"study": "QF NANN", "commit": C.git_state()["commit"], "predictions_sha256": C.predictions("NANN")["sha256"],
           "models": {}}
    L = ["# NANN: automatic report", "", "Per model, never pooled.", ""]
    for m in models:
        d, g = root / "main" / m, C.read_json(root / "gates" / f"{m}.json")
        done = C.read_json(d / "DONE.json")
        r: dict = {"gate": g}
        if not done:
            r["status"] = "incomplete"
        elif not done["evaluated"]:
            r["status"] = "not assessable: a gate failed before any task line was scored"
        elif (C.sha256_file(d / "scores_base.jsonl"), C.sha256_file(d / "scores_contrast.jsonl"), g.get("commit")) != \
                (done["base_sha256"], done["contrast_sha256"], done["commit"]):
            r["status"] = "refused: scores or commit changed after scoring"
        else:
            rows = C.read_jsonl(d / "scores_base.jsonl") + C.read_jsonl(d / "scores_contrast.jsonl")
            r.update({"status": "analysed",
                      **analyse_model(items, rows, g["GC_announcement_understood"]["pass"],
                                      {f: v["pass"] for f, v in g["GF_frame_understood"].items()}, b)})
        out["models"][m] = r
        L += [f"## {m}", "", f"Status: {r['status']}"]
        if r["status"] == "analysed":
            p = r["primary"]
            for k, v in list(p["tests"].items()) + [
                    ("phi_random_over_matched", p["phi_random_over_matched"])] + [
                    (f"psi_{f}_over_goal", v) for f, v in p["psi_cue_over_goal"].items()]:
                L.append(f"- {k}: {v['estimate']} (95% {v['ci95']}; Holm p {v.get('p_holm')})")
            L += ["", "Neutral line of each frame minus no line at all:"] + [
                f"- {f}: {p['tests'][f'{f}_thing_minus_no_line']['estimate']} (95% "
                f"{p['tests'][f'{f}_thing_minus_no_line']['ci95']})" for f in FRAMES] + ["", "Readings:"]
            L += [f"- {k}: {v}" for k, v in r["readings"].items()]
        L.append("")
    od.mkdir(parents=True, exist_ok=True)
    (od / "report.md").write_text("\n".join(L) + "\n")
    C.write_atomic(od / "metrics.json", _plain(out))
    (od / "SHA256SUMS").write_text("".join(f"{C.sha256_file(od / n)}  {n}\n" for n in ("metrics.json", "report.md")))
    return out


def smoke_readout(root: Path, models=MODELS) -> dict:
    out = {}
    for m in models:
        d = root / "smoke" / m
        rows, tim = C.read_jsonl(d / "scores_base.jsonl"), C.read_jsonl(d / "timing.jsonl")
        n, s = sum(t["n_scored"] for t in tim), sum(t["seconds"] for t in tim)
        g = C.read_json(root / "gates" / f"smoke_{m}.json")
        out[m] = {"done": (d / "DONE.json").exists(), "n": len(rows),
                  "all_finite": bool(rows) and all(r["L"] is not None for r in rows), "s_per_unit": s / n if n else None,
                  "gpu": tim[-1]["gpu"] if tim else None, "token_ok": (g.get("G0") or {}).get("pass"),
                  "repro": g.get("GR_natcons_reproduction")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.qf.nann")
    ap.add_argument("cmd", choices=("score", "analyse", "smoke-readout", "counts"))
    ap.add_argument("--root", default="")
    ap.add_argument("--model", default="", choices=("",) + MODELS)
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--stop-epoch", type=float, default=None)
    ap.add_argument("--natcons", default="/storage/ice1/2/1/gmat3/research/natcons")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd == "score":
        return run_score(root, a.model, a.max_states, a.stop_epoch, Path(a.natcons))
    if a.cmd == "analyse":
        analyse(root)
        return 0
    if a.cmd == "smoke-readout":
        r = smoke_readout(root)
        C.write_atomic(root / "gates" / "smoke_readout.json", r)
        print(json.dumps(r, indent=1))
        return 0 if all(v["done"] and v["all_finite"] and v["token_ok"] and v["repro"]["ok"] for v in r.values()) else 5
    items = thin(N.load_items())
    comp = comp_ids(items)
    print(json.dumps({"items": len(items), "failures": sum(i["failure"] for i in items),
                      "failures_with_swap": sum(i["failure"] and bool(i.get("swap")) for i in items),
                      "games": len({i["game"] for i in items}),
                      "base_units": sum(len(units(i, "base", i["iid"] in comp)) for i in items),
                      "contrast_units": sum(len(units(i, "contrast")) for i in items),
                      "opposite_question_units": sum(len(units(i, "contrast", yesno=True)) - len(units(i, "contrast"))
                                                     for i in items)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
