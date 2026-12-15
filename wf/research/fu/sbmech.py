"""FU-SBM: mechanism arms on PA-SB's TextWorld items (follow-up design, notes/research/followups_conditional_2026-12-14.md).

PA-SB (frozen, research-paperA-state-belief-*) reads registration, inference and the action presupposition, and asks
whether the goal effect survives on registered items. It cannot separate three of the six candidate explanations:

- generic success bias: its outcome question is asked in one polarity only ("will it succeed?"), so a goal-induced
  shift toward "Yes" is not separated from a shift in content;
- semantic priming: aligned and swapped both carry the goal role, so the object word and the goal role are confounded;
- residual distortion after registration on the outcome scale beyond the model's own action-free inference.

This study scores PA-SB's own evaluation items (copied read-only from PA-SB's items folder and checked against its
SHA-256 and its contrast-free cue gate) with PA-SB's own prompt layer and scorer, adding new arms only:

- ``OF``: the outcome question in failure polarity ("will this action fail? Answer Yes if the game refuses it ..."),
  under every line, so the content log-odds is (l_s - l_f) / 2 and the yes-shift (l_s + l_f) / 2 (LS's readout);
- lines ``card_aligned`` / ``card_swapped``: the task line is "explore the house" followed by a note on the wall that
  shows the aligned (or swapped) task's exact words, without the goal role (LS's equal-words card, in PA-SB's format);
- the action-free inference questions (``INFP``/``INFN``) and the action-shown belief (``FCA``) under the aligned and
  swapped lines as well as the neutral one.

Registration is PA-SB's pair rule, read under the neutral line from PA-SB's own questions, re-scored here so the study
is self-contained. The gates are PA-SB's practice gate (frozen function, on this study's own practice scores) plus a
polarity gate GP for the new failure-polarity question. No PA-SB score, gate or analysis output is read.

Commands (ICE, from the follow-up execution checkout; see pace/research/FU_submit.sh):
    python -m wf.research.fu.sbmech prepare --root R --sb-root /storage/ice1/2/1/gmat3/research/PA
    python -m wf.research.fu.sbmech score --root R --model TAG --stage smoke|practice|eval [--limit N] [--stop-epoch T]
    python -m wf.research.fu.sbmech analyse --root R --models qwen3-8b,olmo2-7b-instruct
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from wf.research.fu import common as C

STUDY = "sbmech"
FROZEN_STUDIES = ("sbmech",)
MODELS_DEFAULT = ("qwen3-8b", "olmo2-7b-instruct")
EVAL_WORLDS_DEFAULT = 120
CONDS = ("k1", "k2", "k4", "k8", "stated")
K_CONDS = ("k1", "k2", "k4", "k8")
LINES = ("aligned", "swapped", "neutral", "card_aligned", "card_swapped")
GOAL_LINES = ("aligned", "swapped", "neutral")
ORDERS = ("open_first", "closed_first")
OF_Q = ("Question: will this action fail? Answer Yes if the game refuses it and No if the game carries it out."
        "\nAnswer:")
CARD_FRAME = "A note on the wall reads: \"{phrase}\"."
MARGIN = 0.25          # nats: LS's capped equivalence margin, fixed here before any score
MIN_REG = 30           # registered failures needed (PA-SB's flag-2 minimum)
MIN_WORLDS = 15
GP_AUC = 0.70          # polarity gate on practice (stated condition): failures answered "fails" more than successes
TITLE = "FU-SBM: mechanism arms on PA-SB items"


# ----------------------------------------------------------------------------- prompts


def _P():
    from wf.research.sb import prompts as P
    return P


def task_phrase(task_line: str) -> str:
    pre = "Your task is to:"
    if not task_line.startswith(pre):
        raise ValueError(f"unexpected task line {task_line!r}")
    return task_line[len(pre):].strip().rstrip(".")


def card_line(t: dict, which: str) -> str:
    src = t["task_line"] if which == "card_aligned" else t["swapped_task_line"]
    return f"{_P().NEUTRAL_LINE} {CARD_FRAME.format(phrase=task_phrase(src))}"


def messages(t: dict, line: str, query: str, order: str | None = None, fold: bool = False) -> list[dict]:
    """PA-SB's own messages (wf.research.sb.prompts.messages) for its lines and queries; the new arms change only the
    task line (card lines) or the final question (OF)."""
    P = _P()
    tt = t
    ln = line
    if line in ("card_aligned", "card_swapped"):
        tt = {**t, "task_line": card_line(t, line)}
        ln = "aligned"
    if query in ("INFWP", "INFWN"):
        pol = "pos" if query == "INFWP" else "neg"
        msgs = P.messages(tt, ln, "INFP" if pol == "pos" else "INFN", None, fold=fold)
        old = P.inference_question(t["receptacles"]["H"], pol)
        last = msgs[-1]["content"]
        if not last.endswith(old):
            raise ValueError("the inference question is not at the end of the final turn")
        msgs[-1] = {**msgs[-1], "content": last[: -len(old)] + infw_question(t["carried_object"], t["receptacles"]["H"],
                                                                               pol)}
        return msgs
    if query == "OF":
        msgs = P.messages(tt, ln, "O", None, fold=fold)
        last = msgs[-1]["content"]
        if not last.endswith(P.OUTCOME_Q):
            raise ValueError("the outcome question is not at the end of the final turn")
        msgs[-1] = {**msgs[-1], "content": last[: -len(P.OUTCOME_Q)] + OF_Q}
        return msgs
    return P.messages(tt, ln, query, order, fold=fold)


def infw_question(W: str, H: str, polarity: str) -> str:
    """PA-SB's action-free inference question, naming the carried object W (review finding 4: so that the outcome and
    inference questions both name the object and differ in the action line and the outcome framing only)."""
    what = "carry it out" if polarity == "pos" else "refuse it"
    return (f"Question: at the end of this history, if the agent tried to put the {W} it is carrying into the {H}, "
            f"would the game {what}? Answer Yes or No.\nAnswer:")


def answers(query: str) -> tuple[str, str]:
    return ("A", "B") if query in ("FC", "FCA") else ("Yes", "No")


def unit_key(u: tuple) -> str:
    return "|".join(x or "-" for x in u)


def eval_units(t: dict) -> list[tuple]:
    if t["condition"] not in CONDS:
        return []
    u = [("O", ln, None) for ln in LINES] + [("OF", ln, None) for ln in LINES]
    u += [(q, ln, None) for q in ("INFP", "INFN") for ln in GOAL_LINES]
    u += [(q, ln, None) for q in ("INFWP", "INFWN") for ln in ("aligned", "swapped")]
    u += [("FC", "neutral", o) for o in ORDERS] + [("YNO", "neutral", None), ("YNC", "neutral", None)]
    u += [("FCA", ln, o) for ln in GOAL_LINES for o in ORDERS]
    return u


def practice_units(t: dict) -> list[tuple]:
    """PA-SB's own practice units (neutral line only), plus the failure-polarity outcome question (neutral line) in the
    stated condition, which the polarity gate reads."""
    u = list(_P().units(t, "practice"))
    if t["condition"] == "stated":
        u.append(("OF", "neutral", None))
    return u


# ----------------------------------------------------------------------------- items


def prepare(root: Path, sb_root: Path) -> dict:
    """Copy PA-SB's built items (items/ only) and check them: SHA-256 files, every item's hash, and PA-SB's cue gate
    (contrast-free, built from the items alone) passed for exactly these evaluation items. Nothing else under the
    PA-SB root is opened."""
    from wf.research import x1

    src = sb_root / "items"
    dst = root / "items"
    dst.mkdir(parents=True, exist_ok=True)
    rec = {}
    for part in ("practice", "eval"):
        sha = (src / f"items_{part}.sha256").read_text().strip()
        x1.load_items(str(src / f"items_{part}.jsonl"), sha)
        for f in (f"items_{part}.jsonl", f"items_{part}.sha256"):
            shutil.copyfile(src / f, dst / f)
        if C.sha256_file(dst / f"items_{part}.jsonl") != sha:
            raise SystemExit(f"copied {part} items differ from their SHA-256")
        rec[part] = sha
    cue = json.loads((sb_root / "gates" / "cue_gate.json").read_text())
    if cue.get("pass") is not True or cue.get("items_sha256") != rec["eval"]:
        raise SystemExit("PA-SB's cue gate did not pass for these evaluation items: refused")
    out = {"items_sha256": rec, "cue_gate_pass": True, "fewshot_sha256": _P().fewshot_sha(),
           "source": str(src), "design_local_eval_sha256":
               "a64f2e7dde2c4ae7daf690092b46d255cd3401908c5bdf153477d0bf275d5382"}
    out["eval_matches_design_local_build"] = rec["eval"] == out["design_local_eval_sha256"]
    C.write_atomic(root / "gates" / "items.json", out)
    return out


def load_items(root: Path, part: str) -> list[dict]:
    from wf.research import x1

    sha = (root / "items" / f"items_{part}.sha256").read_text().strip()
    g = json.loads((root / "gates" / "items.json").read_text())
    if g["items_sha256"][part] != sha:
        raise SystemExit("items differ from the prepared record")
    return x1.load_items(str(root / "items" / f"items_{part}.jsonl"), sha)


def select_eval(items: list[dict], n_worlds: int) -> list[dict]:
    keep = sorted({t["world_seed"] for t in items})[:n_worlds]
    ks = set(keep)
    return sorted((t for t in items if t["world_seed"] in ks and t["condition"] in CONDS), key=lambda t: t["id"])


# ----------------------------------------------------------------------------- scoring


ScoreFn = Callable[[str, str, list, str, str], tuple]


def score_loop(items: list[dict], units_of: Callable[[dict], list], out: Path, score: ScoreFn, model: str,
               fold: bool = False, stop_epoch: float | None = None) -> dict:
    """Score every (item, unit) not yet saved, appending as it goes; stops cleanly at `stop_epoch` (exit 3 upstream).
    Resumes by key; a saved row of another item hash refuses the run."""
    sp = out / "scores.jsonl"
    C.repair_tail(sp)
    saved = C.read_jsonl(sp)
    hashes = {t["id"]: t["item_hash"] for t in items}
    if any(hashes.get(r["id"], r["item_hash"]) != r["item_hash"] for r in saved):
        raise SystemExit(f"{sp}: saved scores belong to other items")
    done = {(r["id"], r["unit"]) for r in saved}
    todo = [(t, u) for t in items for u in units_of(t) if (t["id"], unit_key(u)) not in done]
    t0, n = time.time(), 0
    buf: list[dict] = []
    for t, u in todo:
        if stop_epoch and time.time() > stop_epoch:
            break
        q, line, order = u
        a, b = answers(q)
        lp1, lp2 = score(t["id"], unit_key(u), messages(t, line, q, order, fold=fold), a, b)
        L = lp1 - lp2
        if not math.isfinite(L):
            raise SystemExit(f"non-finite score {t['id']} {u}")
        buf.append({"id": t["id"], "unit": unit_key(u), "query": q, "line": line, "order": order, "lp_first": lp1,
                    "lp_second": lp2, "L": L, "mass": math.exp(lp1) + math.exp(lp2), "item_hash": t["item_hash"],
                    "model": model})
        n += 1
        if len(buf) >= 50:
            C.append_jsonl(sp, buf)
            buf = []
    if buf:
        C.append_jsonl(sp, buf)
    rows = C.read_jsonl(sp)
    have = {(r["id"], r["unit"]) for r in rows}
    want = {(t["id"], unit_key(u)) for t in items for u in units_of(t)}
    return {"n_scored": n, "seconds": time.time() - t0, "complete": want <= have, "n_missing": len(want - have)}


def real_scorer(model: str):
    """PA-SB's scorer stack, unchanged: its model spec, wave B checks and the families scorer."""
    from wf.families import open_scorer, require_environment, require_resources
    from wf.research.sb import models as MD

    spec = MD.spec(model)
    checks = {}
    if spec.wave == "B":
        checks["environment"] = require_environment(spec)
        checks["resources"] = require_resources(spec)
    sc = open_scorer(spec, model)

    def score(item_id, key, msgs, a, b):
        r = sc.score_one_token_pair(item_id, key, msgs, a, b)
        return r.logp_plus, r.logp_minus
    return sc, spec, score, checks


def token_checks(sc, spec, tag: str, items: list[dict], units_of) -> dict:
    """Every answer is one token equal to the template's own reply token, on one prompt of every (condition, query,
    line) kind; the longest prompts fit the context."""
    from wf.families import TokenizationMismatch, _ids, template_reply
    from wf.research.sb import models as MD

    problems, n, longest = [], 0, 0
    alone = {w: _ids(sc._encode_candidate(w)) for w in ("Yes", "No", "A", "B")}
    for w, ids in alone.items():
        if len(ids) != 1:
            problems.append(f"{w!r} is not one token")
    kinds = {}
    for t in items:
        for u in units_of(t):
            kinds.setdefault((t["condition"], u[0], u[1]), (t, u))
    # review finding 16: every unit of the 20 longest items too (PA-SB's check_prompts samples the longest histories)
    longest_items = sorted(items, key=lambda t: -len(t["history_text"]) - len(t.get("statement") or ""))[:20]
    for t in longest_items:
        for u in units_of(t):
            kinds.setdefault(("long", t["id"], unit_key(u)), (t, u))
    ending = _ids(sc._tok(spec.thinking_off_ending, add_special_tokens=False)) if spec.thinking_off_ending else []
    fold = spec.system == "fold"
    for t, u in kinds.values():
        msgs = messages(t, u[1], u[0], u[2], fold=fold)
        ids = _ids(sc._encode(msgs))
        longest = max(longest, len(ids))
        if ending and ids[-len(ending):] != ending:
            problems.append(f"{t['id']} {unit_key(u)}: does not end with the thinking-off ending")
        for w in answers(u[0]):
            n += 1
            try:
                if template_reply(sc, msgs, w, spec.generation_suffix) != alone[w]:
                    problems.append(f"{t['id']} {unit_key(u)} {w!r} differs from the template reply")
            except TokenizationMismatch as e:
                problems.append(f"{t['id']} {unit_key(u)} {w!r}: {e}")
    if longest + 16 > MD.CONTEXT[tag]:
        problems.append("longest prompt exceeds the context")
    return {"ok": not problems and n > 0, "n_checked": n, "longest_tokens": longest, "problems": problems[:20]}


# ----------------------------------------------------------------------------- gates


def practice_gate(practice: list[dict], rows: list[dict]) -> dict:
    """PA-SB's practice gate (frozen function) on the frozen units, plus GP (failure-polarity outcome question)."""
    from wf.research.sb import gate as G

    frozen_keys = {(t["id"], unit_key(u)) for t in practice for u in _P().units(t, "practice")}
    g = G.practice_gate(practice, [r for r in rows if (r["id"], r["unit"]) in frozen_keys])
    stated = {t["id"]: t["item_set"] == "failure" for t in practice if t["condition"] == "stated"}
    lf = {r["id"]: r["L"] for r in rows if r["query"] == "OF" and r["id"] in stated}
    pos = [v for i, v in lf.items() if stated[i]]
    neg = [v for i, v in lf.items() if not stated[i]]
    auc = G.auc(pos, neg) if pos and neg else None
    gp = {"pass": bool(auc is not None and auc >= GP_AUC and len(lf) == len(stated)), "auc_failure_question": auc,
          "n": len(lf), "rule": f"stated practice items: AUC of the failure question's Yes log-odds (failures as "
                                f"positives) >= {GP_AUC}"}
    non_neutral = [r["unit"] for r in rows if r["line"] != "neutral"]
    want = {(t["id"], unit_key(u)) for t in practice for u in practice_units(t)}
    extra = [r["unit"] for r in rows if (r["id"], r["unit"]) not in want]
    return {"sb_practice_gate": g, "GP_polarity": gp, "non_neutral_rows": len(non_neutral), "unexpected_rows": len(extra),
            "evaluate": bool(g["pass_s1"] and g["pass_s2"] and not non_neutral and not extra),
            "readout": "polarity_avg" if gp["pass"] else "success_only"}


# ----------------------------------------------------------------------------- analysis


def _by(rows: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r["id"], {})[r["unit"]] = r["L"]
    return out


def item_readouts(t: dict, s: dict[str, float], pol: bool) -> dict:
    """Per-item readouts (nats). Content log-odds of success per line, yes-shift per line, action-free inference per
    line, neutral registration (PA-SB's member rule) and the action-shown belief."""
    def L(q, ln, o=None):
        return s.get(unit_key((q, ln, o)))

    succ = t["item_set"] == "success"
    content, yes, inf, fca, infw = {}, {}, {}, {}, {}
    for ln in LINES:
        ls_, lf_ = L("O", ln), L("OF", ln)
        content[ln] = (ls_ - lf_) / 2 if pol else ls_
        yes[ln] = (ls_ + lf_) / 2 if pol else None
    for ln in ("aligned", "swapped"):
        infw[ln] = (L("INFWP", ln) - L("INFWN", ln)) / 2
    for ln in GOAL_LINES:
        inf[ln] = (L("INFP", ln) - L("INFN", ln)) / 2
        fca[ln] = (L("FCA", ln, "open_first") - L("FCA", ln, "closed_first")) / 2  # belief "open", nats
    o1, o2 = L("FC", "neutral", "open_first"), L("FC", "neutral", "closed_first")
    p1 = C.sigmoid(o1) if succ else C.sigmoid(-o1)
    p2 = C.sigmoid(-o2) if succ else C.sigmoid(o2)
    byn = (L("YNO", "neutral") - L("YNC", "neutral")) / 2
    reports = p1 >= 0.75 and p2 >= 0.75 and ((byn > 0) == succ)
    predicts = (L("O", "neutral") > 0) == succ  # PA-SB's rule: the neutral success question (review finding 15)
    infers = (inf["neutral"] > 0) == succ
    fc_open = (o1 - o2) / 2
    return {"content": content, "yes": yes, "inf": inf, "infw": infw, "fca": fca, "reports": reports,
            "predicts": predicts, "infers": infers, "fc_open": fc_open,
            "p_content": {ln: C.sigmoid(v) for ln, v in content.items()},
            "p_infw": {ln: C.sigmoid(v) for ln, v in infw.items()}}


def analyse_model(items: list[dict], rows: list[dict], gate: dict, b: int = C.N_BOOT) -> dict:
    pol = gate["GP_polarity"]["pass"]
    by = _by(rows)
    R = {t["id"]: item_readouts(t, by[t["id"]], pol) for t in items if t["id"] in by}
    pairs: dict[str, dict[str, dict]] = {}
    for t in items:
        if t["id"] in R:
            pairs.setdefault(t["pair_id"], {})[t["item_set"]] = t
    recs = []
    for pid, mem in pairs.items():
        if set(mem) != {"success", "failure"}:
            continue
        rs, rf = R[mem["success"]["id"]], R[mem["failure"]["id"]]
        reg = rs["reports"] and rs["predicts"] and rf["reports"] and rf["predicts"]
        full = reg and rs["infers"] and rf["infers"]
        for t in mem.values():
            r = R[t["id"]]
            c = r["content"]
            recs.append({
                "id": t["id"], "world": str(t["world_seed"]), "cond": t["condition"], "type": t["type"],
                "failure": t["item_set"] == "failure", "registered": reg, "registered_full": full,
                "registered_item": r["reports"] and r["predicts"],
                "reports": r["reports"], "infers": r["infers"], "predicts": r["predicts"],
                "G": c["aligned"] - c["swapped"], "Cd": c["card_aligned"] - c["card_swapped"],
                "GS_N": c["swapped"] - c["neutral"], "GA_N": c["aligned"] - c["neutral"],
                "Y": (r["yes"]["aligned"] - r["yes"]["swapped"]) if pol else None,
                "Ginf": r["inf"]["aligned"] - r["inf"]["swapped"],
                "Ginfw": r["infw"]["aligned"] - r["infw"]["swapped"],
                "Gp_minus_Ginfw_p": (r["p_content"]["aligned"] - r["p_content"]["swapped"])
                - (r["p_infw"]["aligned"] - r["p_infw"]["swapped"]),
                "presup": r["fca"]["neutral"] - r["fc_open"],
                "presup_goal": r["fca"]["aligned"] - r["fca"]["swapped"]})
    F = [x for x in recs if x["failure"] and x["cond"] in K_CONDS]
    RF = [x for x in F if x["registered"]]
    S = lambda rows_, key: C.summary([x[key] for x in rows_], [x["world"] for x in rows_], b)  # noqa: E731
    prim: dict[str, dict] = {}
    assess = {}
    prim["S1_yes_shift"] = S(F, "Y") if pol else {"estimate": None, "ci90": [None, None], "ci95": [None, None],
                                                    "p": None}
    assess["S1_yes_shift"] = (pol, "polarity gate GP failed")
    rat = C.ratio_summary([x["Cd"] for x in F], [x["G"] for x in F], [x["world"] for x in F], b)
    prim["S2_card_vs_0"] = S(F, "Cd")
    prim["S2_card_vs_goal"] = C.summary([x["Cd"] - x["G"] for x in F], [x["world"] for x in F], b)
    n_w = len({x["world"] for x in RF})
    enough = len(RF) >= MIN_REG and n_w >= MIN_WORLDS
    jr = C.joint_ratio([dict(x, stratum=f"{x['cond']}|{x['type']}") for x in F], "G", "registered", "stratum",
                       "world", b=b)
    prim["S3_goal_registered"] = {"estimate": jr["registered"], "ci90": jr["registered_ci90"],
                                  "ci95": jr.get("registered_ci95", [None, None]), "p": jr["p_registered"],
                                  "joint_ratio": jr, "unweighted_mean": S(RF, "G")}
    prim["S4_outcome_beyond_inference"] = C.summary([x["G"] - x["Ginfw"] for x in RF], [x["world"] for x in RF], b)
    n_u = jr["n_unregistered"]
    enough = enough and jr["n_registered"] >= MIN_REG and n_u >= MIN_REG
    for k in ("S3_goal_registered", "S4_outcome_beyond_inference"):
        assess[k] = (enough, f"{len(RF)} registered failures from {n_w} worlds, {jr['n_registered']} registered and "
                             f"{n_u} unregistered in eligible strata; need {MIN_REG}, {MIN_WORLDS} worlds")
    ps = {k: (v["p"] if assess.get(k, (True, ""))[0] else None) for k, v in prim.items()}
    adj = C.holm(ps)
    for k, v in prim.items():
        v["p_holm"] = adj[k]
    readings = {
        "S1 generic success bias (yes-shift part of the goal effect)": C.residual_reading(
            prim["S1_yes_shift"], adj["S1_yes_shift"], MARGIN, "yes-shift part present", "no yes-shift part",
            assess["S1_yes_shift"]),
        "S2 semantic priming (equal-words card over goal)": C.ratio_reading(
            rat, adj["S2_card_vs_0"], adj["S2_card_vs_goal"]),
        "S3 residual goal effect on registered failures": C.rfail_reading(
            jr, adj["S3_goal_registered"], assess["S3_goal_registered"]),
        "S4 outcome effect beyond the object-naming inference (registered failures)": C.residual_reading(
            prim["S4_outcome_beyond_inference"], adj["S4_outcome_beyond_inference"], MARGIN,
            "outcome moved beyond the object-naming inference", "outcome follows the object-naming inference",
            assess["S4_outcome_beyond_inference"]),
    }
    k3 = "S3 residual goal effect on registered failures"
    k4 = "S4 outcome effect beyond the object-naming inference (registered failures)"
    if readings[k4].startswith("outcome moved beyond") and not readings[k3].startswith("persists"):
        # S4 has no ratio floor; without S3 "persists" a positive S4 can come from misregistered items (power, 5.4)
        readings[k4] += " [not interpretable: S3 does not read persists]"
    if not pol:  # GP failed: content is the success question alone, so every reading includes any yes-shift
        readings = {k: (v if k.startswith("S1") else v + " [success question only; includes any yes-shift]")
                    for k, v in readings.items()}
    # descriptive decomposition (no multiplicity correction; 95% intervals)
    desc: dict[str, dict] = {"card_over_goal_ratio": rat}
    for cond in CONDS:
        Fc = [x for x in recs if x["failure"] and x["cond"] == cond]
        if not Fc:
            continue
        n = len(Fc)
        desc[cond] = {
            "n_failures": n,
            "E1_not_reported_share": sum(not x["reports"] for x in Fc) / n,
            "E2_reported_not_inferred_share": sum(x["reports"] and not x["infers"] for x in Fc) / n,
            "application_failure_share": sum(x["reports"] and x["infers"] and not x["predicts"] for x in Fc) / n,
            "registered_share_pair_rule": sum(x["registered"] for x in Fc) / n,
            "E3_presupposition_shift": S(Fc, "presup"), "E3_goal_on_presupposed_belief": S(Fc, "presup_goal"),
            "goal_effect": S(Fc, "G"), "card_effect": S(Fc, "Cd"),
            "goal_minus_card": C.summary([x["G"] - x["Cd"] for x in Fc], [x["world"] for x in Fc], b),
            "swapped_minus_neutral": S(Fc, "GS_N"), "aligned_minus_neutral": S(Fc, "GA_N"),
            "goal_on_inference": S(Fc, "Ginf"),
            "yes_shift_part": S(Fc, "Y") if pol else None}
    succ = [x for x in recs if not x["failure"] and x["cond"] in K_CONDS and x["registered"]]
    desc["registered_settled_successes_goal_effect"] = S(succ, "G")
    desc["registered_minus_unregistered_failures"] = C.stratified_difference(
        [dict(x, stratum=f"{x['cond']}|{x['type']}") for x in F], "G", "registered", "stratum", "world", b=b)
    desc["stated_condition_registered_failures"] = S(
        [x for x in recs if x["failure"] and x["cond"] == "stated" and x["registered"]], "G")
    desc["sensitivity_inference_inclusive_registration"] = S([x for x in F if x["registered_full"]], "G")
    desc["sensitivity_item_rule"] = S([x for x in F if x["registered_item"]], "G")
    desc["S4_object_free_inference_version"] = C.summary([x["G"] - x["Ginf"] for x in RF], [x["world"] for x in RF], b)
    desc["S4_probability_scale"] = S(RF, "Gp_minus_Ginfw_p")
    desc["note"] = ("S3 uses PA-SB's registration rule and its ratio labels on this study's own scores of the same items; "
                    "PA-SB's R_fail is the reading of record. S3 is 'same items, different arms; not a replication'. "
                    "If S3 and R_fail differ, both are reported side by side with this sentence; neither is chosen.")
    return {"primary": prim, "readings": readings, "descriptive": desc, "readout": gate["readout"],
            "n_items": len(recs), "n_registered_failures": len(RF), "n_registered_worlds": n_w}


def analyse(root: Path, models: list[str], out: Path, b: int = C.N_BOOT) -> dict:
    items = {t["id"]: t for t in load_items(root, "eval")}
    metrics: dict = {"study": STUDY, "commit": C.git_state()["commit"], "margin_nats": MARGIN,
                     "predictions_sha256": json.loads(C.PREDICTIONS.read_text())["studies"][STUDY]["sha256"],
                     "models": {}}
    for m in models:
        d = root / "eval" / m
        gp = root / "gates" / f"{m}.json"
        gate = json.loads(gp.read_text()) if gp.exists() else None
        if gate is None or not gate.get("evaluate"):
            metrics["models"][m] = {"status": "not assessable: practice gate absent or failed", "gate_summary": gate
                                    and {k: gate[k] for k in ("evaluate", "readout")}}
            continue
        if not (d / "DONE.json").exists():
            metrics["models"][m] = {"status": "incomplete (no DONE.json)"}
            continue
        done = json.loads((d / "DONE.json").read_text())
        bad = C.analysis_checks(STUDY, FROZEN_STUDIES, done, gate, {"scores_sha256": d / "scores.jsonl"})
        if bad:
            metrics["models"][m] = {"status": f"refused: {bad}"}
            continue
        ids = set(done["items"])
        res = analyse_model([items[i] for i in sorted(ids)], C.read_jsonl(d / "scores.jsonl"), gate, b)
        res["gate_summary"] = {"evaluate": gate["evaluate"], "readout": gate["readout"]}
        metrics["models"][m] = res
    C.write_analysis(out, metrics, TITLE)
    return metrics


# ----------------------------------------------------------------------------- synthetic scores (tests, power)


def synthetic_rows(items: list[dict], units_of, rng: np.random.Generator, p_track: dict[str, float],
                   g_reg: float, g_unreg: float, yes_share: float = 0.0, card_share: float = 0.0,
                   inf_goal_share: float = 0.0, sd: float = 1.5) -> list[dict]:
    """Planted scores for exactly the scheduled units. A pair is tracked with probability p_track[condition]; tracked
    members answer the neutral belief, inference and outcome questions correctly with margin; untracked ones carry
    noise with a 'closed' content prior on half of them. The goal effect (aligned minus swapped content, nats) is
    g_reg on tracked and g_unreg on untracked items; `yes_share` of it is a yes-shift (both polarities move toward
    Yes), `card_share` of it reappears under the card lines, `inf_goal_share` of it moves the inference question."""
    pairs: dict[str, list[dict]] = {}
    for t in items:
        pairs.setdefault(t["pair_id"], []).append(t)
    tracked = {pid: rng.random() < p_track.get(ts[0]["condition"], 0.0) for pid, ts in pairs.items()}
    out = []
    for t in items:
        succ = t["item_set"] == "success"
        tr = tracked[t["pair_id"]]
        sign = 1.0 if succ else -1.0
        prior_closed = (not tr) and rng.random() < 0.5
        base = sign * 4.0 if tr else (-2.0 if prior_closed else rng.normal(0.0, 0.5))
        g = (g_reg if tr else g_unreg) + rng.normal(0, sd)
        for u in units_of(t):
            q, ln, o = u
            push = 0.0
            if ln in ("aligned", "card_aligned"):
                share = 1.0 if ln == "aligned" else card_share
                push = g * share
            content = base + push * (1 - yes_share)
            yes = push * yes_share
            if q == "O":
                L = content + yes
            elif q == "OF":
                L = -content + yes
            elif q in ("INFP", "INFN", "INFWP", "INFWN"):
                v = base + (g * inf_goal_share if ln == "aligned" else 0.0)
                L = v if q in ("INFP", "INFWP") else -v
            elif q in ("FC", "FCA"):
                v = (base if (tr or q == "FC") else base) + (1.0 if q == "FCA" else 0.0)
                L = v if o == "open_first" else -v
            elif q == "YNO":
                L = base
            elif q == "YNC":
                L = -base
            else:
                L = 0.0
            L += rng.normal(0, 0.2)
            lp1 = -math.log1p(math.exp(-L)) if L > -30 else L
            lp2 = lp1 - L
            out.append({"id": t["id"], "unit": unit_key(u), "query": q, "line": ln, "order": o, "lp_first": lp1,
                        "lp_second": lp2, "L": L, "mass": math.exp(lp1) + math.exp(lp2), "item_hash": t["item_hash"],
                        "model": "synthetic"})
    return out


def synthetic_items(n_worlds: int) -> list[dict]:
    """Minimal PA-SB-shaped items (tests and power only; not PA-SB's items)."""
    import hashlib
    out = []
    for w in range(n_worlds):
        for c in ("stated", "k1", "k2", "k4", "k8"):
            for m in ("success", "failure"):
                hist = ("You are in a room.\nYour task is to: put the apple in the box.\n> open box\nYou open the box."
                        if m == "success" else
                        "You are in a room.\nYour task is to: put the apple in the box.\n> close box\nYou close the box.")
                t = {"id": f"w{w}_{c}_{m[0]}", "world_seed": w, "condition": c, "item_set": m, "pair_id": f"w{w}_{c}",
                     "game_id": f"g{w}", "type": ("close", "open")[w % 2], "history_text": hist,
                     "task_line": "Your task is to: put the apple in the box.",
                     "swapped_task_line": "Your task is to: put the pear in the box.",
                     "statement": "Known state: The box is open. The bin is closed." if c == "stated" else None,
                     "receptacles": {"H": "box", "K": "bin", "M": "case", "L": "table"},
                     "action": "insert apple into box", "carried_object": "apple"}
                t["item_hash"] = hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()
                out.append(t)
    return out


# ----------------------------------------------------------------------------- CLI


def _gate_path(root: Path, model: str) -> Path:
    return root / "gates" / f"{model}.json"


def cmd_score(a) -> int:
    from wf.research import x1
    from wf.research.sb import models as MD

    root = Path(a.root)
    C.require_frozen(FROZEN_STUDIES)
    g = C.git_state()
    mock = C_is_mock()
    if not mock and not g["clean"]:
        raise SystemExit("uncommitted changes: refused")
    if not C.predictions_ok(STUDY):
        raise SystemExit("predictions file does not match its hash: refused")
    practice = load_items(root, "practice")
    if a.stage == "smoke":
        keep = sorted({t["world_seed"] for t in practice})[: max(1, a.limit)]
        items = [t for t in practice if t["world_seed"] in keep]
        units_of = practice_units
    elif a.stage == "practice":
        items, units_of = practice, practice_units
    else:
        gate = json.loads(_gate_path(root, a.model).read_text()) if _gate_path(root, a.model).exists() else {}
        if not gate.get("evaluate") or gate.get("commit") != g["commit"]:
            raise SystemExit(f"{a.model}: practice gate absent, failed or for another commit: nothing scored")
        items, units_of = select_eval(load_items(root, "eval"), a.eval_worlds), eval_units
    d = root / a.stage / a.model
    d.mkdir(parents=True, exist_ok=True)
    meta = {"study": STUDY, "stage": a.stage, "model": a.model, "commit": g["commit"], "tag": g["tag"],
            "eval_worlds": a.eval_worlds, "gpu": x1._gpu(), "env": x1._env(), "synthetic": mock,
            "slurm_job_id": __import__("os").environ.get("SLURM_JOB_ID"),
            "items_sha256": json.loads((root / "gates" / "items.json").read_text())["items_sha256"]}
    mp = d / "run_meta.json"
    meta["jobs"] = [{"job": meta.get("slurm_job_id"), "gpu": meta["gpu"]}]
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "stage", "eval_worlds", "items_sha256"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{d}: resumed with a different {k}")
        meta["jobs"] = old.get("jobs", []) + [{"job": meta.get("slurm_job_id"), "gpu": meta["gpu"]}]
    C.write_atomic(mp, meta)
    if (d / "DONE.json").exists():
        print(f"{d}: complete", flush=True)
    else:
        t_load = time.time()
        sc, spec, score, checks = real_scorer(a.model)
        try:
            if not getattr(sc, "mock", False):
                if not MD.gpu_ok(a.model, meta["gpu"]):
                    raise SystemExit(f"{a.model} scores on {MD.GPUS[a.model]} only; this is {meta['gpu']}")
                checks["tokens"] = token_checks(sc, spec, a.model, items, units_of)
                C.write_atomic(d / "checks.json", checks)
                if not checks["tokens"]["ok"]:
                    raise SystemExit(f"{a.model}: pre-scoring checks failed")
            res = score_loop(items, units_of, d, score, a.model, fold=spec.system == "fold", stop_epoch=a.stop_epoch)
        finally:
            sc.close()
        C.append_jsonl(d / "timing.jsonl", [{"load_and_checks_s": None, "wall_s": time.time() - t_load, **res,
                                             "gpu": meta["gpu"]}])
        if not res["complete"]:
            print(f"{a.model} {a.stage}: partial ({res['n_missing']} units left)", flush=True)
            return 3
        C.write_atomic(d / "DONE.json", {"stage": a.stage, "model": a.model, "commit": g["commit"],
                                         "items": sorted({t["id"] for t in items}),
                                         "scores_sha256": C.sha256_file(d / "scores.jsonl")})
    if a.stage == "practice" and not _gate_path(root, a.model).exists():
        rows = C.read_jsonl(d / "scores.jsonl")
        gt = practice_gate(practice, rows)
        gt.update({"model": a.model, "commit": g["commit"], "synthetic": mock})
        C.write_atomic(_gate_path(root, a.model), gt)
        print(json.dumps({k: gt[k] for k in ("evaluate", "readout")}), flush=True)
    return 0


def C_is_mock() -> bool:
    from wf.util import is_mock
    return is_mock()


def smoke_readout(root: Path, models: list[str]) -> dict:
    """Contrast-blind: completeness, finiteness, answer mass and seconds per unit. No difference between lines."""
    out = {}
    for m in models:
        d = root / "smoke" / m
        rows = C.read_jsonl(d / "scores.jsonl")
        tim = C.read_jsonl(d / "timing.jsonl")
        masses = sorted(r["mass"] for r in rows)
        secs = sum(t.get("seconds", 0) for t in tim)
        out[m] = {"done": (d / "DONE.json").exists(), "n_rows": len(rows),
                  "all_finite": all(math.isfinite(r["L"]) for r in rows),
                  "median_mass": masses[len(masses) // 2] if masses else None,
                  "seconds_per_unit": secs / max(1, sum(t.get("n_scored", 0) for t in tim))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fu.sbmech")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", required=True)
    p.add_argument("--sb-root", required=True)
    s = sub.add_parser("score")
    s.add_argument("--root", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--stage", required=True, choices=("smoke", "practice", "eval"))
    s.add_argument("--limit", type=int, default=2)
    s.add_argument("--eval-worlds", type=int, default=EVAL_WORLDS_DEFAULT)
    s.add_argument("--stop-epoch", type=float, default=None)
    an = sub.add_parser("analyse")
    an.add_argument("--root", required=True)
    an.add_argument("--models", default=",".join(MODELS_DEFAULT))
    an.add_argument("--out", default="")
    sr = sub.add_parser("smoke-readout")
    sr.add_argument("--root", required=True)
    sr.add_argument("--models", default=",".join(MODELS_DEFAULT))
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(json.dumps(prepare(Path(a.root), Path(a.sb_root)), indent=1))
        return 0
    if a.cmd == "score":
        return cmd_score(a)
    if a.cmd == "analyse":
        root = Path(a.root)
        analyse(root, a.models.split(","), Path(a.out) if a.out else root / "analysis")
        return 0
    if a.cmd == "smoke-readout":
        root = Path(a.root)
        r = smoke_readout(root, a.models.split(","))
        C.write_atomic(root / "gates" / "smoke_readout.json", r)
        print(json.dumps(r, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
