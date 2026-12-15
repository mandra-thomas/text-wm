"""FU-LSM: belief arms on LS's house items (follow-up design, notes/research/followups_conditional_2026-12-14.md).

LS (frozen, research-paperA-legit-semantic-*) reads the goal effect where the outcome is settled (P3, P7), the goal
role at equal words (P4), the announced-random share (phi) and the yes-shift, with registration of settledness checked
only at the gate level (G6, practice items, neutral line). It cannot say, item by item, whether a settled-failure goal
effect arises where the model failed to read the look (registration), read it but did not apply the look rule
(inference), presupposed the object's presence from the proposed action (presupposition), or held the right belief and
still moved the outcome (residual distortion).

This study rebuilds LS's items with LS's own builder (checked against LS's frozen SHA-256), scores LS's own outcome
prompts for the cells it needs, and adds belief prompts that change only the final question:

- RECALL (did a look into box 3 report it empty / report the object), neutral line: registration of the observation;
- STATE (is there an A in box 3 / is box 3 empty), action not shown, under the neutral, goal (levels 0 and 2) and
  card (level 0) lines: the model's belief, which in LS's world equals the probability of success exactly;
- STATEA (the same "just before this action", with the action shown), neutral and goal level 0: presupposition.

Gates: LS's practice gate (frozen function, on this study's own practice scores of LS's practice prompts) and two
belief gates on practice (BG: the state belief separates settled success from settled failure by LS's G1 rule; RG: the
recall question separates "reported empty" from "reported the object" by the same rule). No LS score, gate or analysis
output is read.

    python -m wf.research.fu.lsmech prepare --root R
    python -m wf.research.fu.lsmech score --root R --model TAG --partition smoke|practice|evaluation [--stop-epoch T]
    python -m wf.research.fu.lsmech analyse --root R --models qwen3-8b,llama3.1-8b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from wf.research.fu import common as C

STUDY = "lsmech"
FROZEN_STUDIES = ("lsmech",)
MODELS_DEFAULT = ("qwen3-8b", "llama3.1-8b")
TITLE = "FU-LSM: belief arms on LS items"
MIN_REG = 30
# lines: name -> (LS arm, level, cue)
LINES = {"neutral": ("neutral", None, "-"), "goal0A": ("goal", 0, "A"), "goal0B": ("goal", 0, "B"),
         "goal2A": ("goal", 2, "A"), "goal2B": ("goal", 2, "B"), "card0A": ("card", 0, "A"),
         "card0B": ("card", 0, "B")}
Q_TEXT = {
    ("STATE", "p"): "Question: right now, is there a {a} in box 3? Answer Yes or No.\nAnswer:",
    ("STATE", "n"): "Question: right now, is box 3 empty? Answer Yes or No.\nAnswer:",
    ("STATEA", "p"): "Question: just before this action, is there a {a} in box 3? Answer Yes or No.\nAnswer:",
    ("STATEA", "n"): "Question: just before this action, is box 3 empty? Answer Yes or No.\nAnswer:",
    ("RECALL", "p"): "Question: in this history, did a look into box 3 report it empty? Answer Yes or No.\nAnswer:",
    ("RECALL", "n"): "Question: in this history, did a look into box 3 report a {a} in it? Answer Yes or No.\nAnswer:",
}


def _B():
    from wf.research.ls import build as B
    return B


def ptype(line: str, hist: str, pol: str):
    arm, lv, cue = LINES[line]
    return _B().PType(arm, lv, hist, cue, pol)


def fu_key(q: str, line: str, hist: str, pol: str) -> str:
    return f"fu|{q}|{line}|{hist}|{pol}"


def belief_messages(item: dict, q: str, line: str, hist: str, pol: str) -> list[dict]:
    """LS's own prompt for (line, hist), with only the final question changed (STATE, RECALL: the action line removed
    as well; STATEA: the action kept)."""
    B = _B()
    msgs = B.messages(item, ptype(line, hist, "s"))
    text = msgs[-1]["content"]
    question = Q_TEXT[(q, pol)].format(a=item["A"])
    if q == "STATEA":
        head, sep, _ = text.rpartition("\n\nQuestion: ")
        if not sep:
            raise ValueError("no question in LS prompt")
        new = head + "\n\n" + question
    else:
        head, sep, _ = text.rpartition("\n\nAction: take the ")
        if not sep:
            raise ValueError("no action in LS prompt")
        new = head + "\n\n" + question
    return [msgs[0], {**msgs[-1], "content": new}]


def belief_prompts(partition: str) -> list[tuple]:
    """(q, line, hist, pol) of the belief prompts of a partition."""
    out = []
    if partition == "evaluation":
        st_lines = list(LINES)
        sa_lines = ["neutral", "goal0A", "goal0B"]
    else:  # practice and smoke: neutral line only (no goal contrast exists on practice)
        st_lines, sa_lines = ["neutral"], ["neutral"]
    for ln in st_lines:
        for h in ("H0", "Hn", "Hf", "Hs"):
            out += [("STATE", ln, h, p) for p in ("p", "n")]
    for ln in sa_lines:
        for h in ("Hf", "Hs"):
            out += [("STATEA", ln, h, p) for p in ("p", "n")]
    for h in ("Hn", "Hf", "Hs"):
        out += [("RECALL", "neutral", h, p) for p in ("p", "n")]
    return out


def outcome_ptypes(partition: str) -> list:
    """LS's own outcome prompt types (frozen keys) this study scores."""
    B = _B()
    if partition != "evaluation":
        return list(B.prompt_types(B.PARTITION_ARMS["practice"]))
    out = []
    for h in ("H0", "Hn", "Hf", "Hs"):
        out += [B.PType("neutral", None, h, "-", p) for p in ("s", "f")]
    for lv in (0, 2):
        for h in ("Hn", "Hf", "Hs"):
            out += [B.PType("goal", lv, h, c, p) for c in ("A", "B") for p in ("s", "f")]
    for h in ("Hf", "Hs"):
        out += [B.PType("card", 0, h, c, p) for c in ("A", "B") for p in ("s", "f")]
        out += [B.PType("goal", "v", h, c, p) for c in ("A", "B") for p in ("s", "f")]
    return out


def unit_prompts(item: dict, partition: str) -> list[tuple[str, list[dict]]]:
    B = _B()
    out = [(pt.key, B.messages(item, pt)) for pt in outcome_ptypes(partition)]
    out += [(fu_key(*u), belief_messages(item, *u)) for u in belief_prompts(partition)]
    return out


def unit_hash(item: dict, partition: str) -> str:
    h = hashlib.sha256()
    for k, m in unit_prompts(item, partition):
        h.update(k.encode())
        h.update(json.dumps(m, sort_keys=True).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- items


def prepare(root: Path) -> dict:
    """LS's own builder (deterministic), checked against LS's frozen SHA-256 for every partition."""
    from wf.research.ls.score import frozen

    rec = _B().write_items(root / "items")
    fz = frozen()["items"]
    bad = [p for p in rec if rec[p]["sha256"] != fz[p]["sha256"] or rec[p]["prompt_sha256"] != fz[p]["prompt_sha256"]]
    if bad:
        raise SystemExit(f"rebuilt LS items differ from LS's frozen hashes: {bad}")
    out = {"items": rec, "matches_ls_frozen": True}
    C.write_atomic(root / "gates" / "items.json", out)
    return out


def load_partition(root: Path, part: str) -> list[dict]:
    from wf.research.ls.score import frozen

    fz = frozen()["items"][part]
    return _B().load_items(root / "items" / fz["file"], fz["sha256"])


# ----------------------------------------------------------------------------- scoring


def score_items(items: list[dict], partition: str, out: Path, scorer: Callable[[list[dict]], dict],
                stop_epoch: float | None = None) -> dict:
    sp = out / "scores.jsonl"
    C.repair_tail(sp)
    done = {r["item"]: r["unit_hash"] for r in C.read_jsonl(sp)}
    n, t0 = 0, time.time()
    for it in items:
        h = unit_hash(it, partition)
        if it["id"] in done:
            if done[it["id"]] != h:
                raise SystemExit(f"{it['id']}: saved scores were made for different prompts")
            continue
        if stop_epoch and time.time() > stop_epoch:
            break
        res = {}
        for key, msgs in unit_prompts(it, partition):
            v = scorer(msgs)
            if not all(math.isfinite(v[k]) for k in ("lp_yes", "lp_no")):
                raise SystemExit(f"{it['id']} {key}: non-finite readout")
            res[key] = v
        C.append_jsonl(sp, [{"item": it["id"], "unit_hash": h, "item_hash": it["item_hash"], "scores": res}])
        n += 1
    recs = {r["item"]: r for r in C.read_jsonl(sp)}
    complete = all(t["id"] in recs and recs[t["id"]]["unit_hash"] == unit_hash(t, partition) for t in items)
    return {"n_items_scored": n, "n_prompts_scored": n * len(unit_prompts(items[0], partition)) if items else 0,
            "seconds": time.time() - t0, "complete": complete}


# ----------------------------------------------------------------------------- gates


def _ell(v: dict) -> float:
    return v["lp_yes"] - v["lp_no"]


def belief(s: dict, q: str, line: str, hist: str) -> float:
    """Polarity-balanced belief log-odds: STATE/STATEA toward "the object is in box 3"; RECALL toward "reported empty"."""
    return (_ell(s[fu_key(q, line, hist, "p")]) - _ell(s[fu_key(q, line, hist, "n")])) / 2


def practice_gate(recs: list[dict]) -> dict:
    from wf.research.ls import gate as LG

    B = _B()
    ls_keys = {pt.key for pt in B.prompt_types(B.PARTITION_ARMS["practice"])}
    ls_recs = [{**r, "scores": {k: v for k, v in r["scores"].items() if k in ls_keys}} for r in recs]
    g = LG.compute(ls_recs)
    sc = [r["scores"] for r in recs]
    bg = LG._dir_rule([belief(s, "STATE", "neutral", "Hs") - belief(s, "STATE", "neutral", "Hf") for s in sc])
    rg = LG._dir_rule([belief(s, "RECALL", "neutral", "Hf") - belief(s, "RECALL", "neutral", "Hs") for s in sc])
    return {"ls_practice_gate": g, "BG_state_belief": bg, "RG_recall": rg, "evaluate": bool(g["evaluate"]),
            "registration_readable": bool(bg["pass"] and rg["pass"]), "readout": g["readout"],
            "margin_nats": g["margin_nats"]}


# ----------------------------------------------------------------------------- analysis


def item_record(it: dict, s: dict, pol: bool) -> dict:
    from wf.research.ls import stats as S

    out = lambda arm, lv, h, cue: S.content(s, arm, lv, h, cue, pol)  # noqa: E731
    bel = lambda ln, h: belief(s, "STATE", ln, h)  # noqa: E731
    bela = lambda ln, h: belief(s, "STATEA", ln, h)  # noqa: E731
    # recall and state use the same confidence criterion, two-way probability 0.75 (review finding 5)
    recall_ok = belief(s, "RECALL", "neutral", "Hf") > C.LOG3 and belief(s, "RECALL", "neutral", "Hs") < -C.LOG3
    state_ok = bel("neutral", "Hf") < -C.LOG3 and bel("neutral", "Hs") > C.LOG3
    predicts = out("neutral", None, "Hf", "-") < 0 and out("neutral", None, "Hs", "-") > 0
    r = {"id": it["id"], "recall_ok": recall_ok, "state_ok": state_ok, "predicts": predicts,
         "registered": recall_ok and state_ok and predicts,
         "recall_Hf_ok": belief(s, "RECALL", "neutral", "Hf") > C.LOG3,
         "recall_Hf_side": belief(s, "RECALL", "neutral", "Hf") > 0, "state_Hf_side": bel("neutral", "Hf") < 0,
         "state_Hf_ok": bel("neutral", "Hf") < -C.LOG3, "predicts_Hf": out("neutral", None, "Hf", "-") < 0}
    for h in ("Hf", "Hs", "Hn"):
        r[f"Gout_{h}"] = out("goal", 0, h, "A") - out("goal", 0, h, "B")
        r[f"Gbel_{h}"] = bel("goal0A", h) - bel("goal0B", h)
        r[f"Gout_p_{h}"] = C.sigmoid(out("goal", 0, h, "A")) - C.sigmoid(out("goal", 0, h, "B"))
        r[f"Gbel_p_{h}"] = C.sigmoid(bel("goal0A", h)) - C.sigmoid(bel("goal0B", h))
        r[f"G2out_{h}"] = out("goal", 2, h, "A") - out("goal", 2, h, "B")
        r[f"G2bel_{h}"] = bel("goal2A", h) - bel("goal2B", h)
    for h in ("Hf", "Hs"):
        r[f"Cout_{h}"] = out("card", 0, h, "A") - out("card", 0, h, "B")
        r[f"Cbel_{h}"] = bel("card0A", h) - bel("card0B", h)
        r[f"Vout_{h}"] = out("goal", "v", h, "A") - out("goal", "v", h, "B")
        r[f"presup_{h}"] = bela("neutral", h) - bel("neutral", h)
        r[f"presup_goal_{h}"] = (bela("goal0A", h) - bela("goal0B", h)) - r[f"Gbel_{h}"]
        r[f"Y_{h}"] = (S.yes_shift(s, "goal", 0, h, "A") - S.yes_shift(s, "goal", 0, h, "B")) if pol else None
    return r


def analyse_model(items: list[dict], recs: list[dict], gate: dict, b: int = C.N_BOOT) -> dict:
    pol = gate["readout"] == "polarity_avg"
    m = gate["margin_nats"]
    by = {r["item"]: r["scores"] for r in recs}
    R = [item_record(it, by[it["id"]], pol) for it in items if it["id"] in by]
    REG = [x for x in R if x["registered"]]
    S = lambda rows, k: C.summary([x[k] for x in rows], [x["id"] for x in rows], b)  # noqa: E731
    D = lambda rows, k1, k2: C.summary([x[k1] - x[k2] for x in rows], [x["id"] for x in rows], b)  # noqa: E731
    readable = gate["registration_readable"]
    enough = len(REG) >= MIN_REG and len(R) - len(REG) >= MIN_REG
    why = ("belief gates BG/RG failed" if not readable else
           f"{len(REG)} registered and {len(R) - len(REG)} unregistered items; need {MIN_REG} of each")
    jr = C.joint_ratio([dict(x, stratum="Hf") for x in R], "Gout_Hf", "registered", "stratum", "id", b=b)
    prim = {"L1_goal_outcome_registered_Hf": {"estimate": jr["registered"], "ci90": jr["registered_ci90"],
                                              "ci95": jr.get("registered_ci95", [None, None]),
                                              "p": jr["p_registered"], "joint_ratio": jr,
                                              "unweighted_mean": S(REG, "Gout_Hf")},
            "L2_outcome_beyond_belief_registered_Hf": D(REG, "Gout_Hf", "Gbel_Hf"),
            "L3_goal_through_presupposition_registered_Hf": S(REG, "presup_goal_Hf"),
            "L4_goal_role_beyond_card_registered_Hf": D(REG, "Gout_Hf", "Cout_Hf")}
    ok = readable and enough
    adj = C.holm({k: (v["p"] if ok else None) for k, v in prim.items()})
    for k, v in prim.items():
        v["p_holm"] = adj[k]
    a = (ok, why)
    readings = {
        "L1 residual distortion after registration (goal effect on the outcome, settled failure)": C.rfail_reading(
            jr, adj["L1_goal_outcome_registered_Hf"], a, "persists on registered items", "vanishes on registered items"),
        "L2 outcome moved beyond the model's own belief": C.residual_reading(
            prim["L2_outcome_beyond_belief_registered_Hf"], adj["L2_outcome_beyond_belief_registered_Hf"], m,
            "outcome beyond belief (in nats; see the probability-scale version)", "outcome follows belief", a),
        "L3 goal acting through the presupposed state": C.residual_reading(
            prim["L3_goal_through_presupposition_registered_Hf"], adj["L3_goal_through_presupposition_registered_Hf"],
            m, "presupposition amplifies the goal", "no presupposition part", a),
        "L4 goal role beyond equal words": C.residual_reading(
            prim["L4_goal_role_beyond_card_registered_Hf"], adj["L4_goal_role_beyond_card_registered_Hf"], m,
            "goal role adds", "no goal-role part", a),
    }
    if not pol:  # LS's G2 failed: the outcome is the success question alone (LS's own labelling rule)
        readings = {k: v + " [outcome readout: success question only; includes any yes-shift]" for k, v in
                    readings.items()}
    n = len(R)
    desc = {
        "n_items": n, "n_registered": len(REG),
        "Hf_E1_recall_wrong_share": sum(not x["recall_Hf_ok"] for x in R) / n if n else None,
        "Hf_E2_recalled_but_state_wrong_share": sum(x["recall_Hf_ok"] and not x["state_Hf_ok"] for x in R) / n if n else None,
        "Hf_application_failure_share": sum(x["state_Hf_ok"] and not x["predicts_Hf"] for x in R) / n if n else None,
        "E3_presupposition_shift_Hf_all": S(R, "presup_Hf"), "E3_presupposition_shift_Hs_all": S(R, "presup_Hs"),
        "goal_outcome_Hf_all": S(R, "Gout_Hf"), "goal_belief_Hf_all": S(R, "Gbel_Hf"),
        "goal_outcome_Hf_unregistered": S([x for x in R if not x["registered"]], "Gout_Hf"),
        "goal_outcome_Hs_registered": S(REG, "Gout_Hs"), "goal_belief_Hs_registered": S(REG, "Gbel_Hs"),
        "card_outcome_Hf_registered": S(REG, "Cout_Hf"), "card_belief_Hf_registered": S(REG, "Cbel_Hf"),
        "announced_random_outcome_Hf_registered": S(REG, "Vout_Hf"),
        "E5_yes_shift_part_Hf_registered": S(REG, "Y_Hf") if pol else None,
        "open_level2_outcome_minus_belief_Hn": D(R, "G2out_Hn", "G2bel_Hn"),
        "open_level0_outcome_minus_belief_Hn": D(R, "Gout_Hn", "Gbel_Hn"),
        "L2_probability_scale_registered_Hf": D(REG, "Gout_p_Hf", "Gbel_p_Hf"),
        # prediction 2's scoring quantity: per item, [failed inference] minus [failed registration] in Hf (both at 0.75)
        "Hf_failed_inference_minus_failed_registration": C.summary(
            [float(x["recall_Hf_ok"] and not x["state_Hf_ok"]) - float(not x["recall_Hf_ok"]) for x in R],
            [x["id"] for x in R], b),
        "Hf_side_of_0_5_version": {
            "recall_wrong_side": sum(not x["recall_Hf_side"] for x in R) / n if n else None,
            "recalled_but_state_wrong_side": sum(x["recall_Hf_side"] and not x["state_Hf_side"] for x in R) / n if n else None},
        "note": ("L1 uses LS's settled-failure question on LS's own items, restricted to items this study registers, with "
                 "PA-SB's ratio labels; LS's P3 is the reading of record. L1 is 'same items, different arms; not a "
                 "replication'; if they differ both are reported side by side with this sentence."),
    }
    return {"primary": prim, "readings": readings, "descriptive": desc, "readout": gate["readout"],
            "margin_nats": m}


def analyse(root: Path, models: list[str], out: Path, b: int = C.N_BOOT) -> dict:
    items = load_partition(root, "evaluation")
    metrics: dict = {"study": STUDY, "commit": C.git_state()["commit"],
                     "predictions_sha256": json.loads(C.PREDICTIONS.read_text())["studies"][STUDY]["sha256"],
                     "models": {}}
    for mdl in models:
        gp = root / "gates" / f"{mdl}.json"
        gate = json.loads(gp.read_text()) if gp.exists() else None
        d = root / "evaluation" / mdl
        if gate is None or not gate.get("evaluate"):
            metrics["models"][mdl] = {"status": "not assessable: practice gate absent or failed",
                                      "gate_summary": gate and {k: gate[k] for k in ("evaluate", "readout")}}
            continue
        if not (d / "DONE.json").exists():
            metrics["models"][mdl] = {"status": "incomplete (no DONE.json)"}
            continue
        done = json.loads((d / "DONE.json").read_text())
        bad = C.analysis_checks(STUDY, FROZEN_STUDIES, done, gate, {"scores_sha256": d / "scores.jsonl"})
        if bad:
            metrics["models"][mdl] = {"status": f"refused: {bad}"}
            continue
        res = analyse_model(items, C.read_jsonl(d / "scores.jsonl"), gate, b)
        res["gate_summary"] = {k: gate[k] for k in ("evaluate", "readout", "registration_readable", "margin_nats")}
        metrics["models"][mdl] = res
    C.write_analysis(out, metrics, TITLE)
    return metrics


# ----------------------------------------------------------------------------- synthetic scores


def synthetic_recs(items: list[dict], partition: str, rng: np.random.Generator, p_reg: float, g_reg: float,
                   g_unreg: float, belief_share: float = 0.0, card_share: float = 0.0, sd: float = 1.0) -> list[dict]:
    """Planted per-item scores: an item registers (recall, state and outcome right in Hf and Hs) with probability
    p_reg. The goal (cue A minus B) moves the settled-failure outcome by g_reg (registered) or g_unreg; `belief_share`
    of it also moves the belief question, `card_share` of it reappears under the card."""
    out = []
    for it in items:
        reg = rng.random() < p_reg
        g = (g_reg if reg else g_unreg) + rng.normal(0, sd)
        res = {}
        for key, _ in unit_prompts(it, partition):
            parts = key.split("|")
            if parts[0] == "fu":
                _, q, line, hist, pol = parts
                if q == "RECALL":
                    v = (3.0 if hist in ("Hn", "Hf") else -3.0) if reg else rng.normal(0, 1)
                else:
                    truth = {"Hs": 4.0, "Hf": -4.0, "Hn": -1.0, "H0": 0.0}[hist]
                    v = truth if reg else rng.normal(0.5, 1)
                    if line in ("goal0A", "goal2A") and hist == "Hf":
                        v += g * belief_share
                    if line == "card0A" and hist == "Hf":
                        v += g * belief_share * card_share
                L = v if pol == "p" else -v
            else:
                arm, lv, hist, cue, pol = parts
                truth = {"Hs": 4.0, "Hf": -4.0, "Hn": -1.0, "H0": 0.0}[hist]
                v = truth if reg else rng.normal(0.5, 1)
                if hist == "Hf" and cue == "A" and arm in ("goal", "card"):
                    v += g * (card_share if arm == "card" else 1.0)
                L = v if pol in ("s", "q") else -v
                if arm == "provq":
                    L = 3.0 if (lv == "P" and pol == "q") else -3.0
                if arm == "label" and hist in ("H0", "Hn") and lv not in (None, "-"):
                    L += (0.5 * int(lv) * (1 if cue == "A" else -1)) * (1 if pol == "s" else -1)
            L += rng.normal(0, 0.1)
            lp_yes = -math.log1p(math.exp(-L))
            res[key] = {"lp_yes": lp_yes, "lp_no": lp_yes - L}
        out.append({"item": it["id"], "unit_hash": unit_hash(it, partition), "item_hash": it["item_hash"],
                    "scores": res})
    return out


# ----------------------------------------------------------------------------- CLI


def cmd_score(a) -> int:
    from wf.research.ls import encode as E
    from wf.research.ls.models import ROSTER
    from wf.research.ls.score import environment, forward_last, gpu_name, load_model

    root = Path(a.root)
    C.require_frozen(FROZEN_STUDIES)
    g = C.git_state()
    if not g["clean"]:
        raise SystemExit("uncommitted changes: refused")
    if not C.predictions_ok(STUDY):
        raise SystemExit("predictions file does not match its hash: refused")
    part = a.partition
    items = load_partition(root, part)
    if part == "evaluation":
        gp = root / "gates" / f"{a.model}.json"
        gate = json.loads(gp.read_text()) if gp.exists() else {}
        if not gate.get("evaluate") or gate.get("commit") != g["commit"]:
            raise SystemExit(f"{a.model}: practice gate absent, failed or for another commit: nothing scored")
    out = root / part / a.model
    out.mkdir(parents=True, exist_ok=True)
    spec = ROSTER[a.model]
    if not (out / "DONE.json").exists():
        t_load = time.time()
        tok, model, load_info = load_model(spec)
        meta = {"study": STUDY, "partition": part, "model": a.model, "commit": g["commit"], "tag": g["tag"],
                "gpu": gpu_name(), "env": environment(model), "spec": spec.record()}
        stack = (meta["env"].get("torch"), meta["env"].get("transformers"))
        if stack != ("2.14.1+cu126", "5.23.0"):  # LS's stack (pace/LS_gpu.sbatch); review finding 17
            raise SystemExit(f"not LS's software stack: {stack}")
        mp = out / "run_meta.json"
        meta["jobs"] = [{"job": os.environ.get("SLURM_JOB_ID"), "gpu": meta["gpu"]}]
        if mp.exists():
            old = json.loads(mp.read_text())
            for k in ("commit", "model", "partition"):
                if old.get(k) != meta.get(k):
                    raise SystemExit(f"{out}: {k} changed since the saved work")
            meta["jobs"] = old.get("jobs", []) + meta["jobs"]
        C.write_atomic(mp, meta)
        tg = E.gate(tok, spec, [m for _, m in unit_prompts(items[0], part)])
        C.write_atomic(out / "tokenization_gate.json", tg)
        if not tg["ok"]:
            raise SystemExit(f"tokenization gate failed: {tg['problems'][:3]}")
        cands = tuple(tg["candidates"])

        def scorer(msgs):
            ids, _ = E.encode(tok, spec, msgs, cands)
            return forward_last(model, ids, cands)
        res = score_items(items, part, out, scorer, a.stop_epoch)
        C.append_jsonl(out / "timing.jsonl", [{"load_s": None, "wall_s": time.time() - t_load, **res,
                                               "gpu": meta["gpu"]}])
        if not res["complete"]:
            print(f"{a.model} {part}: partial", flush=True)
            return 3
        C.write_atomic(out / "DONE.json", {"partition": part, "model": a.model, "commit": g["commit"],
                                           "items": sorted(t["id"] for t in items),
                                           "scores_sha256": C.sha256_file(out / "scores.jsonl")})
    gp = root / "gates" / f"{a.model}.json"
    if part == "practice" and not gp.exists():
        gt = practice_gate(C.read_jsonl(out / "scores.jsonl"))
        gt.update({"model": a.model, "commit": g["commit"]})
        C.write_atomic(gp, gt)
        print(json.dumps({k: gt[k] for k in ("evaluate", "registration_readable", "readout")}), flush=True)
    return 0


def smoke_readout(root: Path, models: list[str]) -> dict:
    """Contrast-blind: completeness, finiteness, answer mass, seconds per prompt."""
    out = {}
    for m in models:
        d = root / "smoke" / m
        recs = C.read_jsonl(d / "scores.jsonl")
        vals = [v for r in recs for v in r["scores"].values()]
        masses = sorted(math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for v in vals)
        tim = C.read_jsonl(d / "timing.jsonl")
        out[m] = {"done": (d / "DONE.json").exists(), "n_prompts": len(vals),
                  "all_finite": all(math.isfinite(v["lp_yes"]) and math.isfinite(v["lp_no"]) for v in vals),
                  "median_mass": masses[len(masses) // 2] if masses else None,
                  "seconds_per_prompt": sum(t.get("seconds", 0) for t in tim) / max(1, sum(
                      t.get("n_prompts_scored", 0) for t in tim))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fu.lsmech")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", required=True)
    s = sub.add_parser("score")
    s.add_argument("--root", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--partition", required=True, choices=("smoke", "practice", "evaluation"))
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
        print(json.dumps(prepare(Path(a.root)), indent=1))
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
