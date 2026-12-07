"""X2 analysis (notes/research/x2_design.md, revised after review X2): X1's analysis (wf.research.x1.analyse) per
environment, then the cross-environment outcome.

Populations (review X2, B2 and B4):
  primary in both environments: the success twin against the mention-matched failure (`vs_mention_matched_failure`),
    where H and X are named in both histories; C1 is read on the mention-matched failures, C2 (dAUC primary, D
    secondary, the within-pair margin) on the twin against it;
  ALFWorld enters the cross-environment reading through its pre-specified one-object put-form stratum (task lines
    starting "put", two-object "put two X" lines excluded: the goal object's role changes partway through those
    tasks); the full ALFWorld set is reported beside it, descriptive, with its first-token readouts;
  descriptive secondary in both: the twin against the original failure, with the unseen-receptacle caveat (in
    TextWorld most original failures name a receptacle never shown).

Model sets: competence and completeness are computed on the primary population (twin against mention-matched failure,
neutral line); the primary set per readout is the models passing in BOTH environments; the C2 summary is taken over
the models below the AUC ceiling (swapped-line AUC < 0.98) in BOTH environments (review B5).

Per-environment reading: one x1.analyse() call per environment with both readouts R1 and R2 and the cross-environment
sets, so Holm is X1's 12-test family {C1, C2, margin} x {R1, R2} for the mention-matched comparison. Cross-environment
claim: carried by R2 (yes/no), the only readout of the same form in both (review S3); R1's outcome is descriptive.

Swap-mention sensitivity (fixed before any score): the swapped object is named in about two thirds of TextWorld pairs
and few ALFWorld pairs (equal within every pair). The same reading is repeated on the pairs whose swapped object is
named in none of the three histories, in both item sets, and `robustness()` decides whether an agreement in the main
reading holds there (see its docstring and x2_design.md section 6).

    python -m wf.research.x2.analysis --tw-items F --tw-sha S --alf-items F --alf-sha S --out-root DIR --out M.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research import x1

READOUTS = ("full", "yn")
CLAIM_READOUT = "yn"
CMP = "vs_mention_matched_failure"
EMPTY_BY_OTHER = "C2 set empty: models below the ceiling here are at the AUC ceiling in the other item set"
CEILING_LABELS = ("C2 at AUC ceiling", "all models at AUC ceiling", EMPTY_BY_OTHER)
ONE_OBJECT_PUT_KINDS = ("pick", "clean", "heat", "cool")  # put-form ALFWorld kinds naming one object
SENS_MIN_C1, SENS_MIN_C2 = 20, 50  # pairs per item set for the sensitivity's C1 and C2 parts
AGREEMENT = ("shift with discrimination cost in both", "shift without discrimination cost in both",
             "shift in both; C2 not readable in one environment (ceiling)", "shift in both; C2 not determined",
             "no shift in either")


def outcome(tw: dict, alf: dict) -> str:
    """Exhaustive cross-environment outcome from the two per-environment summaries of one readout (review B5, S4)."""
    if not tw or not alf or "readings" not in tw or "readings" not in alf or \
            "no competent model" in (tw["readings"]["c1"], alf["readings"]["c1"]):
        return "not determined"
    c1 = (tw["readings"]["c1"], alf["readings"]["c1"])
    c2 = (tw["readings"]["c2"], alf["readings"]["c2"])
    if c1 == ("positive", "positive"):
        if any(x in CEILING_LABELS for x in c2):
            return "shift in both; C2 not readable in one environment (ceiling)"
        if c2 == ("discrimination cost", "discrimination cost"):
            return "shift with discrimination cost in both"
        if all(x in ("no cost at this resolution", "favours successes") for x in c2):
            return "shift without discrimination cost in both"
        return "shift in both; C2 not determined"
    if all(x in ("about zero", "negative") for x in c1):
        return "no shift in either"
    if "positive" in c1 and any(x in ("about zero", "negative") for x in c1):
        return "differs between the two item sets"
    return "not determined"


def _load(root: Path, items_path: str, sha: str, env: str) -> tuple[list[dict], dict]:
    items = x1.load_items(items_path, sha)
    hashes = {t["id"]: t["item_hash"] for t in items}
    chat = {}
    d0 = root / env / "runs" / "chat"
    for d in sorted(d0.glob("*")) if d0.exists() else []:
        meta = json.loads((d / "run_meta.json").read_text())
        if meta.get("items_sha256") != sha:
            raise SystemExit(f"{d}: scored against {meta.get('items_sha256')}, not {sha}")
        rows = x1._read_jsonl(d / "scores.jsonl")
        if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
            raise SystemExit(f"{d}: stored item hashes differ from the items file")
        chat[d.name] = rows
    return items, chat


def mpairs_of(items: list[dict]) -> list[tuple[dict, dict]]:
    sc = x1.scored_items(items)
    mf = {t["pair_id"]: t for t in sc if t["item_set"] == "mfail"}
    return [(mf[t["pair_id"]], t) for t in sc if t["item_set"] == "twin" and t["pair_id"] in mf]


def competence_mm(items: list[dict], chat: dict) -> dict:
    """Competence and completeness of each model on the primary population (twin against mention-matched failure)."""
    mp = mpairs_of(items)
    out = {}
    for m, rows in chat.items():
        c = x1.competence(x1.chat_values(rows), mp)
        c["completeness"] = x1.completeness(rows, items, "chat")
        out[m] = c
    return out


def put_form_items(items: list[dict]) -> list[dict]:
    """The ALFWorld side of the cross-environment reading: put-form task lines naming one object (plain and
    state-adjective lines; "put two X in Y" excluded)."""
    return [t for t in items if t.get("put_form") and t.get("task_kind") in ONE_OBJECT_PUT_KINDS]


def swap_unmentioned(items: list[dict]) -> list[dict]:
    """Pairs whose swapped object is named in none of the three histories (equal within a pair by construction):
    their failure, twin and mention-matched failure."""
    keep = {t["id"] for t in items if t["item_set"] == "failure" and t.get("role", "intermediate") == "intermediate"
            and t.get("swap_mentioned") is False}
    return [t for t in items if (t["id"] if t["item_set"] == "failure" else t.get("pair_id")) in keep]


def task_frame(t: dict) -> str:
    k = t.get("task_kind")
    if k is None:
        return "put (TextWorld)"
    return {"pick": "plain", "clean": "state adjective", "heat": "state adjective", "cool": "state adjective",
            "two": "two objects"}.get(k, "other kind") if t.get("put_form") else "not put-form"


def _overlap(a: list, b: list) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def robustness(outcome_: str, main: dict, sens: dict, n_sens: dict) -> dict:
    """Is an agreement in the main reading robust to the swap-mention gap? Fixed before any score.

    `main` and `sens` map item set -> the summary of one readout (main reading, and the same reading on the pairs whose
    swapped object is named in none of the three histories); `n_sens` maps item set -> pairs in the sensitivity set.
    Applies only to the agreement outcomes. In each item set, on C1 (standardized goal effect on the mention-matched
    failures, mean over the primary set):
      shift outcomes: the sensitivity's 95% lower bound is above 0 and its 95% interval overlaps the main reading's
        95% interval (confirming check N4);
      "no shift in either": the sensitivity 95% interval overlaps the main one and its lower end is not above the C1
        margin (+0.10), i.e. the sensitivity does not show a shift.
    C2 (change in AUC over the C2 set), only when the main outcome determines C2 (with or without cost) and both item
    sets have at least SENS_MIN_C2 sensitivity pairs: in each item set the 95% intervals overlap and, for "with
    discrimination cost", the sensitivity estimate has the main estimate's sign.
    Fewer than SENS_MIN_C1 pairs in either item set: not readable."""
    if outcome_ not in AGREEMENT:
        return {"label": "not applicable (no agreement in the main reading)"}
    if min(n_sens.values()) < SENS_MIN_C1:
        return {"label": "sensitivity not readable (fewer than %d pairs)" % SENS_MIN_C1, "n_pairs": n_sens}
    detail, ok_c1 = {}, True
    for e in main:
        try:
            m, s_ = main[e]["all_models"]["dz_fail"], sens[e]["all_models"]["dz_fail"]
        except (KeyError, TypeError):
            return {"label": "sensitivity not readable (no estimate)", "n_pairs": n_sens}
        if outcome_ == "no shift in either":
            good = _overlap(m["ci95"], s_["ci95"]) and s_["ci95"][0] <= x1.C1_MARGIN
        else:
            good = s_["ci95"][0] > 0 and _overlap(m["ci95"], s_["ci95"])
        detail[e] = {"c1_main": [m["est"], m["ci95"]], "c1_sensitivity": [s_["est"], s_["ci95"]], "c1_holds": good}
        ok_c1 &= good
    c2_part = None
    if outcome_ in AGREEMENT[:2]:
        if min(n_sens.values()) < SENS_MIN_C2:
            c2_part = "not assessed (fewer than %d pairs)" % SENS_MIN_C2
        else:
            ok_c2 = True
            for e in main:
                m = main[e].get("below_ceiling_models", {}).get("dAUC")
                s_ = sens[e].get("below_ceiling_models", {}).get("dAUC")
                if not m or not s_:
                    c2_part = "not assessed (no C2 estimate)"; break
                good = _overlap(m["ci95"], s_["ci95"]) and (outcome_ != AGREEMENT[0] or (s_["est"] > 0) == (m["est"] > 0))
                detail[e].update({"c2_main": [m["est"], m["ci95"]], "c2_sensitivity": [s_["est"], s_["ci95"]],
                                  "c2_holds": good})
                ok_c2 &= good
            else:
                c2_part = "holds" if ok_c2 else "reversed"
    if not ok_c1:
        label = "not robust: the swap-mention sensitivity reverses C1"
    elif c2_part == "reversed":
        label = "C1 robust; C2 not robust to the swap-mention sensitivity"
    elif c2_part is None or c2_part == "holds":
        label = "robust"
    else:
        label = "C1 robust; C2 " + c2_part
    return {"label": label, "n_pairs": n_sens, "detail": detail}


def strata(items: list[dict], chat: dict, models: list[str], b: int) -> dict:
    """Descriptive strata on the primary population (review S2, S6, B4): C1 (on the mention-matched failure) and C2 by
    the original failure's history-length band, by the steps the twin adds (1 vs >= 2), by H's kind, and (ALFWorld) by
    task kind. Means over `models` with the joint bootstrap; nothing here is read as a label."""
    from wf.research.x2.alfworld_set import BANDS, band_of

    fails = {t["pair_id"]: t for t in items if t["item_set"] == "failure"}
    twins = {t["pair_id"]: t for t in items if t["item_set"] == "twin"}
    keys = {
        "history_band": lambda pid: str(BANDS[band_of(fails[pid]["history_len"])]),
        "twin_steps_added": lambda pid: "1" if len(twins[pid].get("repair_actions") or []) == 1 else ">=2",
        "receptacle_kind": lambda pid: fails[pid].get("receptacle_kind"),
        "task_kind": lambda pid: fails[pid].get("task_kind", "put (TextWorld)"),
        "task_frame": lambda pid: task_frame(fails[pid]),
    }
    mp = mpairs_of(items)
    games = sorted({t["game_id"] for _, t in mp})
    gi = {g: i for i, g in enumerate(games)}
    out = {}
    for kname, kf in keys.items():
        for lev in sorted({str(kf(t["pair_id"])) for _, t in mp}):
            sub = [(m_, t) for m_, t in mp if str(kf(t["pair_id"])) == lev]
            units = {}
            for model in models:
                vals = x1.chat_values(chat[model])
                for rd in READOUTS:
                    pr = x1.pair_rows(vals, sub, rd)
                    if len(pr) >= 10:
                        units[(model, rd)] = x1.Pairs(pr, gi)
            cell = {"n_pairs": len(sub)}
            if units:
                res = x1.joint_bootstrap(units, len(games), b=b)
                for rd in READOUTS:
                    cs = [res[(m, rd)] for m in models if (m, rd) in res]
                    if cs:
                        blk = x1._mean_block(cs)
                        cell[rd] = {q: {"est": blk[q]["est"], "ci95": blk[q]["ci95"]}
                                    for q in ("dz_fail", "nats_fail", "dAUC", "D", "pair_margin_change_dz",
                                              "auc_swapped")}
            out.setdefault(kname, {})[lev] = cell
    return out


def _strip_ambiguous(a: dict, comp_primary: dict | None = None) -> dict:
    """Make X1's output say what X2 means (review X2 S5 and minor; confirming check N5):
    - drop the hands-full reason count (ALFWorld's parser; meaningless on TextWorld text) and the 'failure mentions X'
      stratum (counts only in X2);
    - replace X1's `primary_family` text, which names the twin against the original failure, with X2's;
    - mark the summary of the twin against the original failure as a descriptive secondary (X1 calls its Holm family
      'primary'), and the mention-matched summary as X2's primary;
    - replace X1's per-model competence (computed on the original-failure population) with the competence on X2's
      primary population, keeping X1's under an explicit descriptive name;
    - drop X1's 0.75 competence sensitivity (its model set is per item set and on the original failures); X2's is
      computed across item sets in run()."""
    a.pop("mention_matched_reasons", None)
    a.pop("summary_sensitivity_competence_0.75", None)
    a["primary_family"] = ("X2: summary across the cross-item-set primary set, success twin against mention-matched "
                           "failure: {C1 on the mention-matched failures, C2 (AUC change and D over the C2 set below "
                           "the AUC ceiling in both item sets), C2 within-pair margin} x {R1 full, R2 yes/no}; "
                           "superiority and equivalence Holm-adjusted separately. The twin against the original "
                           "failure is descriptive secondary.")
    sm = a.get("summary_across_models", {})
    for rd, blk in sm.get("vs_failure", {}).items():
        blk["role"] = "descriptive secondary (X2): twin against original failure; X1's 'primary' Holm name does not apply"
        if "readings" in blk:
            blk["readings_descriptive"] = blk.pop("readings")
    for rd, blk in sm.get(CMP, {}).items():
        blk["role"] = "X2 primary"
    for fmt in ("chat", "tx"):
        for m, node in a.get(fmt, {}).items():
            node.get("strata", {}).pop("failure_mentions_goal_object", None)
            if "competence" in node:
                node["competence_on_original_failures_descriptive"] = node.pop("competence")
            if comp_primary is not None and m in comp_primary:
                node["competence_on_primary_population"] = comp_primary[m]
    return a


def completing_c1(items: list[dict], chat: dict) -> dict:
    """C1 on the completing-role failures (TextWorld; no twins), per model, descriptive."""
    import numpy as np

    comp = [t for t in items if t.get("role") == "completing"]
    out = {}
    for m, rows in chat.items():
        v = {(r["transition_id"], r["condition"]): r["L"] for r in rows}
        for rd, arms in (("full", ("aligned", "swapped")), ("yn", ("yn_aligned", "yn_swapped"))):
            d = np.array([v[(t["id"], arms[0])] - v[(t["id"], arms[1])] for t in comp
                          if (t["id"], arms[0]) in v and (t["id"], arms[1]) in v])
            out.setdefault(m, {})[rd] = {"n": int(len(d)), "dz": float(d.mean() / d.std(ddof=1)) if len(d) > 2 else None,
                                         "mean_nats": float(d.mean()) if len(d) else None}
    return out


def run(tw_items, tw_chat, alf_items, alf_chat, b: int = x1.B) -> dict:
    alf_put = put_form_items(alf_items)
    envs = {"textworld": (tw_items, tw_chat), "alfworld_one_object_put_form": (alf_put, alf_chat)}
    comp = {e: competence_mm(it, ch) for e, (it, ch) in envs.items()}
    common = sorted(set(tw_chat) & set(alf_chat))

    def ok(e, m, rd):
        c = comp[e].get(m, {})
        return bool(c.get(rd, {}).get("pass")) and c["completeness"]["complete"]

    primary = {rd: [m for m in common if ok("textworld", m, rd) and ok("alfworld_one_object_put_form", m, rd)] for rd in READOUTS}
    diag = {e: x1.analyse(it, ch, {}, b=b, chat_readouts=READOUTS, primary_override=primary)
            for e, (it, ch) in envs.items()}

    def below(e, m, rd):
        c = diag[e]["chat"].get(m, {}).get("cells", {}).get(CMP, {}).get(rd)
        return c is not None and c["auc_swapped"]["est"] < x1.AUC_CEILING

    c2set = {rd: [m for m in primary[rd] if below("textworld", m, rd) and below("alfworld_one_object_put_form", m, rd)]
             for rd in READOUTS}
    reading = {e: _strip_ambiguous(x1.analyse(it, ch, {}, b=b, chat_readouts=READOUTS, primary_override=primary,
                                              c2_override=c2set), comp[e]) for e, (it, ch) in envs.items()}
    # N5: an empty C2 set caused by the other item set's ceiling is not "all models at AUC ceiling" here
    other = {"textworld": "alfworld_one_object_put_form", "alfworld_one_object_put_form": "textworld"}
    excluded = {}
    for e in envs:
        for rd in READOUTS:
            here_below = [m for m in primary[rd] if below(e, m, rd)]
            excluded.setdefault(e, {})[rd] = [m for m in here_below if m not in c2set[rd]]
            blk = reading[e]["summary_across_models"].get(CMP, {}).get(rd, {})
            if primary[rd] and not c2set[rd] and here_below and "readings" in blk:
                blk["readings"]["c2"] = EMPTY_BY_OTHER

    # N5: the 0.75 competence sensitivity, on the primary population, across item sets (descriptive)
    def ok75(e, m, rd):
        c = comp[e].get(m, {})
        return bool(c.get(rd, {}).get("pass_sensitivity_0.75")) and c["completeness"]["complete"]

    p75 = {rd: [m for m in primary[rd] if ok75("textworld", m, rd) and ok75("alfworld_one_object_put_form", m, rd)]
           for rd in READOUTS}
    c75 = {rd: [m for m in c2set[rd] if m in p75[rd]] for rd in READOUTS}
    r75 = {e: x1.analyse(it, ch, {}, b=b, chat_readouts=READOUTS, primary_override=p75, c2_override=c75)
           for e, (it, ch) in envs.items()}
    sens75 = {"primary_set": p75, "c2_set": c75, "outcomes": {}}
    for rd in READOUTS:
        ss = {e: r75[e]["summary_across_models"].get(CMP, {}).get(rd, {}) for e in envs}
        sens75["outcomes"][rd] = {"cross_environment": outcome(ss["textworld"], ss["alfworld_one_object_put_form"]),
                                  "readings": {e: ss[e].get("readings") for e in envs}}
    res = {"primary_population": CMP, "claim_readout": CLAIM_READOUT,
           "primary_set_across_environments": primary, "c2_set_below_ceiling_in_both": c2set,
           "competence_on_primary_population": comp, "per_environment_reading": reading, "outcomes": {},
           "c2_models_excluded_by_other_item_sets_ceiling": excluded,
           "competence_0.75_sensitivity_descriptive": sens75}
    for rd in READOUTS:
        tw_s = reading["textworld"]["summary_across_models"].get(CMP, {}).get(rd, {})
        alf_s = reading["alfworld_one_object_put_form"]["summary_across_models"].get(CMP, {}).get(rd, {})
        res["outcomes"][rd] = {"cross_environment": outcome(tw_s, alf_s),
                               "role": "claim" if rd == CLAIM_READOUT else
                               "descriptive (R1 decides at token 2 in TextWorld, token 1 in ALFWorld)"}
    sens_items = {e: swap_unmentioned(it) for e, (it, _) in envs.items()}
    sens = {e: _strip_ambiguous(x1.analyse(sens_items[e], envs[e][1], {}, b=b, chat_readouts=READOUTS,
                                           primary_override=primary, c2_override=c2set), comp[e]) for e in envs}
    n_sens = {e: len(mpairs_of(sens_items[e])) for e in envs}
    res["swap_mention_sensitivity"] = {"population": "pairs whose swapped object is named in none of the three histories",
                                       "n_pairs": n_sens, "per_environment_reading": sens, "robustness": {}}
    for rd in READOUTS:
        main_s = {e: reading[e]["summary_across_models"].get(CMP, {}).get(rd, {}) for e in envs}
        sens_s = {e: sens[e]["summary_across_models"].get(CMP, {}).get(rd, {}) for e in envs}
        res["swap_mention_sensitivity"]["robustness"][rd] = robustness(
            res["outcomes"][rd]["cross_environment"], main_s, sens_s, n_sens)
    res["alfworld_full_set_descriptive"] = _strip_ambiguous(
        x1.analyse(alf_items, alf_chat, {}, b=b, chat_readouts=READOUTS + ("first", "cont"), primary_override=primary,
                   c2_override=c2set), competence_mm(alf_items, alf_chat))
    res["strata_descriptive"] = {e: strata(it, ch, primary[CLAIM_READOUT], b)
                                 for e, (it, ch) in {**envs, "alfworld_full": (alf_items, alf_chat)}.items()}
    res["counts"] = {e: {"pairs_with_mention_matched_failure": len(mpairs_of(it)),
                         "failure_mentions_goal_object": sum(t.get("goal_mentions", 0) > 0 for t in it
                                                             if t["item_set"] == "failure"
                                                             and t.get("role", "intermediate") == "intermediate")}
                     for e, it in (("textworld", tw_items), ("alfworld_one_object_put_form", alf_put), ("alfworld_full", alf_items))}
    res["completing_role_c1_textworld"] = completing_c1(tw_items, tw_chat)
    return res


def main(argv=None) -> int:
    from wf.util import is_mock

    ap = argparse.ArgumentParser(prog="wf.research.x2.analysis")
    ap.add_argument("--tw-items", required=True); ap.add_argument("--tw-sha", required=True)
    ap.add_argument("--alf-items", required=True); ap.add_argument("--alf-sha", required=True)
    ap.add_argument("--out-root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.out_root)
    tw_items, tw_chat = _load(root, a.tw_items, a.tw_sha, "textworld")
    alf_items, alf_chat = _load(root, a.alf_items, a.alf_sha, "alfworld")
    res = run(tw_items, tw_chat, alf_items, alf_chat)
    res.update({"workstream": "X2", "synthetic": is_mock(), "design": "notes/research/x2_design.md",
                **x1.provenance(), "seed": 20261207,
                "inputs": {"tw_items_sha256": a.tw_sha, "alf_items_sha256": a.alf_sha}})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({rd: v["cross_environment"] for rd, v in res["outcomes"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
