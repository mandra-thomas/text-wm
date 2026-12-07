"""X2 analysis (notes/research/x2_design.md, revised after review X2): X1's analysis (wf.research.x1.analyse) per
environment, then the cross-environment outcome.

Populations (review X2, B2 and B4):
  primary in both environments: the success twin against the mention-matched failure (`vs_mention_matched_failure`),
    where H and X are named in both histories; C1 is read on the mention-matched failures, C2 (dAUC primary, D
    secondary, the within-pair margin) on the twin against it;
  ALFWorld enters the cross-environment reading through its pre-specified put-form stratum (task lines starting
    "put"); the full ALFWorld set is reported beside it, descriptive, with its first-token readouts;
  descriptive secondary in both: the twin against the original failure, with the unseen-receptacle caveat (in
    TextWorld most original failures name a receptacle never shown).

Model sets: competence and completeness are computed on the primary population (twin against mention-matched failure,
neutral line); the primary set per readout is the models passing in BOTH environments; the C2 summary is taken over
the models below the AUC ceiling (swapped-line AUC < 0.98) in BOTH environments (review B5).

Per-environment reading: one x1.analyse() call per environment with both readouts R1 and R2 and the cross-environment
sets, so Holm is X1's 12-test family {C1, C2, margin} x {R1, R2} for the mention-matched comparison. Cross-environment
claim: carried by R2 (yes/no), the only readout of the same form in both (review S3); R1's outcome is descriptive.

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
CEILING_LABELS = ("C2 at AUC ceiling", "all models at AUC ceiling")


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
    return [t for t in items if t.get("put_form")]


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


def _strip_ambiguous(a: dict) -> dict:
    """Drop X1 outputs that do not apply in X2: the hands-full reason count uses ALFWorld's parser (meaningless on
    TextWorld text), and the 'failure mentions X' stratum is reported as counts only (review S5)."""
    a.pop("mention_matched_reasons", None)
    for fmt in ("chat", "tx"):
        for node in a.get(fmt, {}).values():
            node.get("strata", {}).pop("failure_mentions_goal_object", None)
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
    envs = {"textworld": (tw_items, tw_chat), "alfworld_put_form": (alf_put, alf_chat)}
    comp = {e: competence_mm(it, ch) for e, (it, ch) in envs.items()}
    common = sorted(set(tw_chat) & set(alf_chat))

    def ok(e, m, rd):
        c = comp[e].get(m, {})
        return bool(c.get(rd, {}).get("pass")) and c["completeness"]["complete"]

    primary = {rd: [m for m in common if ok("textworld", m, rd) and ok("alfworld_put_form", m, rd)] for rd in READOUTS}
    diag = {e: x1.analyse(it, ch, {}, b=b, chat_readouts=READOUTS, primary_override=primary)
            for e, (it, ch) in envs.items()}

    def below(e, m, rd):
        c = diag[e]["chat"].get(m, {}).get("cells", {}).get(CMP, {}).get(rd)
        return c is not None and c["auc_swapped"]["est"] < x1.AUC_CEILING

    c2set = {rd: [m for m in primary[rd] if below("textworld", m, rd) and below("alfworld_put_form", m, rd)]
             for rd in READOUTS}
    reading = {e: _strip_ambiguous(x1.analyse(it, ch, {}, b=b, chat_readouts=READOUTS, primary_override=primary,
                                              c2_override=c2set)) for e, (it, ch) in envs.items()}
    res = {"primary_population": CMP, "claim_readout": CLAIM_READOUT,
           "primary_set_across_environments": primary, "c2_set_below_ceiling_in_both": c2set,
           "competence_on_primary_population": comp, "per_environment_reading": reading, "outcomes": {}}
    for rd in READOUTS:
        tw_s = reading["textworld"]["summary_across_models"].get(CMP, {}).get(rd, {})
        alf_s = reading["alfworld_put_form"]["summary_across_models"].get(CMP, {}).get(rd, {})
        res["outcomes"][rd] = {"cross_environment": outcome(tw_s, alf_s),
                               "role": "claim" if rd == CLAIM_READOUT else
                               "descriptive (R1 decides at token 2 in TextWorld, token 1 in ALFWorld)"}
    res["alfworld_full_set_descriptive"] = _strip_ambiguous(
        x1.analyse(alf_items, alf_chat, {}, b=b, chat_readouts=READOUTS + ("first", "cont"), primary_override=primary,
                   c2_override=c2set))
    res["strata_descriptive"] = {e: strata(it, ch, primary[CLAIM_READOUT], b) for e, (it, ch) in envs.items()}
    res["counts"] = {e: {"pairs_with_mention_matched_failure": len(mpairs_of(it)),
                         "failure_mentions_goal_object": sum(t.get("goal_mentions", 0) > 0 for t in it
                                                             if t["item_set"] == "failure"
                                                             and t.get("role", "intermediate") == "intermediate")}
                     for e, it in (("textworld", tw_items), ("alfworld_put_form", alf_put), ("alfworld_full", alf_items))}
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
