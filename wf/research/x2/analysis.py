"""X2 analysis (notes/research/x2_design.md): X1's analysis (wf.research.x1.analyse) run on each environment's items
and scores, with the primary model set defined across both environments, then the cross-environment outcome of
xenv_harmonized_design.md section 2, per co-primary readout (R1 full score, R2 yes/no).

    python -m wf.research.x2.analysis --tw-items F --tw-sha S --alf-items F --alf-sha S --out-root DIR --out M.json

Readouts: TextWorld has no first-token or continuation readout (both candidates start with "You"), so both
environments are analysed on R1 and R2 only; the ALFWorld set's first-token readouts are reported separately,
descriptive. The completing-role TextWorld failures (no twins) get C1 only, descriptive.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research import x1

READOUTS = ("full", "yn")


def outcome(tw: dict, alf: dict) -> str:
    """xenv_harmonized_design.md section 2, exhaustive, from the two summaries' readings for one readout."""
    if not tw or not alf or tw.get("readings", {}).get("c1") == "no competent model" or \
            alf.get("readings", {}).get("c1") == "no competent model":
        return "not determined"
    c1 = (tw["readings"]["c1"], alf["readings"]["c1"])
    c2 = (tw["readings"]["c2"], alf["readings"]["c2"])
    if c1 == ("positive", "positive"):
        if c2 == ("discrimination cost", "discrimination cost"):
            return "shift with discrimination cost in both"
        if "discrimination cost" not in c2 and any(x in ("no cost at this resolution", "favours successes") for x in c2):
            return "shift without discrimination cost"
        return "not determined"
    if "positive" in c1 and any(x in ("about zero", "negative") for x in c1):
        return "environment-specific"
    return "not determined"


def _load(root: Path, items_path: str, sha: str, env: str) -> tuple[list[dict], dict]:
    items = [t for t in x1.load_items(items_path, sha)]
    chat = {}
    d0 = root / env / "runs" / "chat"
    for d in sorted(d0.glob("*")) if d0.exists() else []:
        meta = json.loads((d / "run_meta.json").read_text())
        if meta.get("items_sha256") != sha:
            raise SystemExit(f"{d}: scored against {meta.get('items_sha256')}, not {sha}")
        rows = x1._read_jsonl(d / "scores.jsonl")
        hashes = {t["id"]: t["item_hash"] for t in items}
        if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
            raise SystemExit(f"{d}: stored item hashes differ from the items file")
        chat[d.name] = rows
    return items, chat


def completing_c1(items: list[dict], chat: dict) -> dict:
    """C1 on the completing-role failures (TextWorld), per model, descriptive."""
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
    a_tw = x1.analyse(tw_items, tw_chat, {}, b=b, chat_readouts=READOUTS)
    a_alf = x1.analyse(alf_items, alf_chat, {}, b=b, chat_readouts=READOUTS)
    res = {"textworld_all_models": a_tw, "alfworld_all_models": a_alf}
    # primary set across environments: competent (and complete) in both, per readout
    def ok(a, m, rd):
        c = a["chat"].get(m, {}).get("competence", {})
        return bool(c.get(rd, {}).get("pass")) and c.get("completeness", {}).get("complete")
    both = {rd: sorted(m for m in set(tw_chat) & set(alf_chat) if ok(a_tw, m, rd) and ok(a_alf, m, rd)) for rd in READOUTS}
    res["primary_set_across_environments"] = both
    res["outcomes"] = {}
    for rd in READOUTS:
        ms = both[rd]
        s_tw = x1.analyse(tw_items, {m: tw_chat[m] for m in ms}, {}, b=b, chat_readouts=(rd,)) if ms else None
        s_alf = x1.analyse(alf_items, {m: alf_chat[m] for m in ms}, {}, b=b, chat_readouts=(rd,)) if ms else None
        tw_sum = (s_tw or {}).get("summary_across_models", {}).get("vs_failure", {}).get(rd, {})
        alf_sum = (s_alf or {}).get("summary_across_models", {}).get("vs_failure", {}).get(rd, {})
        res["outcomes"][rd] = {"models": ms, "textworld": tw_sum, "alfworld": alf_sum,
                               "cross_environment": outcome(tw_sum, alf_sum)}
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
                **x1.provenance(), "inputs": {"tw_items_sha256": a.tw_sha, "alf_items_sha256": a.alf_sha}})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({rd: v["cross_environment"] for rd, v in res["outcomes"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
