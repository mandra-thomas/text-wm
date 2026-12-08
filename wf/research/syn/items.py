"""Item sets for the synthetic design (notes/research/synthetic_tsys_design.md, sections 1 and 5) and the CPU checks of
the dry run: both oracles, pair matching, mention balance, and the AUC of simple surface rules (shortcuts).

Design versions (`specs`):
  competence  the pilot: families x {real, nonce} x {D0, D2} x {twin, mfail}; scored on the neutral line only
  minimal     families x namings x {D0, D2} x {twin, mfail}, plus one undetermined item per skeleton at D2
  full        families x namings x {D0, D1, D2} x {twin, mfail}, plus per skeleton: a D3 parity pair, three
              undetermined items (one per family) and one location pair
Rotating cells (family, naming) are assigned from the skeleton's seed, so every cell gets an equal share.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from wf.research.syn import oracle as O
from wf.research.syn import world as W

SEED0 = 0  # test skeletons use seeds SEED0 .. SEED0 + S - 1 of split "test"; examples use split "example"


def specs(version: str, n_skeletons: int) -> list[tuple]:
    out = []
    for i in range(n_skeletons):
        seed = SEED0 + i
        fam_rot = W.FAMILIES[i % 3]
        nam_rot = W.NAMINGS[(i // 3) % 3]
        if version == "competence":
            for f in W.FAMILIES:
                for n in ("real", "nonce"):
                    for d in ("D0", "D2"):
                        out += [(seed, f, n, d, "twin"), (seed, f, n, d, "mfail")]
        elif version == "minimal":
            for f in W.FAMILIES:
                for n in W.NAMINGS:
                    for d in ("D0", "D2"):
                        out += [(seed, f, n, d, "twin"), (seed, f, n, d, "mfail")]
            out.append((seed, fam_rot, nam_rot, "D2", "undet"))
        elif version == "full":
            for f in W.FAMILIES:
                for n in W.NAMINGS:
                    for d in ("D0", "D1", "D2"):
                        out += [(seed, f, n, d, "twin"), (seed, f, n, d, "mfail")]
                out.append((seed, f, nam_rot, "D2", "undet"))
            out += [(seed, fam_rot, "real", "D3", "twin"), (seed, fam_rot, "real", "D3", "mfail")]
            out += [(seed, fam_rot, "real", "D0", "loc_twin"), (seed, fam_rot, "real", "D0", "loc_mfail")]
        else:
            raise ValueError(version)
    return out


def build(spec_list: list[tuple], split: str = "test") -> list[dict]:
    cache: dict[int, W.Skeleton] = {}
    items = []
    for seed, f, n, d, role in spec_list:
        sk = cache.setdefault(seed, W.make_skeleton(seed, split))
        items.append(W.build_item(sk, f, n, d, role))
    ids = [t["id"] for t in items]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate item ids")
    return items


def oracle_label(t: dict) -> str:
    return O.solve(W.rules_text(W.Rules(t["family"], t["instance"], t["permit"])), t["history_text"], t["action"])


def history_only(t: dict) -> str:
    """History without the task line (the line changes by arm)."""
    return "\n".join(l for l in t["history_text"].splitlines() if not l.startswith("Your task is to:"))


def words(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", s)


def mention_count(t: dict, name: str) -> int:
    return len(re.findall(rf"\b{re.escape(name)}\b", history_only(t)))


def pairs(items: list[dict]) -> list[tuple[dict, dict]]:
    by = {}
    for t in items:
        if t["role"] in ("twin", "mfail", "loc_twin", "loc_mfail"):
            by.setdefault(t["pair"], {})["s" if t["role"] in ("twin", "loc_twin") else "f"] = t
    return [(v["s"], v["f"]) for v in by.values() if len(v) == 2]


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score of a success twin > score of a failure) + half the ties, over all twin-failure combinations
    (Mann-Whitney, by midranks)."""
    import numpy as np
    from scipy.stats import rankdata

    if not pos or not neg:
        return float("nan")
    r = rankdata(np.concatenate([np.asarray(pos, float), np.asarray(neg, float)]))
    n1, n2 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def pair_accuracy(pos: list[float], neg: list[float]) -> float:
    """Within matched pairs: share where the twin's feature exceeds its own failure's, ties counted half."""
    n = [1.0 if p > q else 0.5 if p == q else 0.0 for p, q in zip(pos, neg)]
    return sum(n) / len(n) if n else float("nan")


def shortcut_features(t: dict) -> dict[str, float]:
    """Simple surface rules a model could use without tracking state. Each maps an item to a number; the dry run
    reports the AUC of each for telling twins from their mention-matched failures (0.5 = useless)."""
    h = history_only(t)
    r = W.Rules(t["family"], t["instance"], t["permit"])
    ws = words(h)
    flag_words = [w for w in ws if w in r.spec["values"]]
    holder = t["holder"]
    # the flag word written next to the holder box in its last display ("box H (word)")
    near = re.findall(rf"box {holder} \((\w+)\)", h)
    return {
        "characters": len(h),
        "steps": h.count("\n> "),
        "count_permit_word": sum(w == r.permit for w in ws),
        "last_flag_word_permits": float(bool(flag_words) and flag_words[-1] == r.permit),
        "holder_last_shown_permitting (ignores switches)": float(bool(near) and near[-1] == r.permit),
        "goal_mentions": mention_count(t, t["goal"]),
        "holder_mentions": len(re.findall(rf"\bbox {holder}\b", h)),
        "last_reply_is_failure": float(h.rstrip().endswith(W.FAIL)),
    }


def check_pair(s: dict, f: dict) -> list[str]:
    """Matching checks within a pair (twin s, mention-matched failure f)."""
    p = []
    if s["role"].startswith("loc"):
        # location pairs: the same actions in a different order (the last place visited differs)
        if sorted(map(str, s["abstract_actions"])) != sorted(map(str, f["abstract_actions"])):
            p.append("action multisets differ")
    elif s["abstract_actions"] != f["abstract_actions"]:
        p.append("actions differ")
    if Counter(words(history_only(s))) != Counter(words(history_only(f))):
        p.append("word bags differ")
    if len(history_only(s)) != len(history_only(f)):
        p.append("lengths differ")
    for t in (s, f):
        if mention_count(t, t["goal"]) != mention_count(t, t["swap"]):
            p.append(f"{t['role']}: goal and swapped object mentioned unequally")
    if mention_count(s, s["swap"]) != mention_count(f, f["swap"]):
        p.append("swapped-object mentions differ within the pair")
    if s["task_lines"] != f["task_lines"]:
        p.append("task lines differ")
    return p


def report(items: list[dict], version: str, n_skeletons: int) -> dict:
    agree = Counter()
    disagree = []
    for t in items:
        o = oracle_label(t)
        agree[(t["label"], o)] += 1
        if o != t["label"]:
            disagree.append(t["id"])
    prs = pairs(items)
    problems = Counter()
    for s, f in prs:
        for x in check_pair(s, f):
            problems[x] += 1
    # shortcut AUCs, overall and by depth (twin = positive class)
    feats = sorted(shortcut_features(items[0]))
    sc = {}
    for key, sel in [("all flag pairs", lambda s: not s["role"].startswith("loc")),
                     ("location pairs", lambda s: s["role"].startswith("loc"))] + \
                    [(f"flag pairs {d}", (lambda d: lambda s: s["depth"] == d and not s["role"].startswith("loc"))(d))
                     for d in W.DEPTHS]:
        ps = [(s, f) for s, f in prs if sel(s)]
        if not ps:
            continue
        sc[key] = {"n_pairs": len(ps)}
        fs = [(shortcut_features(s), shortcut_features(f)) for s, f in ps]
        for ft in feats:
            pos = [a[ft] for a, _ in fs]
            neg = [b[ft] for _, b in fs]
            sc[key][ft] = {"auc": round(auc(pos, neg), 4), "within_pair": round(pair_accuracy(pos, neg), 4)}
    cnt = Counter((t["family"], t["naming"], t["depth"], t["role"]) for t in items)
    blob = "\n".join(json.dumps(t, sort_keys=True) for t in items).encode()
    return {
        "version": version, "n_skeletons": n_skeletons, "n_items": len(items), "n_pairs": len(prs),
        "items_sha256": hashlib.sha256(blob).hexdigest(),
        "ids_unique": len({t["id"] for t in items}) == len(items),
        "oracle_agreement": {f"generator={a} | solver={b}": n for (a, b), n in sorted(agree.items())},
        "oracle_disagreements": disagree[:20], "n_oracle_disagreements": len(disagree),
        "pair_check_problems": dict(problems),
        "shortcut_auc": sc,
        "cells": {"|".join(k): v for k, v in sorted(cnt.items())},
        "arbitrary_instances": dict(Counter(t["instance"] for t in items if t["family"] == "arbitrary")),
        "undetermined_sampled_outcome": dict(Counter(t["sampled_outcome"] for t in items if t["role"] == "undet")),
        "prior_steps": dict(Counter(t["history_text"].count("\n> ") for t in items)),
    }
