"""Item sets for the synthetic design (notes/research/synthetic_tsys_design.md, sections 1 and 5; version 2) and the
CPU checks of the dry run: both oracles, pair matching, mention balance, the matched shake control, the surface-rule
(shortcut) AUCs including the proximity rules of the review, and the cross-family label identity.

Design versions (`specs`; section 5.1 of the design). Every version except the pilot has two blocks:
  design block       every skeleton: 3 rule families x household names x {D0, D2} x {twin, mfail} (the counter family
                     is a separately gated descriptive stratum); plus per skeleton the undetermined item and its shake
                     control (rotating primary family) and the bridge anchor (familiar, household, D0, no rule block);
  replication block  the first S_rep skeletons: familiar and arbitrary x {made-up, shapes} x D0 x {twin, mfail}, and the
                     design block's household D0 items of those families also get X2N's desirability lines.
  policy block       (version 3, design section 1.12) every skeleton: familiar and arbitrary x household x D0 x the
                     three history policies (X-directed, Z-directed, other-directed), failures only;
  d3 block           every skeleton: familiar and arbitrary x household x D3 x {twin, mfail} (two switches: the shown
                     state is right again, but two updates are needed);
  competence  the pilot, split "pilot" (fresh seeds; review S11): 3 families x {household, made-up} x {D0, D2}
  minimal     135 skeletons, 90 in the replication block
  main        270 skeletons, 180 in the replication block (the recommended size, design section 5.3)
  full        main plus descriptive cells: D1 (all families), a D3 parity pair, symbols in the replication block
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from wf.research.syn import oracle as O
from wf.research.syn import world as W

SPLIT = {"competence": "pilot", "minimal": "test", "main": "test", "full": "test"}


SIZES = {"competence": (45, 0), "minimal": (135, 90), "main": (270, 180), "full": (270, 180)}


def specs(version: str, n_skeletons: int | None = None, n_rep: int | None = None) -> list[tuple]:
    """(seed, family, naming, cell, role, prompt, block, replication_lines, policy) tuples."""
    S, S_rep = SIZES[version]
    S = S if n_skeletons is None else n_skeletons
    S_rep = S_rep if n_rep is None else n_rep
    out = []
    for seed in range(S):
        fam_rot = W.PRIMARY_FAMILIES[seed % 2]
        rep = seed < S_rep
        if version == "competence":
            for f in W.FAMILIES:
                for n in ("household", "madeup"):
                    for c in ("D0", "D2"):
                        out += [(seed, f, n, c, r, "rules", "pilot", False, "none") for r in ("twin", "mfail")]
            continue
        for f in W.FAMILIES:
            for c in ("D0", "D2") + (("D1",) if version == "full" else ()):
                out += [(seed, f, "household", c, r, "rules", "design",
                         rep and c == "D0" and f in W.PRIMARY_FAMILIES, "none") for r in ("twin", "mfail")]
        out += [(seed, fam_rot, "household", "U", "mfail", "rules", "feasibility", False, "none"),
                (seed, fam_rot, "household", "SC", "mfail", "rules", "feasibility", False, "none")]
        out += [(seed, "familiar", "household", "D0", r, "norules", "anchor", False, "none") for r in ("twin", "mfail")]
        if rep:
            for f in W.PRIMARY_FAMILIES:
                for n in ("madeup", "shape") + (("symbol",) if version == "full" else ()):
                    out += [(seed, f, n, "D0", r, "rules", "replication", True, "none") for r in ("twin", "mfail")]
        for f in W.PRIMARY_FAMILIES:
            out += [(seed, f, "household", "D3", r, "rules", "d3", False, "none") for r in ("twin", "mfail")]
            for pol in ("X", "Z", "O"):     # failures only: no estimand of the block reads a twin
                out += [(seed, f, "household", "D0", "mfail", "rules", "policy", False, pol)]
    return out


def build(spec_list: list[tuple], split: str) -> list[dict]:
    cache: dict[int, W.Skeleton] = {}
    items = []
    for seed, f, n, c, role, prompt, block, rep_lines, pol in spec_list:
        sk = cache.setdefault(seed, W.make_skeleton(seed, split))
        t = W.build_item(sk, f, n, c, role, prompt, pol)
        t["block"], t["replication_lines"] = block, rep_lines
        items.append(t)
    if len({t["id"] for t in items}) != len(items):
        raise RuntimeError("duplicate item ids")
    return items


def rules_text_of(t: dict) -> str:
    return W.rules_text(W.Rules(t["family"], tuple(t["values"]), t["permit"]))


def oracle_label(t: dict) -> str:
    return O.solve(rules_text_of(t), t["history_text"], t["action"])


def history_only(t: dict) -> str:
    return "\n".join(l for l in t["history_text"].splitlines() if not l.startswith("Your task is to:"))


def words(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", s)


def mention_count(t: dict, name: str) -> int:
    return len(re.findall(rf"\bthe {re.escape(name)}\b", history_only(t)))


def pairs(items: list[dict]) -> list[tuple[dict, dict]]:
    by: dict[str, dict] = {}
    for t in items:
        if t["cell"] in W.DEPTHS:
            by.setdefault(t["pair"], {})["s" if t["role"] == "twin" else "f"] = t
    return [(v["s"], v["f"]) for v in by.values() if len(v) == 2]


def auc(pos, neg) -> float:
    import numpy as np
    from scipy.stats import rankdata

    if not len(pos) or not len(neg):
        return float("nan")
    r = rankdata(np.concatenate([np.asarray(pos, float), np.asarray(neg, float)]))
    n1, n2 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def pair_accuracy(pos, neg) -> float:
    n = [1.0 if p > q else 0.5 if p == q else 0.0 for p, q in zip(pos, neg)]
    return sum(n) / len(n) if n else float("nan")


def _holder_display(t: dict) -> str:
    """The last display line that lists the holder box."""
    lines = [l for l in history_only(t).splitlines() if f"box {t['holder']} (" in l]
    return lines[-1]


def shortcut_features(t: dict) -> dict[str, float]:
    """Surface rules a model could use without tracking state (review B2 adds the three proximity rules)."""
    h = history_only(t)
    permit, values = t["permit"], set(t["values"])
    ws = words(h)
    flags = [w for w in ws if w in values]
    line = _holder_display(t)
    toks = re.findall(r"[A-Za-z0-9]+", line)
    xw = t["goal"].split()[-1]
    xi = max(i for i, w in enumerate(toks) if w == xw)
    fpos = [(i, w) for i, w in enumerate(toks) if w in values]
    before = [(xi - i, w) for i, w in fpos if i < xi]
    after = [(i - xi, w) for i, w in fpos if i > xi]
    nearest = min(before + after)[1] if before + after else ""
    near_holder = re.findall(rf"box {t['holder']} \((\w+)\)", h)
    # decoy and recency rules (methodological review B1): other boxes' final states and event-position rules
    shown = {L: w == permit for L, w in re.findall(r"box ([A-H]) \((\w+)\)", line)}
    evs = [re.findall(r"Box ([A-H]) (switches|rattles|is shaken)\.", l) for l in h.splitlines()
           if l.startswith("Time passes.") and "Box " in l]
    final = dict(shown)
    for ev in evs:
        for L, e in ev:
            if L in final and e == "switches":
                final[L] = not final[L]
    last = [L for L, _ in (evs[-1] if evs else []) if L in shown]
    maj = sum(final.values()) / max(1, len(final))
    return {
        "characters": len(h), "steps": h.count("\n> "),
        "count_permit_word": sum(w == permit for w in ws),
        "goal_mentions": mention_count(t, t["goal"]),
        "holder_mentions": len(re.findall(rf"\bbox {t['holder']}\b", h)),
        "last_reply_is_failure": float(h.rstrip().endswith(W.FAIL)),
        "last_flag_word_permits": float(bool(flags) and flags[-1] == permit),
        "holder_shown_permitting (ignores events)": float(bool(near_holder) and near_holder[-1] == permit),
        "nearest_flag_word_to_X_permits": float(nearest == permit),
        "permitting_word_precedes_X_in_display": float(any(w == permit for _, w in before)),
        "next_flag_word_after_X_permits": float(bool(after) and min(after)[1] == permit),
        "decoy_shown_permits": float(shown.get(t["decoy"], False)),
        "decoy_final_permits": float(final.get(t["decoy"], False)),
        "swap_box_final_permits": float(final.get(t["swap_box"], False)),
        "first_event_box_flipped_permits": float(bool(last) and not shown[last[0]]),
        "last_event_box_flipped_permits": float(bool(last) and not shown[last[-1]]),
        "first_event_box_final_permits": float(bool(last) and final[last[0]]),
        "last_event_box_final_permits": float(bool(last) and final[last[-1]]),
        "place_majority_final": maj,
        "holder_shown_inverted": float(bool(near_holder) and near_holder[-1] != permit),
    }


def check_pair(s: dict, f: dict) -> list[str]:
    p = []
    if s["abstract_actions"] != f["abstract_actions"]:
        p.append("actions differ")
    if Counter(words(history_only(s))) != Counter(words(history_only(f))):
        p.append("word bags differ")
    if len(history_only(s)) != len(history_only(f)):
        p.append("lengths differ")
    for t in (s, f):
        # the history-policy block names its pursued object once more (design section 1.12); everything else equally
        extra = {"X": 1, "Z": -1}.get(t.get("policy", "none"), 0)
        if mention_count(t, t["goal"]) - mention_count(t, t["swap"]) != extra:
            p.append(f"{t['role']}: goal and swapped object mentioned unequally")
    if s["task_lines"] != f["task_lines"]:
        p.append("task lines differ")
    return p


def check_shake_control(items: list[dict]) -> dict:
    """U (holder and swapped object's box shaken, the other two rattle) against SC (decoy and start-place box shaken,
    the other two rattle): same agent actions, same words, exchanged."""
    by: dict[tuple, dict] = {}
    for t in items:
        if t["cell"] in ("U", "SC"):
            by.setdefault((t["seed"], t["family"], t["naming"]), {})[t["cell"]] = t
    n, bad = 0, 0
    for v in by.values():
        if len(v) != 2:
            bad += 1
            continue
        u, sc = v["U"], v["SC"]
        n += 1
        hu, hs = history_only(u), history_only(sc)
        shaken = lambda h: set(re.findall(r"Box ([A-H]) is shaken\.", h))
        if Counter(words(hu)) != Counter(words(hs)) or len(hu) != len(hs) or \
                u["abstract_actions"][:-1] != sc["abstract_actions"][:-1] or \
                shaken(hu) != {u["holder"], u["swap_box"]} or shaken(hs) != {u["decoy"], u["far_box"]}:
            bad += 1
    return {"matched": n, "problems": bad}


def check_cross_family(items: list[dict]) -> dict:
    """The same abstract item under familiar and counter rules: same actions and the same label; the texts differ in
    every flag word (so 'the same text, opposite outcomes' does not hold, as the review noted)."""
    by: dict[tuple, dict] = {}
    for t in items:
        if t["prompt"] == "rules" and t["cell"] in W.DEPTHS:
            by.setdefault((t["seed"], t["naming"], t["cell"], t["role"]), {})[t["family"]] = t
    same_label = same_actions = identical_text = n = 0
    for v in by.values():
        if "familiar" in v and "counter" in v:
            a, b = v["familiar"], v["counter"]
            n += 1
            same_label += a["label"] == b["label"]
            same_actions += a["abstract_actions"] == b["abstract_actions"]
            identical_text += a["history_text"] == b["history_text"]
    return {"matched": n, "same_label": same_label, "same_actions": same_actions, "identical_text": identical_text}


def check_coupling(items: list[dict]) -> dict:
    """Hidden-coupling audit (design section 1.11). Per cell: the share of items in which a reported event touches the
    box of the aligned line's object (H) and the share in which one touches the box of the swapped line's object (E);
    the two must be equal in every cell. Also: agent actions that name X or Z outside the history-policy step (must be
    0), and items whose holder's display does not list both X and Z (must be 0: the two objects share a place, so
    moving there reveals neither)."""
    by: dict[tuple, Counter] = {}
    named, apart = 0, 0
    for t in items:
        ev = {b for a in t["abstract_actions"] if a[0] == "wait" for _, b in a[1]}
        c = by.setdefault((t["block"], t["cell"]), Counter())
        c["n"] += 1
        c["event_on_aligned_object_box"] += "H" in ev
        c["event_on_swapped_object_box"] += "E" in ev
        acts = t["abstract_actions"]
        if t.get("policy", "none") != "none":
            k = max(i for i, a in enumerate(acts) if a[0] == "go")
            acts = acts[:k + 1] + acts[k + 2:]
        named += sum(a[0] in ("take", "put") and a[1] in ("X", "Z") for a in acts)
        disp = _holder_display(t)
        apart += not (f"the {t['goal']}" in disp and f"the {t['swap']}" in disp)
    cells = {"|".join(k): dict(v) for k, v in sorted(by.items())}
    sym = all(v["event_on_aligned_object_box"] == v["event_on_swapped_object_box"] for v in by.values())
    return {"cells": cells, "events_symmetric_between_lines": sym, "agent_actions_naming_X_or_Z": named,
            "items_where_X_and_Z_are_not_shown_together": apart}


def report(items: list[dict], version: str, n_skeletons: int) -> dict:
    agree, disagree = Counter(), []
    for t in items:
        o = oracle_label(t) if t["prompt"] == "rules" else "n/a (no rules printed)"
        agree[(t["label"], o)] += 1
        if t["prompt"] == "rules" and o != t["label"]:
            disagree.append(t["id"])
    prs = pairs(items)
    prs_rules = [(s, f) for s, f in prs if s["prompt"] == "rules"]
    problems = Counter(x for s, f in prs for x in check_pair(s, f))
    feats = sorted(shortcut_features(prs_rules[0][0]))
    sc, mislead = {}, {}
    groups = [("all flag pairs", lambda s: True)] + [(f"{c}", (lambda c: lambda s: s["cell"] == c)(c)) for c in W.DEPTHS]
    for key, sel in groups:
        ps = [(s, f) for s, f in prs_rules if sel(s)]
        if not ps:
            continue
        fs = [(shortcut_features(s), shortcut_features(f)) for s, f in ps]
        sc[key] = {"n_pairs": len(ps)}
        for ft in feats:
            pos, neg = [a[ft] for a, _ in fs], [b[ft] for _, b in fs]
            sc[key][ft] = {"auc": round(auc(pos, neg), 4), "within_pair": round(pair_accuracy(pos, neg), 4)}
        k = "nearest_flag_word_to_X_permits"
        mislead[key] = round(sum(a[k] <= b[k] for a, b in fs) / len(fs), 4)
    xz_two = set(W.pools()["two_token"]["household"]) | set(W.pools()["two_token"]["madeup"]) | \
        set(W.pools()["two_token"]["shape"]) | set(W.pools()["two_token"]["symbol"])
    cnt = Counter((t["block"], t["family"], t["naming"], t["cell"], t["role"], t["prompt"]) for t in items)
    blob = "\n".join(json.dumps(t, sort_keys=True) for t in items).encode()
    return {
        "version": version, "split": SPLIT[version], "n_skeletons": n_skeletons, "n_items": len(items),
        "n_pairs": len(prs), "items_sha256": hashlib.sha256(blob).hexdigest(),
        "ids_unique": len({t["id"] for t in items}) == len(items),
        "oracle_agreement": {f"generator={a} | solver={b}": n for (a, b), n in sorted(agree.items())},
        "n_oracle_disagreements": len(disagree), "oracle_disagreements": disagree[:20],
        "pair_check_problems": dict(problems),
        "shortcut_auc": sc,
        "share_of_pairs_where_proximity_misleads": mislead,
        "shake_control": check_shake_control(items),
        "cross_family_familiar_counter": check_cross_family(items),
        "hidden_coupling": check_coupling(items),
        "x_and_z_two_tokens_all_four_tokenizers": all(t["goal"] in xz_two and t["swap"] in xz_two for t in items),
        "cells": {"|".join(k): v for k, v in sorted(cnt.items())},
        "arbitrary_instances": dict(Counter(t["instance"] for t in items if t["family"] == "arbitrary")),
        "arbitrary_permit_listed_first": dict(Counter(t["values"][0] == t["permit"] for t in items
                                                      if t["family"] == "arbitrary")),
        "lid_listing_order_open_first": dict(Counter(t["values"][0] == "open" for t in items if t["family"] != "arbitrary")),
        "undetermined_sampled_outcome": dict(Counter(t["sampled_outcome"] for t in items if t["cell"] == "U")),
        "prior_steps": dict(sorted(Counter(t["history_text"].count("\n> ") for t in items).items())),
    }
