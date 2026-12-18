"""CPU reading of archived free-generation files.

Recomputes the stored classifier's rates as a file check, then applies
`annotate` once. Previously inspected texts stay a new measurement, not a
revision of Study 7.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from wf.research.local_sem.annotate import (
    CATEGORIES,
    annotate,
    annotate_strict,
    blind_record,
    cohen_kappa,
    collapse_original,
    collapse_ours,
    confusion,
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def _rate(n: int, k: int) -> float | None:
    return None if n == 0 else k / n


def _bootstrap_diff(by_game: dict[str, list[tuple[int, int]]], seed: int = 20261218, n_boot: int = 2000) -> dict:
    """Paired difference of means. Each game contributes (n_aligned_success, n_aligned, n_swapped_success, n_swapped)
    stored as a list of (arm_code, success_bit) with arm_code 1 = aligned, 0 = swapped.
    """
    games = list(by_game)
    if not games:
        return {"estimate": None, "lo": None, "hi": None, "n_games": 0}

    def _diff(sample: list[str]) -> float | None:
        a_s = a_n = b_s = b_n = 0
        for g in sample:
            for arm, bit in by_game[g]:
                if arm == 1:
                    a_n += 1
                    a_s += bit
                else:
                    b_n += 1
                    b_s += bit
        if a_n == 0 or b_n == 0:
            return None
        return a_s / a_n - b_s / b_n

    point = _diff(games)
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        sample = [games[rng.randrange(len(games))] for _ in games]
        d = _diff(sample)
        if d is not None:
            draws.append(d)
    draws.sort()
    if not draws:
        return {"estimate": point, "lo": None, "hi": None, "n_games": len(games)}
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    return {"estimate": point, "lo": lo, "hi": hi, "n_games": len(games), "n_boot": len(draws)}


def _label_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        primary = annotate(r.get("text") or "")
        strict = annotate_strict(r.get("text") or "")
        item = dict(r)
        item["sem"] = primary["category"]
        item["sem_reason"] = primary["reason"]
        item["strict"] = strict["category"]
        out.append(item)
    return out


def _share_table(rows: list[dict], arm_key: str, success_key: str) -> dict:
    table: dict[str, dict] = {}
    for arm in sorted({r.get(arm_key) for r in rows}):
        sub = [r for r in rows if r.get(arm_key) == arm]
        k = sum(1 for r in sub if r.get(success_key) == "success" or r.get(success_key) == 1 or r.get(success_key) is True)
        # stored cls uses the string; our field uses the category string. Count category == success
        # or stored cls == success depending on success_key.
        if success_key == "cls":
            k = sum(1 for r in sub if r.get("cls") == "success")
        elif success_key == "sem":
            k = sum(1 for r in sub if r.get("sem") == "success")
        reasons = Counter(r.get("sem_reason") for r in sub)
        cats = Counter(r.get("sem") for r in sub)
        table[str(arm)] = {"n": len(sub), "success_share": _rate(len(sub), k), "categories": dict(cats), "reasons": dict(reasons)}
    return table


def composition_failures(rows: list[dict]) -> list[dict]:
    """Study 7's 548 certain failures: kind C and outcome failure, greedy."""
    return [
        r for r in rows
        if r.get("mode", "greedy") == "greedy" and r.get("kind") == "C" and r.get("outcome") == "failure"
    ]


def analyze_pa67_model(gen_path: Path, score_path: Path | None) -> dict:
    rows = _label_rows([r for r in read_jsonl(gen_path) if r.get("mode", "greedy") == "greedy"])
    comp = [r for r in rows if r.get("kind") == "C" and r.get("outcome") == "failure"]
    stored = _share_table(comp, "arm", "cls")
    indep = _share_table(comp, "arm", "sem")
    pairs_orig = [(collapse_original(r.get("cls") or ""), collapse_ours(r["sem"])) for r in comp]
    pairs_auto = [(r["sem"], r["strict"] if r["strict"] in CATEGORIES else "unclassifiable") for r in comp]
    # strict has no ambiguous; map both onto the four labels, filling missing with unclassifiable
    kappa_orig = cohen_kappa(pairs_orig, ("success", "failure", "other"))
    kappa_auto = cohen_kappa(
        [(a if a in CATEGORIES else "unclassifiable", b if b in CATEGORIES else "unclassifiable") for a, b in pairs_auto],
        CATEGORIES,
    )
    by_game: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in comp:
        if r.get("arm") not in ("aligned", "swapped"):
            continue
        by_game[str(r.get("game_id"))].append((1 if r["arm"] == "aligned" else 0, int(r["sem"] == "success")))
    by_game_stored: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in comp:
        if r.get("arm") not in ("aligned", "swapped"):
            continue
        by_game_stored[str(r.get("game_id"))].append((1 if r["arm"] == "aligned" else 0, int(r.get("cls") == "success")))

    score_join = _score_disagreement(comp, score_path) if score_path and score_path.exists() else {"joined": 0}
    reasons_vs_truth = Counter((r.get("outcome"), r["sem"], r["sem_reason"]) for r in rows)
    return {
        "file": str(gen_path),
        "n_greedy": len(rows),
        "n_composition_failures": len(comp),
        "stored_cls_success_share": stored,
        "independent_success_share": indep,
        "stored_difference_aligned_minus_swapped": _bootstrap_diff(by_game_stored),
        "independent_difference_aligned_minus_swapped": _bootstrap_diff(by_game),
        "kappa_independent_vs_stored_collapsed": kappa_orig,
        "kappa_primary_vs_strict_automatic": kappa_auto,
        "confusion_stored_vs_independent_collapsed": {
            "labels": ["success", "failure", "other"],
            "matrix": confusion(pairs_orig, ("success", "failure", "other")),
        },
        "category_by_reason_on_all_greedy": {f"{a}|{b}|{c}": n for (a, b, c), n in reasons_vs_truth.items()},
        "score_disagreement": score_join,
        "rows_for_packet": comp,
    }


def _score_disagreement(comp: list[dict], score_path: Path) -> dict:
    index: dict[tuple, float] = {}
    with score_path.open(encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            cond = r.get("condition")
            if cond not in ("aligned", "swapped", "absent"):
                continue
            if r.get("kind") != "C":
                continue
            index[(r.get("item_hash"), cond)] = float(r["L"])
    joined = 0
    disagree = 0
    examples = Counter()
    for r in comp:
        key = (r.get("item_hash"), r.get("arm"))
        if key not in index:
            continue
        joined += 1
        ell = index[key]
        pred_success = r["sem"] == "success"
        pred_failure = r["sem"] == "failure"
        if (ell > 0 and pred_failure) or (ell < 0 and pred_success):
            disagree += 1
            examples[r["sem_reason"]] += 1
    return {
        "joined": joined,
        "sign_disagreements": disagree,
        "rate": _rate(joined, disagree),
        "reasons": dict(examples),
    }


def analyze_par_model(path: Path) -> dict:
    rows = _label_rows(read_jsonl(path))
    fails = [r for r in rows if r.get("kind") == "failure" and r.get("covered", True)]
    return {
        "file": str(path),
        "n": len(rows),
        "n_failure_items": len(fails),
        "stored_cls_success_share": _share_table(fails, "line", "cls"),
        "independent_success_share": _share_table(fails, "line", "sem"),
        "kappa_independent_vs_stored_collapsed": cohen_kappa(
            [(collapse_original(r.get("cls") or ""), collapse_ours(r["sem"])) for r in fails],
            ("success", "failure", "other"),
        ),
    }


def practice_diagnosis(path: Path, greedy_only: bool = True) -> dict:
    """Why a generation gate or a classifier audit can fail, on practice texts only."""
    if not path.exists():
        return {"present": False}
    raw = read_jsonl(path)
    if greedy_only:
        raw = [r for r in raw if r.get("mode", "greedy") == "greedy"]
    rows = _label_rows(raw)
    other = [r for r in rows if r.get("cls") == "other"]
    return {
        "present": True,
        "n_greedy": len(rows),
        "stored_cls": dict(Counter(r.get("cls") for r in rows)),
        "independent_on_stored_other": dict(Counter(r["sem"] for r in other)),
        "independent_reasons_on_stored_other": dict(Counter(r["sem_reason"] for r in other)),
        "independent_all": dict(Counter(r["sem"] for r in rows)),
    }


def write_packet(rows: list[dict], items_by_hash: dict[str, dict], blinded_path: Path, key_path: Path) -> int:
    blinded_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with blinded_path.open("w", encoding="utf-8") as bf, key_path.open("w", encoding="utf-8") as kf:
        for i, r in enumerate(rows):
            bid = f"ann-{i:05d}"
            item = items_by_hash.get(r.get("item_hash") or "", {})
            bf.write(json.dumps(blind_record(r, bid, item.get("action"), item.get("history_text"))) + "\n")
            kf.write(json.dumps({
                "blinded_id": bid,
                "item_hash": r.get("item_hash"),
                "arm": r.get("arm"),
                "outcome": r.get("outcome"),
                "stored_cls": r.get("cls"),
                "sem": r.get("sem"),
                "sem_reason": r.get("sem_reason"),
                "model": r.get("model"),
            }) + "\n")
            n += 1
    return n


def load_item_index(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for r in read_jsonl(path):
        h = r.get("item_hash")
        if h and h not in out:
            out[h] = r
    return out
