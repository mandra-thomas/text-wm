"""Readout and machine-checked gate of the practice and identity smoke (notes/research/x34_practice_design_2026-12-12.md;
the identity part as notes/research/x34_smoke_design.md). Single writer of gate.json.

Practice parts (X3 and X4 items from the practice partition) add measurement readings per model and part, reported and
gating nothing: median yes-plus-no mass, neutral-line AUC of success against failure on R2 and R1 with a 95% interval
from a 2,000-draw bootstrap over worlds or users, the shares answered positive, and mean seconds per score.

Reads neutral-line scores of X2's own items only, refuses any other arm or part, and compares each with X2's stored
score of the same item and arm. Per model, all must hold: I1 complete finite scores; I2 the tokenization gate passed;
I3 the largest absolute difference from X2's stored score is at most IDENTITY_TOL nats, none missing; I4 the longest
prompt fits the context; I5 the run is real and its item file, commit and item hashes are the expected ones. Every
number other than these is a description. Nothing here reads a treatment contrast, or an X3 or X4 score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from wf.research import x1
from wf.research.x34.smoke_items import PARTS

IDENTITY_TOL = 0.01
ALLOWED = ("absent", "yn_absent")
ENV_OF = {"x2_identity_tw": "textworld", "x2_identity_alf": "alfworld"}


def _rows(p: Path) -> list[dict]:
    """Every whole JSON line; a truncated last line (a killed job) is skipped, so a partial run is still read out."""
    out = []
    for ln in p.read_text().splitlines() if p.exists() else []:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _boot_auc(fv, tv, gf, gt, b: int = 2000, seed: int = 20261212):
    import numpy as np

    from wf.research.x34.cues import auc

    est = 1 - auc(fv, tv)
    groups = sorted(set(gf) | set(gt))
    gi = {g: i for i, g in enumerate(groups)}
    F = [[] for _ in groups]
    T = [[] for _ in groups]
    for v, g in zip(fv, gf):
        F[gi[g]].append(v)
    for v, g in zip(tv, gt):
        T[gi[g]].append(v)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(b):
        idx = rng.integers(0, len(groups), len(groups))
        f = [x for i in idx for x in F[i]]
        t = [x for i in idx for x in T[i]]
        if f and t:
            draws.append(1 - auc(f, t))
    lo, hi = (np.percentile(draws, [2.5, 97.5]).tolist() if draws else [None, None])
    return {"auc": est, "ci95": [lo, hi], "n_failures": len(fv), "n_successes": len(tv), "n_clusters": len(groups)}


def practice_readings(items: list[dict], rows: list[dict]) -> dict:
    """Per practice part: neutral-line readings of successes against failures (descriptive; gate nothing)."""
    v = {(r["transition_id"], r["condition"]): r for r in rows}
    out = {}
    for part in sorted({t["smoke_part"] for t in items} - set(PARTS)):
        its = [t for t in items if t["smoke_part"] == part and all((t["id"], a) in v for a in ALLOWED)]
        f = [t for t in its if t["item_set"] == "mfail"]
        s = [t for t in its if t["item_set"] == "twin"]
        rec = {"n_items_scored": len(its)}
        for arm, name in (("yn_absent", "R2"), ("absent", "R1")):
            fv, tv = [v[(t["id"], arm)]["L"] for t in f], [v[(t["id"], arm)]["L"] for t in s]
            if fv and tv:
                rec[name] = {**_boot_auc(fv, tv, [t["game_id"] for t in f], [t["game_id"] for t in s]),
                             "positive_on_failures": sum(x > 0 for x in fv) / len(fv),
                             "positive_on_successes": sum(x > 0 for x in tv) / len(tv)}
            secs = [v[(t["id"], arm)].get("seconds") for t in its if v[(t["id"], arm)].get("seconds") is not None]
            rec[f"mean_seconds_{name}"] = statistics.fmean(secs) if secs else None
        ms = [v[(t["id"], "yn_absent")]["first_mass"] for t in its]
        rec["median_yes_no_mass"] = statistics.median(ms) if ms else None
        out[part] = rec
    return out


def readout(root: Path, items: list[dict], items_sha: str, x2_root: Path, models: list[str], commit: str) -> dict:
    from wf.research.x34.score import CONTEXT

    by_id = {t["id"]: t for t in items}
    from wf.research.x34.score import _allowed, context_rule

    if any(not _allowed(t) for t in items):
        raise SystemExit("the item file holds an item outside X2's identity items and the practice partition: refused")
    want = {(i, a) for i in by_id for a in ALLOWED}
    res = {"models": {}, "identity_tolerance_nats": IDENTITY_TOL, "items_sha256": items_sha, "commit": commit}
    for m in models:
        d = root / "smoke" / m
        rows, meta, tok = _rows(d / "scores.jsonl"), _json(d / "run_meta.json"), _json(d / "tokenization_checks.json")
        bad = sorted({r["condition"] for r in rows} - set(ALLOWED))
        if bad:
            raise SystemExit(f"{m}: the score file holds arms {bad}: refused (no contrast is read)")
        stored = {}
        for part, env in ENV_OF.items():
            for r in _rows(x2_root / env / "runs" / "chat" / m / "scores.jsonl"):
                if r["condition"] in ALLOWED:
                    stored[(f"{part}:{r['transition_id']}", r["condition"])] = r["L"]
        got = {(r["transition_id"], r["condition"]): r["L"] for r in rows if math.isfinite(r["L"])}
        diffs = {a: [abs(v - stored[k]) for k, v in got.items() if k[1] == a and k in stored] for a in ALLOWED}
        ident = {(i, a) for (i, a) in want if by_id[i]["smoke_part"] in PARTS}
        alld = [x for v in diffs.values() for x in v]
        hashes_ok = all(r["transition_id"] in by_id and r["item_hash"] == by_id[r["transition_id"]]["item_hash"] for r in rows)
        want_m = {(i, a) for (i, a) in want if context_rule(m, by_id[i])}
        crit = {"I1_complete_finite": set(got) == want_m, "I2_tokenization": bool(tok.get("ok")),
                "I3_identity_with_x2": ident <= set(stored) and bool(alld) and max(alld) <= IDENTITY_TOL,
                "I4_fits_context": bool(tok) and tok.get("longest_prompt_tokens", 10**9) + 64 <= CONTEXT[m],
                "I5_provenance": bool(rows) and hashes_ok and meta.get("synthetic") is False
                and meta.get("items_sha256") == items_sha and meta.get("commit") == commit}
        res["models"][m] = {
            "criteria": crit, "n_scores": len(got), "n_expected": len(want_m), "n_missing_in_x2": len(ident - set(stored)),
            "practice": practice_readings([t for t in items if context_rule(m, t)], rows),
            "max_abs_diff_nats": {a: (max(v) if v else None) for a, v in diffs.items()},
            "median_abs_diff_nats": statistics.median(alld) if alld else None,
            "n_exactly_equal": sum(x == 0 for x in alld), "n_compared": len(alld),
            "mean_seconds_per_score": {a: statistics.fmean(s) if (s := [r["seconds"] for r in rows if r["condition"] == a])
                                       else None for a in ALLOWED},
            "timing": _rows(d / "timing.jsonl"), "longest_prompt_tokens": tok.get("longest_prompt_tokens"),
            "tokenization_problems": tok.get("problems"), "gpu": meta.get("gpu"), "revision": meta.get("revision"),
            "jobs": meta.get("jobs")}
    res["pass"] = bool(models) and all(all(x["criteria"].values()) for x in res["models"].values())
    return res


def markdown(r: dict) -> str:
    L = ["# X34 identity smoke: readout (auto-generated)", "",
         "X34's code path, given X2's own prompts for X2's own items under the neutral task line only, against X2's "
         "stored scores. It says whether the scoring path is the same; it says nothing about X3, X4 or any goal effect.",
         "", f"**Gate pass: {r['pass']}** (tolerance {r['identity_tolerance_nats']} nats)", "",
         "| Model | Scores | Compared | Exactly equal | Largest difference, reply score | Largest difference, yes/no | Criteria failed |",
         "|---|---|---|---|---|---|---|"]
    for m, x in r["models"].items():
        failed = [k for k, v in x["criteria"].items() if not v]
        d = x["max_abs_diff_nats"]
        L.append(f"| {m} | {x['n_scores']} of {x['n_expected']} | {x['n_compared']} | {x['n_exactly_equal']} | {d['absent']} | "
                 f"{d['yn_absent']} | {', '.join(failed) or 'none'} |")
    L += ["", "## Practice items (neutral line only; descriptive, gate nothing)", "",
          "AUC: how well the neutral-line score separates successes from failures (0.5 none, 1.0 perfect); interval "
          "from a bootstrap over worlds or users. X1's competence criterion is 0.70; these practice sets are small.", "",
          "| Model | Part | Items | Median yes+no mass | AUC yes/no (95% interval) | AUC reply score (95% interval) | Positive on failures / successes, yes/no | Seconds per score, yes/no |",
          "|---|---|---|---|---|---|---|---|"]
    fm = lambda x: "—" if x is None else f"{x:.2f}"
    for m, x in r["models"].items():
        for part, p in x.get("practice", {}).items():
            a2, a1 = p.get("R2", {}), p.get("R1", {})
            ci = lambda a: f"{fm(a.get('auc'))} ({fm((a.get('ci95') or [None])[0])} to {fm((a.get('ci95') or [None, None])[1])})"
            L.append(f"| {m} | {part} | {p['n_items_scored']} | {fm(p['median_yes_no_mass'])} | {ci(a2)} | {ci(a1)} | "
                     f"{fm(a2.get('positive_on_failures'))} / {fm(a2.get('positive_on_successes'))} | {fm(p.get('mean_seconds_R2'))} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34.smoke_readout")
    for k in ("--root", "--items", "--items-sha", "--x2-root", "--out-dir", "--commit"):
        ap.add_argument(k, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args(argv)
    r = readout(Path(a.root), x1.load_items(a.items, a.items_sha), a.items_sha, Path(a.x2_root), a.models, a.commit)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(r, indent=1) + "\n")
    (out / "readout.md").write_text(markdown(r))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n"
                                            for n in ("gate.json", "readout.md")))
    print(json.dumps({"pass": r["pass"], **{m: x["criteria"] for m, x in r["models"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
