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


def _auc_items(rows):
    """rows: (label_success, score). P(success > failure), ties one half."""
    from wf.research.x34.cues import auc

    f = [x for ok, x in rows if not ok]
    t = [x for ok, x in rows if ok]
    return (1 - auc(f, t)) if f and t else float("nan")


def _boot(units: dict, stat, b: int = 2000, seed: int = 20261212) -> list:
    """Percentile interval of stat(list of unit values) over a bootstrap of clusters (approximate with few clusters)."""
    import numpy as np

    keys = sorted(units)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(b):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        v = stat([units[k] for k in pick])
        if v == v:
            draws.append(v)
    return np.percentile(draws, [2.5, 97.5]).tolist() if draws else [None, None]


def _part_units(items, v, arm):
    """cluster -> list of (label_success, score) for one part and arm."""
    units = {}
    for t in items:
        units.setdefault(t["game_id"], []).append((t["item_set"] == "twin", v[(t["id"], arm)]["L"]))
    return units


DIFFERENCES = (("x3_designed", "x3_symmetric", "joint"), ("x4_designed", "x4_crossed", "independent"))


def practice_readings(items: list[dict], rows: list[dict]) -> dict:
    """Per practice part: neutral-line readings of successes against failures; designed-minus-candidate AUC differences
    with bootstrap intervals (X3 users resampled jointly, since the parts share users; X4 independently); and for the
    crossed X4 part the within-history statistic (same history, the two actions). Descriptive; sealed (see design)."""
    import statistics as st

    v = {(r["transition_id"], r["condition"]): r for r in rows}
    out, units = {}, {}
    for part in sorted({t["smoke_part"] for t in items} - set(PARTS)):
        its = [t for t in items if t["smoke_part"] == part and all((t["id"], a) in v for a in ALLOWED)]
        rec = {"n_items_scored": len(its), "n_clusters": len({t["game_id"] for t in its})}
        for arm, name in (("yn_absent", "R2"), ("absent", "R1")):
            u = _part_units(its, v, arm)
            units[(part, name)] = u
            flat = [x for us in u.values() for x in us]
            if not flat:
                continue
            fv = [x for ok, x in flat if not ok]
            tv = [x for ok, x in flat if ok]
            rec[name] = {"auc": _auc_items(flat), "ci95_approx": _boot(u, lambda us: _auc_items([x for g in us for x in g])),
                         "positive_on_failures": sum(x > 0 for x in fv) / max(1, len(fv)),
                         "positive_on_successes": sum(x > 0 for x in tv) / max(1, len(tv))}
            secs = [v[(t["id"], arm)].get("seconds") for t in its if v[(t["id"], arm)].get("seconds") is not None]
            rec[f"mean_seconds_{name}"] = st.fmean(secs) if secs else None
        ms = [v[(t["id"], "yn_absent")]["first_mass"] for t in its]
        rec["median_yes_no_mass"] = st.median(ms) if ms else None
        if part == "x4_crossed":
            for arm, name in (("yn_absent", "R2"), ("absent", "R1")):
                by_h = {}
                for t in its:
                    by_h.setdefault((t["game_id"], t["history_text"]), {})[t["item_set"]] = v[(t["id"], arm)]["L"]
                pairs = {}
                for (g, _), d in by_h.items():
                    if {"twin", "mfail"} <= set(d):
                        pairs.setdefault(g, []).append(1.0 if d["twin"] > d["mfail"] else 0.5 if d["twin"] == d["mfail"] else 0.0)
                share = lambda us: st.fmean([x for g in us for x in g]) if us else float("nan")
                rec[f"within_history_{name}"] = {"share_success_above_failure": share(list(pairs.values())),
                                                 "ci95_approx": _boot(pairs, share), "n_histories": sum(map(len, pairs.values()))}
        out[part] = rec
    diffs = {}
    for a, b, how in DIFFERENCES:
        for name in ("R2", "R1"):
            ua, ub = units.get((a, name)), units.get((b, name))
            if not ua or not ub:
                continue
            est = _auc_items([x for g in ua.values() for x in g]) - _auc_items([x for g in ub.values() for x in g])
            if how == "joint":
                both = {g: (ua.get(g, []), ub.get(g, [])) for g in set(ua) | set(ub)}
                stat = lambda us: _auc_items([x for g in us for x in g[0]]) - _auc_items([x for g in us for x in g[1]])
                ci = _boot(both, stat)
            else:
                import numpy as np

                rng = np.random.default_rng(20261213)
                ka, kb = sorted(ua), sorted(ub)
                d = []
                for _ in range(2000):
                    xa = [x for i in rng.integers(0, len(ka), len(ka)) for x in ua[ka[i]]]
                    xb = [x for i in rng.integers(0, len(kb), len(kb)) for x in ub[kb[i]]]
                    d.append(_auc_items(xa) - _auc_items(xb))
                ok = [x for x in d if x == x]
                ci = np.percentile(ok, [2.5, 97.5]).tolist() if ok else [None, None]
            diffs[f"{a} minus {b}, {name}"] = {"estimate": est, "ci95_approx": ci}
    out["differences"] = diffs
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
            "practice_sealed": practice_readings([t for t in items if context_rule(m, t)], rows),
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
    L = ["# X34 practice and identity scoring: readout (auto-generated)", "",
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
    L += ["", "The practice readings (competence, mass, positive shares) are written to `sealed/practice_readings.json` "
          "and are not shown here. Under the practice design (§6) they are opened only after the construction choice "
          "is recorded. Mean seconds per score are given in gate.json."]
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
    sealed = {m: x.pop("practice_sealed") for m, x in r["models"].items()}
    for m, x in r["models"].items():  # timing stays visible; competence does not
        x["mean_seconds_per_score_by_part"] = {p: {k: v for k, v in rec.items() if k.startswith("mean_seconds")}
                                               for p, rec in sealed[m].items() if p != "differences"}
    (out / "sealed").mkdir(exist_ok=True)
    (out / "sealed" / "practice_readings.json").write_text(json.dumps(sealed, indent=1) + "\n")
    (out / "gate.json").write_text(json.dumps(r, indent=1) + "\n")
    (out / "readout.md").write_text(markdown(r))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n"
                                            for n in ("gate.json", "readout.md", "sealed/practice_readings.json")))
    print(json.dumps({"pass": r["pass"], **{m: x["criteria"] for m, x in r["models"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
