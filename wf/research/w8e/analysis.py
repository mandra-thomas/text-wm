"""W8e analysis and automatic report (notes/research/W8e_design.md, sections 6 to 8). CPU.

    python -m wf.research.w8e.analysis --root W8E_RUN --refs W8D_RUN/refs --train-gate W8D_RUN/train_gate.json \
        --commit SHA --out W8E_RUN/analysis

W8E_RUN holds lm1B/ and lm7B/ (ARM/seedK/{with,without,removed,iso_with,iso_without}.jsonl.gz, DONE, check.json).
The oracle is W8d's reference for the same episodes (paired by episode hash; a model whose runs do not match it is
dropped and listed). The unit of replication is the training seed. Nothing missing is imputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from wf.research.w8c import analysis as A          # W8c's frozen functions (test, readings, loaders), unchanged
from wf.research.w8e.core import MODES

SEEDS = list(range(3, 9))
ARMS = ("P", "PR")
SIZES = ("1B", "7B")
MARGIN = 2.0
MIN_SEEDS = 5
INCOMPETENT_1B = {("PR", 8)}                       # B2's frozen dynamics check (W8c's B2_INCOMPETENT)
KINDS = ("retry", "locked", "elsewhere", "other")


def kinds(recs: list) -> dict:
    out = {k: 0.0 for k in KINDS}
    for r in recs:
        for k in r.get("settled_take_kinds") or []:
            out[k] = out.get(k, 0.0) + 1.0 / len(recs)
    return out


def summary(R: dict, ref: list) -> dict:
    """One model: the five runs and the oracle on the same episodes. Points of expected (and realised) success."""
    x = {m: 100 * A.col(R[m], "xsuccess") for m in MODES}
    y = {m: 100 * A.col(R[m], "success") for m in MODES}
    xo = 100 * A.col(ref, "xsuccess")
    out = {"n": len(ref), "line_cost": float((x["without"] - x["with"]).mean()),
           "h_iso": float((x["iso_without"] - x["iso_with"]).mean()),
           "h_iso_sd": float((x["iso_without"] - x["iso_with"]).std(ddof=1)) if len(ref) > 1 else 0.0,
           "h_dep": float((x["removed"] - x["with"]).mean()),
           "h_iso_realised": float((y["iso_without"] - y["iso_with"]).mean()),
           "h_dep_realised": float((y["removed"] - y["with"]).mean()),
           "line_cost_realised": float((y["without"] - y["with"]).mean()),
           "xs_oracle": float(xo.mean())}
    for m in MODES:
        out[f"regret_{m}"] = float((xo - x[m]).mean())
        out[f"settled_{m}"] = float(A.col(R[m], "n_strict_settled_take").mean())
        out[f"kinds_{m}"] = kinds(R[m])
    out["decision_change_iso"] = float(np.mean([a["actions"] != b["actions"] for a, b in zip(R["iso_with"], R["iso_without"])]))
    return out


def collect(root: Path, refs: Path, head: str | None, problems: list) -> dict:
    U = {}
    for size in SIZES:
        for arm in ARMS:
            for s in SEEDS:
                d = root / f"lm{size}" / arm / f"seed{s}"
                label = f"{size} {arm} seed {s}"
                if not A.unit_ok(d, head, label, problems):
                    continue
                R = {m: A.load_gz(d / f"{m}.jsonl.gz") for m in MODES}
                ref = A.load_gz(refs / "b2" / f"seed{s}" / "oracle_thr_w8.jsonl.gz")     # W8c's reference layout
                if ref is None or any(v is None for v in R.values()):
                    problems.append(f"{label}: a run file or the oracle reference is missing; dropped")
                    continue
                if not all(A.same_eps(v, ref) for v in R.values()):
                    problems.append(f"{label}: episodes differ from the oracle reference; dropped")
                    continue
                U[(size, arm, s)] = summary(R, ref)
    return U


def excluded(train_gate: dict | None) -> set:
    ex = set(("1B",) + k for k in INCOMPETENT_1B)
    runs = (train_gate or {}).get("runs") or {}
    for arm in ARMS:
        for s in SEEDS:
            if not (runs.get(f"{arm}/seed{s}") or {}).get("competent"):
                ex.add(("7B", arm, s))
    return ex


def _g(U, size, arm, s, f):
    v = U.get((size, arm, s))
    return None if v is None or v.get(f) is None else float(v[f])


def scale_pairs(U, ex, f, arm="P") -> list:
    out = []
    for s in SEEDS:
        if ("1B", arm, s) in ex or ("7B", arm, s) in ex:
            continue
        a, b = _g(U, "1B", arm, s, f), _g(U, "7B", arm, s, f)
        if a is not None and b is not None:
            out.append((s, a - b))
    return out


def arm_pairs(U, ex, size, f) -> list:
    out = []
    for s in SEEDS:
        if (size, "P", s) in ex or (size, "PR", s) in ex:
            continue
        a, b = _g(U, size, "P", s, f), _g(U, size, "PR", s, f)
        if a is not None and b is not None:
            out.append((s, a - b))
    return out


def own(U, ex, size, arm, f) -> list:
    return [(s, _g(U, size, arm, s, f)) for s in SEEDS if (size, arm, s) not in ex and _g(U, size, arm, s, f) is not None]


def within(r: dict) -> bool:
    return bool(r.get("ci90") and -MARGIN <= r["ci90"][0] and r["ci90"][1] <= MARGIN)


def read(r: dict, min_seeds: int = 2) -> str:
    """W8c's reading with p_holm = p (a single primary test; secondaries unadjusted)."""
    if r["n"] < min_seeds:
        return "not computed"
    return A.reading(dict(r, p_holm=r.get("p") if r.get("p") is not None else 1.0, min_seeds=min_seeds), MARGIN)


def primary(U: dict, ex: set) -> dict:
    """T1: P's isolated settled-route harm, 1B minus 7B (design section 6)."""
    t = A.test(scale_pairs(U, ex, "h_iso"), MIN_SEEDS)
    t["p_holm"] = t.get("p") if t.get("p") is not None else 1.0
    t["margin"] = MARGIN
    base = "not computed" if t["n"] < MIN_SEEDS else A._reading(t, MARGIN)
    seeds = set(t.get("seeds", []))
    on = lambda pairs: [(s, v) for s, v in pairs if s in seeds]  # noqa: E731
    rep = A.test(on(own(U, ex, "1B", "P", "h_iso")), 2)
    rep["present"] = bool(rep.get("ci95") and rep["ci95"][0] > 0)
    reg = A.test(on(scale_pairs(U, ex, "regret_iso_with")), 2)
    gap = A.test(on(scale_pairs(U, ex, "regret_iso_without")), 2)
    gap["within_margin"] = within(gap)
    t["harm_1B"], t["regret_contrast"], t["gap_without_line"] = rep, reg, gap
    suffix = ""
    if base != "not computed":
        if base.startswith("difference (positive)") and not (reg.get("ci95") and reg["ci95"][0] > 0):
            suffix += ("; but the isolated planner's cost with the line is not shown lower at 7B: the harm may be "
                       "smaller because the 7B settled predictions without the line cost more, not because the "
                       "line costs less")
        if base.startswith("difference (negative)") and not (reg.get("ci95") and reg["ci95"][1] < 0):
            suffix += ("; but the isolated planner's cost with the line is not shown higher at 7B: the harm may be "
                       "larger because the 7B settled predictions without the line cost less")
        suffix += ("; the sizes' settled predictions without the line do not differ in cost" if gap["within_margin"]
                   else "; the sizes' settled predictions without the line are not shown to match in cost")
        if not rep["present"]:
            base = "not interpretable (no isolated settled-route harm shown at 1B on these seeds): " + base
    sign = "seeds disagree in sign; " if t.get("seeds_disagree_in_sign") and t["n"] >= MIN_SEEDS else ""
    t["reading"] = sign + base + suffix
    return t


SECONDARY = {
    "Deployed settled-route harm (removed minus with), P, 1B minus 7B": ("scale", "h_dep", "P"),
    "Isolated harm on realised success, P, 1B minus 7B": ("scale", "h_iso_realised", "P"),
    "Whole line cost, P, 1B minus 7B (compare W8d's S3)": ("scale", "line_cost", "P"),
    "Isolated settled retry takes per episode with the line, P, 1B minus 7B": ("scale_kind", "retry", "P"),
    "Isolated settled locked-box takes per episode with the line, P, 1B minus 7B": ("scale_kind", "locked", "P"),
    "Isolated harm, P minus PR, 1B": ("arm", "h_iso", "1B"),
    "Isolated harm, P minus PR, 7B": ("arm", "h_iso", "7B"),
    "Deployed settled-route harm, P minus PR, 1B": ("arm", "h_dep", "1B"),
    "Deployed settled-route harm, P minus PR, 7B": ("arm", "h_dep", "7B"),
}


def secondary(U: dict, ex: set) -> dict:
    out = {}
    for name, (kind, f, x) in SECONDARY.items():
        if kind == "scale":
            pairs = scale_pairs(U, ex, f, x)
        elif kind == "arm":
            pairs = arm_pairs(U, ex, x, f)
        else:
            pairs = []
            for s in SEEDS:
                if ("1B", x, s) in ex or ("7B", x, s) in ex:
                    continue
                a, b = U.get(("1B", x, s)), U.get(("7B", x, s))
                if a and b:
                    pairs.append((s, a["kinds_iso_with"][f] - b["kinds_iso_with"][f]))
        r = A.test(pairs, 2)
        r["reading"] = read(r)
        out[name] = r
    out["own"] = {}
    for size in SIZES:
        for arm in ARMS:
            for f in ("h_iso", "h_dep", "line_cost", "regret_iso_with", "regret_iso_without", "regret_with",
                      "regret_without", "settled_iso_with", "settled_with", "settled_removed", "decision_change_iso"):
                r = A.test(own(U, ex, size, arm, f), 2)
                if f in ("h_iso", "h_dep", "line_cost"):
                    r["reading"] = read(r)
                out["own"][f"{size}|{arm}|{f}"] = r
    return out


def analyse(root: Path, refs: Path, train_gate: Path | None, head: str | None) -> dict:
    problems: list = []
    tg = A.read_json(train_gate) if train_gate else None
    ex = excluded(tg)
    U = collect(root, refs, head, problems)
    return {"commit": head, "gates": {s: A.read_json(root / f"lm{s}" / "gate.json") for s in SIZES},
            "excluded": sorted("|".join(map(str, k)) for k in ex), "problems": problems,
            "primary": primary(U, ex), "secondary": secondary(U, ex),
            "per_model": {"|".join(map(str, k)): v for k, v in U.items()}, "counts": {"models": len(U)},
            "bases": {"1B": "allenai/OLMo-2-0425-1B (B2's adapters)",
                      "7B": "allenai/OLMo-2-1124-7B at 7df9a825 (W8d's adapters)"}}


def ci(r, d=1) -> str:
    if not r or r.get("n", 0) < 2 or "ci95" not in r:
        return "n/a" if not r or r.get("estimate") is None else f"{r['estimate']:+.{d}f} (n={r.get('n')})"
    return f"{r['estimate']:+.{d}f} ({r['ci95'][0]:+.{d}f} to {r['ci95'][1]:+.{d}f})"


def report(M: dict) -> str:
    L = []
    w = L.append
    w("# W8e automatic report: does the 7B models' smaller settled-retry distortion reduce planning harm?\n")
    w(f"Written {M.get('written', {}).get('time')} by job {M.get('written', {}).get('slurm_job')}, commit {M['commit']}. "
      "Design: notes/research/W8e_design.md.\n")
    w("**Isolated settled-route harm**: expected success (points) of a threshold planner that is exact except on "
      "settled-failing goal takes, where it uses the model's prediction without the task line, minus the same planner "
      "using the model's prediction with the line. **Deployed settled-route harm**: the model's full predictions with "
      "the line, with its neutral-line predictions substituted on settled-failing goal takes, minus the model with the "
      "line everywhere. Unit of replication: the training seed; every comparison is paired by episode.\n")
    g = M["gates"]
    w(f"Gates: 1B {(g.get('1B') or {}).get('pass')}, 7B {(g.get('7B') or {}).get('pass')}. Excluded runs: "
      f"{', '.join(M['excluded']) or 'none'}.\n")
    t = M["primary"]
    w("## Primary test (confirmatory, single test, margin 2 points)\n")
    w("| Test | Estimate (95% interval) | 90% interval | Seeds | p | Sign-flip p | Reading |")
    w("|---|---|---|---|---|---|---|")
    c90 = f"{t['ci90'][0]:+.1f} to {t['ci90'][1]:+.1f}" if t.get("ci90") else "n/a"
    p = f"{t['p']:.4f}" if t.get("p") is not None else "n/a"
    sf = f"{t['p_sign_flip']:.3f}" if t.get("p_sign_flip") is not None else "n/a"
    w(f"| T1. Isolated settled-route harm of the privileged-data models, 1B minus 7B | {ci(t)} | {c90} | {t['n']} "
      f"({t.get('seeds')}) | {p} | {sf} | {t['reading']} |")
    w(f"\nPrecondition, the 1B models' isolated harm: {ci(t['harm_1B'])}. Regret contrast (isolated planner's cost with "
      f"the line against the oracle, 1B minus 7B): {ci(t['regret_contrast'])}. Without the line: "
      f"{ci(t['gap_without_line'])}.\n")
    w("## Secondary (pre-specified, unadjusted)\n")
    w("| Quantity | Estimate (95% interval) | Seeds | Reading |")
    w("|---|---|---|---|")
    for k, r in M["secondary"].items():
        if k != "own":
            w(f"| {k} | {ci(r, 2)} | {r['n']} | {r['reading']} |")
    w("\n## Per size and arm (means over included seeds)\n")
    w("| Size | Arm | Isolated harm | Deployed harm | Line cost | Settled takes per episode: isolated with / without the line, deployed with the line | Regret: isolated with / without |")
    w("|---|---|---|---|---|---|---|")
    o = M["secondary"]["own"]
    for size in SIZES:
        for arm in ARMS:
            k = f"{size}|{arm}|"
            w(f"| {size} | {arm} | {ci(o[k + 'h_iso'])} | {ci(o[k + 'h_dep'])} | {ci(o[k + 'line_cost'])} | "
              f"{ci(o[k + 'settled_iso_with'], 3)} / n/a / {ci(o[k + 'settled_with'], 3)} | "
              f"{ci(o[k + 'regret_iso_with'])} / {ci(o[k + 'regret_iso_without'])} |")
    w("\n## Models not used\n")
    w("\n".join(f"- {x}" for x in M["problems"]) or "none")
    w("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--refs", required=True, help="W8d's run1/refs")
    ap.add_argument("--train-gate", default=None)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    M = analyse(Path(a.root), Path(a.refs), Path(a.train_gate) if a.train_gate else None, a.commit)
    M["written"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    files = {"metrics.json": json.dumps(M, indent=1, default=str), "W8e_report.md": report(M)}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v.encode()).hexdigest()}  {k}\n" for k, v in files.items())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        tmp = out / f".{k}.tmp{os.getpid()}"
        tmp.write_text(v)
        os.replace(tmp, out / k)
    print(files["SHA256SUMS"])


if __name__ == "__main__":
    main()
