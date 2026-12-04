"""Recompute the lexsem diagnostic's committed metrics from the per-item numbers in data/ and compare them.

    python repro/secondary/lexsem/recompute.py [--quiet]

Runs the study's own frozen analysis, `wf.lexsem_analysis.run` (this repository's main; wf/lexsem_analysis.py,
wf/lexsem_family.py and wf/lexsem_rules.py are byte-identical to the freeze tag lexsem-design-frozen-2026-11-26,
commit 46e255b), twice, each in its own subprocess:

1. as `python -m wf.lexsem_analysis --dir runs/lexsem --stage0-index <stage-0 index>` ran it (CPU job 7365054),
   compared with notes/lexsem_metrics.json.gz;
2. as `scripts/lexsem/sensitivity_gate2.py` ran it (gate 2's first-token mass criterion off, no stage-0 index),
   compared with notes/lexsem_metrics_gate2_off.json.gz.

The score, item, check and stage-0 files the analysis reads are rebuilt in a temporary folder from data/ (see
extract.py for what was kept). Two differences from the original call, neither of which enters any number: the
environment-record check (`require_env`) and the commit check (`--expect-commit`) are skipped, because data/ carries
no environment or commit files (data/SOURCES.json records the commit of every source file instead).

Comparison: every leaf of the committed JSON (numbers, strings, booleans, nulls) is compared with the recomputed one.
A number matches if it is identical, or within a relative difference of 1e-9 (bootstrap sums go through a BLAS matrix
product whose summation order differs between machines, which moves the last bits). One class is reported separately
as ILLCOND instead of MISMATCH: the interval endpoints and undefined-draw count of a bootstrap ratio interval for
which some draws had a denominator of exactly zero (`n_draws_undefined` > 0 in either file); whether a draw's
denominator sums to exactly zero, and hence which draws are dropped, depends on those last bits. The point estimate
of such an interval is still compared. Exit status is non-zero on any MISMATCH or missing/extra key.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"
NOTES = ROOT / "notes"
RTOL = 1e-9
ARMS = ("qwen_plain", "qwen_block", "llama_chat", "qwen4b_plain", "qwen4b_block", "qwen14b_plain", "qwen14b_block",
        "llama3b_chat", "qwen8b_base_plain", "llama8b_base_plain")
TARGETS = {"main": NOTES / "lexsem_metrics.json.gz", "gate2_off": NOTES / "lexsem_metrics_gate2_off.json.gz"}


def read_gz(p: Path) -> list[dict]:
    return [json.loads(x) for x in gzip.open(p, "rt").read().splitlines() if x.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def full_score(r: dict) -> dict:
    scores = {}
    for cond, fmts in r["scores"].items():
        out = {}
        for fmt, s in fmts.items():
            o = {k: v for k, v in s.items() if k != "tok_lp_sum"}
            if "tok_lp_sum" in s:
                o["tok_lp"] = [s["tok_lp_sum"]]  # the analysis only uses sum(tok_lp); sum([x]) == x exactly
            out[fmt] = o
        scores[cond] = out
    return {**r, "scores": scores}


def rebuild(d: Path) -> Path:
    """The run folder as the analysis reads it, from data/."""
    items = []
    for r in read_gz(DATA / "items.jsonl.gz"):
        refs = {k: r[k] for k in ("target_prevalence", "ctrl_prevalence") if k in r}
        items.append({"id": r["id"], "game_id": r["game_id"], "stratum": r["stratum"],
                      "goal_object": r["goal_object_h"], "fewshot_object": r["fewshot_object"],
                      # only the verb is read (wf/lexsem_family.py, by_action: action.split(" ")[0] == "take")
                      "action": "take" if r["action_is_take"] else "other", "references": refs})
    write_jsonl(d / "qwen_plain_items.jsonl", items)
    for arm in ARMS:
        for suffix in ("", "_floor", "_successes"):
            src = DATA / "scores" / f"{arm}{suffix}.jsonl.gz"
            if src.exists():
                write_jsonl(d / f"{arm}{suffix}.jsonl", [full_score(r) for r in read_gz(src)])
        chk = DATA / "checks" / f"{arm}_check.jsonl.gz"
        if chk.exists():
            rows = [{"form": c["form"], "object": c["object_h"], "passed": c["passed"]} for c in read_gz(chk)]
            (d / f"{arm}_check.json").write_text(json.dumps(rows))
    write_jsonl(d / "stage0_index.jsonl", read_gz(DATA / "stage0_index.jsonl.gz"))
    return d


# Each variant is the original entry point's call (wf/lexsem_analysis.py main(); scripts/lexsem/sensitivity_gate2.py
# main()), with require_env=False and no expect_commit.
RUNNER = r"""
import json, math, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from wf import lexsem
from wf import lexsem_analysis as LA
variant, d, out = sys.argv[2], Path(sys.argv[3]), sys.argv[4]
stage0 = str(d / "stage0_index.jsonl")
if variant == "gate2_off":
    LA.MASS_FIRST, LA.MASS_FIRST_GAP = 0.0, math.inf
    stage0 = None
extra = {n: str(d / f"{n}.jsonl") for n in lexsem.ARMS if n not in ("qwen_plain", "qwen_block", "llama_chat")}
floors = {n: str(d / f"{n}_floor.jsonl") for n in lexsem.ARMS}
LA.run(str(d / "qwen_plain.jsonl"), out, block_path=str(d / "qwen_block.jsonl"), llama_path=str(d / "llama_chat.jsonl"),
       B=LA.B_DEFAULT, expect_commit=None, stage0_index=stage0, require_env=False, extra_arms=extra,
       floor_paths=floors)
"""


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{p}.{k}" if p else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{p}[{i}]")
    else:
        yield p, x


def illcond_paths(tree) -> set[str]:
    """Interval endpoints and undefined-draw counts of intervals with n_draws_undefined > 0."""
    out = set()

    def walk(x, p=""):
        if isinstance(x, dict):
            if isinstance(x.get("n_draws_undefined"), int) and x["n_draws_undefined"] > 0:
                for k in ("ci", "basic_ci"):
                    for i in range(len(x.get(k, []))):
                        out.add(f"{p}.{k}[{i}]")
                out.add(f"{p}.n_draws_undefined")
            for k, v in x.items():
                walk(v, f"{p}.{k}" if p else k)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{p}[{i}]")
    walk(tree)
    return out


def same(a, b) -> tuple[bool, float]:
    if type(a) is bool or type(b) is bool or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b, 0.0
    a, b = float(a), float(b)
    if a == b or (math.isnan(a) and math.isnan(b)):
        return True, 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return False, math.inf
    rel = abs(a - b) / max(abs(a), abs(b))
    return rel <= RTOL, rel


def compare(name: str, committed: dict, got: dict, quiet: bool) -> tuple[int, int, int, int, float]:
    ca, ga = dict(leaves(committed)), dict(leaves(got))
    ill = illcond_paths(committed) | illcond_paths(got)
    n = match = n_ill = bad = 0
    maxrel = 0.0
    for k in ca.keys() | ga.keys():
        if k not in ca or k not in ga:
            bad += 1
            print(f"MISMATCH {name}:{k}: {'missing in recomputation' if k not in ga else 'not in committed file'}")
            continue
    for k, v in ca.items():
        if k not in ga:
            continue
        n += 1
        ok, rel = same(v, ga[k])
        if ok:
            match += 1
            maxrel = max(maxrel, rel)
            if not quiet:
                print(f"MATCH {name}:{k} = {v!r}" + (f" (rel diff {rel:.1e})" if rel else ""))
        elif k in ill:
            n_ill += 1
            print(f"ILLCOND {name}:{k}: committed {v!r}, recomputed {ga[k]!r} (interval with zero-denominator draws)")
        else:
            bad += 1
            print(f"MISMATCH {name}:{k}: committed {v!r}, recomputed {ga[k]!r}")
    return n, match, n_ill, bad, maxrel


def headline(m: dict) -> None:
    """Figure 3 and the lexsem rows of Table 2, from the recomputed main metrics."""
    rows = ["name_assert", "name_ignore", "name_elsewhere", "desc_assert", "homonym", "name_use", "name_deny"]
    for arm, ro in (("qwen_plain", "first"), ("qwen_plain", "yn"), ("llama_chat", "yn")):
        c = m[arm][ro]["later"]
        G = c["G"]["estimate"]
        print(f"# Figure 3 cell {arm}/{ro}/later: goal effect G = {G:.4f} nats; mention lift A = "
              f"{c['A']['estimate']:.4f}; reading: {c['single_account_reading']}")
        for r in rows:
            d = c["A"]["numerator_nats"] if r == "name_assert" else c["delta_nats"].get(r)
            if d:
                print(f"#   {r}: {d['estimate']:.4f} nats net of control = {d['estimate'] / G:+.3f} of G "
                      f"(n={d['n_items']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true", help="print only non-matching quantities and the summary")
    a = ap.parse_args()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "lexsem"
        d.mkdir()
        rebuild(d)
        outs = {v: Path(tmp) / f"analysis_{v}.json" for v in TARGETS}
        procs = {v: subprocess.Popen([sys.executable, "-B", "-c", RUNNER, str(ROOT), v, str(d), str(outs[v])],
                                     cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                 for v in TARGETS}
        got = {}
        for v, p in procs.items():
            log = p.communicate()[0]
            if p.returncode != 0:
                print(log)
                raise SystemExit(f"lexsem: analysis variant {v} failed")
            got[v] = json.loads(outs[v].read_text())
    tot = [0, 0, 0, 0]
    maxrel = 0.0
    per = {}
    for v, path in TARGETS.items():
        committed = json.loads(gzip.open(path, "rt").read())
        n, m, ill, bad, mr = compare(path.name, committed, got[v], a.quiet)
        per[v] = (path.name, n, m, ill, bad, mr)
        tot = [x + y for x, y in zip(tot, (n, m, ill, bad))]
        maxrel = max(maxrel, mr)
    headline(got["main"])
    for name, n, m, ill, bad, mr in per.values():
        print(f"# {name}: {n} compared, {m} match (max relative difference among matches {mr:.1e}), "
              f"{ill} ill-conditioned interval values differ, {bad} mismatch")
    print(f"lexsem: {tot[0]} compared, {tot[1]} match (max relative difference {maxrel:.1e}); "
          f"{tot[2]} ill-conditioned interval values not matched (reported as ILLCOND); {tot[3]} mismatch; "
          f"{time.time() - t0:.0f} s")
    sys.exit(1 if tot[3] else 0)


if __name__ == "__main__":
    main()
