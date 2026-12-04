"""Recompute the model-families metrics (waves A and B) from per-item scores, on CPU, and compare them with the
committed metrics files.

Run from the top of the extracted submission:

    python repro/secondary/cross-model/recompute.py

Wave B (notes/families_waveb_metrics_2026-11-26.json) runs the study's own analysis functions from the pinned
snapshot repro/snapshots/families-waveb-0ef4672.tar.gz (the analysis tag families-waveb-deviation-attn-float32-
2026-11-25, commit 0ef4672), extracted to a temporary folder and imported in a subprocess. Wave A
(notes/families_metrics.json) runs the same functions from this repository's wf/ (wf/families.py is unchanged
since the wave A analysis commit ca76bb9). Each worker rebuilds the records the functions read from data/ and
repeats the numeric steps of wf.families.run_families_analysis in the same order; only file reading is replaced
(complete_shards and read_jsonl serve data/, sizes.size_jobs returns the stored list of scored arms).

Not recomputed (they read files that are not per-item scores): the provenance block, the tokenization-gate records,
wave B's environment-check record and its serve2-rescoring gate (token-comparison dumps, GPU records, weight hashes).
The gate's verdict (serve2_rescoring.pass) is taken from the committed file, as the analysis would have read it.

Comparison: every other leaf of the committed file (numbers, strings, booleans, nulls). Numbers match when equal,
both NaN, or within a relative 1e-9: statistics.stdev and math.exp (first_mass, p_success, delta_p) can differ in
the last bit between Python versions and C libraries, so a few wave B quantities differ in the 16th digit. The first-
token pairs (first_tokens) are compared by salted hash, since data/ stores no token text.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = HERE.parents[2]
DATA = HERE / "data"
SNAPSHOT = TOP / "repro" / "snapshots" / "families-waveb-0ef4672.tar.gz"
COMMITTED = {"B": TOP / "notes" / "families_waveb_metrics_2026-11-26.json", "A": TOP / "notes" / "families_metrics.json"}
REL_TOL = 1e-9
SKIP = {"provenance", "tokenization_gate", "serve2_rescoring", "environment_check"}


def tok_hash(key: str) -> str:
    return hashlib.sha256(("tw|" + key).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- worker (runs inside one code version)


def dec(s: str) -> float:
    import numpy as np

    return float(np.float32(s[:-1])) if s.endswith("f") else float(s)


ST: dict = {}


def setup(wave: str, code: str) -> None:
    """Load the study's code and the items, and point its file reading at data/ (in every process)."""
    if code not in sys.path:
        sys.path.insert(0, code)
    from wf import families as fam
    from wf import sizes
    from wf.util import sigmoid

    cfg = json.loads((DATA / f"analysis_config_{wave}.json").read_text())
    primary, successes, arms, game = [], [], {}, {}
    with gzip.open(DATA / "items.csv.gz", "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            t = {"id": r["id"], "game_id": r["game_id"], "history_len": int(r["history_len"]),
                 "determination_reason": "contents_or_open_state" if r["contents_or_open"] == "1" else None,
                 "context_determined": r["context_determined"] == "1",
                 "history_goal_agnostic": r["history_goal_agnostic"] == "1",
                 "true_obs": "Nothing happens." if r["failure"] == "1" else ""}
            (primary if r["role"] == "primary" else successes).append(t)
            arms[r["id"]] = r["arms"].split("|") if r["arms"] else []
            game[r["id"]] = r["game_id"]
    sizes.size_jobs = lambda p, s: [(t, a) for t in p + s for a in arms[t["id"]]]
    cache: dict[str, list[list[dict]]] = {}

    def shards(run: str) -> list[list[dict]]:
        if run not in cache:
            by: dict[int, list[dict]] = {}
            with gzip.open(DATA / "scores" / f"{run}.csv.gz", "rt", newline="") as fh:
                for r in csv.DictReader(fh):
                    a, b = dec(r["lfp"]), dec(r["lfm"])
                    Lf = a - b
                    L = dec(r["L"]) if r["L"] else Lf
                    by.setdefault(int(r["shard"]), []).append(
                        {"transition_id": r["id"], "condition": r["condition"], "model": r["model"], "L": L,
                         "L_first": Lf, "c_hat": Lf - L, "first_mass": math.exp(a) + math.exp(b),
                         "p_success": sigmoid(L), "logp_first_plus": a, "logp_first_minus": b,
                         "first_token_plus": r["ftp"], "first_token_minus": "", "game_id": game.get(r["id"])})
            cache[run] = [by[k] for k in sorted(by)]
        return cache[run]

    def complete_shards(run: str):
        name = Path(run).name
        return [Path("/data") / name / f"shard_{k}" for k in range(len(shards(name)))], []

    def read_jsonl(p: Path):
        return shards(p.parent.parent.name)[int(p.parent.name.split("_")[1])]

    fam.complete_shards = complete_shards
    fam.read_jsonl = read_jsonl
    fam._resolve = lambda r: Path(r)
    spec = getattr(fam, "spec_for", None) or (lambda t: {**fam.MODELS, **fam.REFERENCE}[t])
    ST.update(fam=fam, cfg=cfg, primary=primary, successes=successes, spec=spec, wave=wave, scores={})


def scores(kind: str, tag: str):
    """A model's records on the analysis population, read as run_families_analysis reads them, and what it reports
    about the reading (records dropped / the reference read record)."""
    key = (kind, tag)
    if key not in ST["scores"]:
        fam, cfg, P, Sx = ST["fam"], ST["cfg"], ST["primary"], ST["successes"]
        if kind == "model":
            folders, _ = fam.complete_shards(f"family_score_{tag}")
            s, extra = fam.same_population([x for p in folders for x in fam.read_jsonl(p / "scoring.jsonl")
                                            if x["model"] == tag], P, Sx)
        else:
            s, _, info = fam.reference_scores(cfg["reference" if kind == "ref" else "reference_original"][tag])
            s, info["records_outside_population"] = fam.same_population(s, P, Sx)
            extra = info
        ST["scores"][key] = (s, extra)
    return ST["scores"][key]


def job(task: tuple):
    fam, P, Sx = ST["fam"], ST["primary"], ST["successes"]
    if task[0] == "block":
        _, kind, tag = task
        s, extra = scores(kind, tag)
        return fam.family_block(s, P, Sx, ST["spec"](tag)), extra
    if task[0] == "cmp":
        _, (ka, a), (kb, b) = task
        return fam.compare_models(scores(ka, a)[0], scores(kb, b)[0], P, Sx)
    if task[0] == "alt":  # placement or template check: the native scores against the variant's
        _, tag, run, suffix = task
        folders, _ = fam.complete_shards(run)
        alt = [x for p in folders for x in fam.read_jsonl(p / "scoring.jsonl") if x["model"] == tag + suffix]
        return fam.placement_block(scores("model", tag)[0], alt, P)
    raise ValueError(task)


def worker(wave: str, code: str, out: str) -> None:
    import os
    from concurrent.futures import ProcessPoolExecutor

    setup(wave, code)
    fam, cfg, P, Sx = ST["fam"], ST["cfg"], ST["primary"], ST["successes"]
    models = list(cfg["models"])
    refs = list(cfg.get("reference") or {})
    origs = list(cfg.get("reference_original") or {}) if wave != "A" else []
    # the pairs run_families_analysis compares, in its order
    have = set(models) | set(refs)
    if wave == "A":
        planned = fam.planned_comparisons(models, refs)
        expected, primary_refs = models, refs
    else:
        planned, expected = list(fam.WAVE_B_PLANNED), list(fam.WAVE_B_SHARE_TESTS)
        primary_refs = [r for r in refs if r in fam.REFERENCE_TAGS]
    pairs = [(tag, ref) for tag in models for ref in primary_refs]
    pairs += [(a, b) for a, b in planned if (a, b) not in pairs and a in have and b in have]
    if wave != "A":
        pairs += [(a, b) for a, b in (cfg.get("descriptive_comparisons") or [])
                  if (a, b) not in pairs and a in have and b in have]
    kind = lambda t: "model" if t in models else "ref"
    okind = lambda t: ("orig", t) if t in origs else (kind(t), t)
    tasks = [("block", "model", t) for t in models] + [("block", "ref", t) for t in refs]
    tasks += [("block", "orig", t) for t in origs]
    tasks += [("cmp", (kind(a), a), (kind(b), b)) for a, b in pairs]
    opairs = [(a, b) for a, b in pairs if a in origs or b in origs]
    tasks += [("cmp", okind(a), okind(b)) for a, b in opairs]
    tasks += [("alt", t, run, fam.FIRST_TURN) for t, run in (cfg.get("placement") or {}).items()]
    if wave != "A":
        tasks += [("alt", t, run, fam.NO_PRESERVE) for t, run in (cfg.get("template_checks") or {}).items()]
    # every task is deterministic on its own (each bootstrap and permutation seeds its own generator), so running
    # them in parallel processes gives the same numbers as the analysis's single process
    with ProcessPoolExecutor(max_workers=min(len(tasks), os.cpu_count() or 1), initializer=setup,
                             initargs=(wave, code)) as ex:
        res = dict(zip(tasks, ex.map(job, tasks)))

    # ---- assembled as wf.families.run_families_analysis assembles them ----
    report: dict = {"items": {"n_primary": len(P), "n_successes": len(Sx)},
                    "prediction": fam.PREDICTION if wave == "A" else fam.PREDICTION_B, "formats": fam.FORMATS,
                    "models": {}, "reference": {}, "prediction_check": {}, "placement": {}, "waiting": {},
                    "rules": {"competence": fam.COMPETENCE, "equivalence_factor_R": fam.EQUIVALENCE_FACTOR,
                              "share_margin": fam.SHARE_MARGIN, "R_ratio_max_share_dropped": fam.DROPPED_DRAWS_MAX,
                              "noise_floor_delta_L_nats": fam.NOISE_FLOOR_NATS, "alpha": fam.ALPHA,
                              "primary_metrics": list(fam.PRIMARY_METRICS),
                              "secondary_metrics": list(fam.SECONDARY_METRICS)}}
    if wave != "A":
        report["wave"] = wave
    for t in models:
        block, dropped = res[("block", "model", t)]
        block["records_outside_population"] = dropped
        report["models"][t] = block
        report["prediction_check"][t] = fam.prediction_check(block)
    for t in refs:
        block, info = res[("block", "ref", t)]
        report["reference"][t] = {**block, "read": info}
    if wave != "A":
        report["environment_sensitivity"] = {t: fam.environment_sensitivity(report["reference"][t],
                                                                             res[("block", "orig", t)][0])
                                             for t in origs if t in report["reference"]}
    report["comparisons"] = {f"{a} vs {b}": res[("cmp", (kind(a), a), (kind(b), b))] for a, b in pairs}
    report["primary_family"] = fam.primary_family({**report["models"], **report["reference"]}, expected,
                                                  report["comparisons"], planned)
    committed = json.loads(COMMITTED[wave].read_text())
    if wave != "A":
        # not recomputed: the serve2 gate reads token dumps, GPU records and weight hashes; its verdict is taken as
        # committed, exactly as the analysis then used it
        gate_pass = committed["serve2_rescoring"]["pass"]
        report["serve2_rescoring"] = {"pass": gate_pass}
        report["comparisons_original_environment"] = {f"{a} vs {b}": res[("cmp", okind(a), okind(b))]
                                                      for a, b in opairs}
        fam.apply_environment_gate(report["primary_family"], gate_pass)
        report["environment_dependent_pairs"] = fam.environment_dependent_pairs(report)
    for t, run in (cfg.get("placement") or {}).items():
        report["placement"][t] = {**res[("alt", t, run, fam.FIRST_TURN)], "run": run}
        if wave != "A":
            report["placement"][t]["one_fifth_rule"] = {fmt: fam.one_fifth_rule(report["placement"][t], fmt)
                                                        for fmt in ("yes_no", "two_candidate")}
    if wave != "A":
        report["template_checks"] = {}
        for t, run in (cfg.get("template_checks") or {}).items():
            block = res[("alt", t, run, fam.NO_PRESERVE)]
            report["template_checks"][t] = {**block, "run": run, "variant": "preserve_thinking=False",
                                            "one_fifth_rule": {fmt: fam.one_fifth_rule(block, fmt)
                                                               for fmt in ("yes_no", "two_candidate")}}
        report["b3_fallback"] = fam.b3_fallback(report["models"], {t: scores("model", t)[0] for t in models}, P, Sx)
        report["amendments"] = {"review": "notes/families_waveb_review1.md", "pair_caveat": fam.PAIR_CAVEAT,
                                "qwen3_size_series": fam.QWEN3_SIZE_SERIES, "b1_readings": fam.B1_READINGS,
                                "b3_fallback": fam.B3_FALLBACK, "run_order": list(fam.RUN_ORDER_B),
                                "serve2_rescoring": fam.RESCORE_AMENDMENT}
        report["predictions_b"] = fam.waveb_predictions(report, bool(gate_pass))
    Path(out).write_text(json.dumps(report, sort_keys=True, default=str))


# ---------------------------------------------------------------- comparison


def normalise(x, key: str = ""):
    """JSON round trip (tuples to lists, int keys to str), and first-token pairs keyed by their salted hash."""
    if isinstance(x, dict):
        if key == "first_tokens":
            out = {}
            for k, v in x.items():
                h = k.split(" vs ")[0].strip("'") if k.endswith(" vs ''") and len(k) == 20 else tok_hash(k)
                out[h] = v
            return out
        return {str(k): normalise(v, str(k)) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [normalise(v) for v in x]
    return x


def compare(committed, got, path: str, lines: list, stats: dict) -> None:
    if isinstance(committed, dict):
        for k, v in committed.items():
            if k in SKIP:
                continue
            if not isinstance(got, dict) or k not in got:
                lines.append(f"MISMATCH {path}.{k}: committed {json.dumps(v)[:80]} / recomputed: missing")
                stats["n"] += 1
                stats["bad"] += 1
                continue
            compare(v, got[k], f"{path}.{k}", lines, stats)
        return
    if isinstance(committed, list):
        if not isinstance(got, list) or len(got) != len(committed):
            lines.append(f"MISMATCH {path}: committed {committed!r} / recomputed {got!r}")
            stats["n"] += 1
            stats["bad"] += 1
            return
        for i, (a, b) in enumerate(zip(committed, got)):
            compare(a, b, f"{path}[{i}]", lines, stats)
        return
    stats["n"] += 1
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if num(committed) and num(got):
        a, b = float(committed), float(got)
        if a == b or (a != a and b != b):
            stats["exact"] += 1
            lines.append(f"MATCH {path} = {committed!r}")
            return
        rel = abs(a - b) / max(abs(a), abs(b))
        if rel <= REL_TOL:
            stats["max_rel"] = max(stats["max_rel"], rel)
            lines.append(f"MATCH {path} = {committed!r} (recomputed {got!r}, relative difference {rel:.1e})")
            return
        stats["bad"] += 1
        lines.append(f"MISMATCH {path}: committed {committed!r} / recomputed {got!r}")
        return
    if committed == got and type(committed) is type(got):
        stats["exact"] += 1
        lines.append(f"MATCH {path} = {json.dumps(committed)[:60]}")
    else:
        stats["bad"] += 1
        lines.append(f"MISMATCH {path}: committed {json.dumps(committed)[:80]} / recomputed {json.dumps(got)[:80]}")


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], sys.argv[4])
        return 0
    t0 = time.time()
    total = {"n": 0, "bad": 0, "exact": 0, "max_rel": 0.0}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with tarfile.open(SNAPSHOT) as tf:
            try:
                tf.extractall(tmp, filter="data")
            except TypeError:  # Python before 3.12 without the filter argument
                tf.extractall(tmp)
        code = {"B": str(tmp / "families-waveb-0ef4672"), "A": str(TOP)}
        for wave, label in (("B", "wave B, snapshot families-waveb-0ef4672"), ("A", "wave A, main wf/")):
            out = tmp / f"recomputed_{wave}.json"
            subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--worker", wave, code[wave], str(out)],
                           check=True, cwd=tmp)
            committed = json.loads(COMMITTED[wave].read_text())
            got = normalise(json.loads(out.read_text()))
            committed = normalise(committed)
            lines: list[str] = []
            st = {"n": 0, "bad": 0, "exact": 0, "max_rel": 0.0}
            compare(committed, got, COMMITTED[wave].name, lines, st)
            print("\n".join(lines))
            print(f"cross-model {label}: {st['n']} compared, {st['n'] - st['bad']} match "
                  f"({st['exact']} exactly; max relative difference {st['max_rel']:.1e})")
            for k in ("n", "bad", "exact"):
                total[k] += st[k]
            total["max_rel"] = max(total["max_rel"], st["max_rel"])
    print(f"cross-model: {total['n']} compared, {total['n'] - total['bad']} match "
          f"(max relative difference {total['max_rel']:.1e}; {time.time() - t0:.0f} s)")
    return 1 if total["bad"] else 0


if __name__ == "__main__":
    sys.exit(main())
