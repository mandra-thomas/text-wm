"""TextCraft round 3: recompute notes/textcraft_r3_metrics.json from data/r3_* with the study's own analysis code.

Run from the repository's top level:  python repro/secondary/textcraft/r3.py

Code: the analysis tag textcraft-r3-deviation-g2a-2026-11-26 (commit f0ac203), from
repro/snapshots/textcraft-r3-f0ac203.tar.gz, extracted to a temporary folder and put first on sys.path (main's wf is
never imported here). The function run is wf.textcraft.r3_analysis.analyse(...) itself, with the environment check
built by its own envcheck_block / golden_tokens_check / environment_status, exactly as run_textcraft_r3_analysis
calls them; the 20,000-draw bootstraps and sign flips use the code's own seeds and counts.

The records carry no text. Where the code reads text, data/r3_records.jsonl.gz holds what the study's own functions
derived from it (extract_r3.py), and these names are replaced for the run (each is looked up at call time):
  r2.item_hash               -> the record's stored hash (every score's hash was checked against it at extraction)
  r2.two_item_partner_done   -> the stored flag
  r2_analysis.overlap_kind   -> the stored label (object name against goal name)
  r2_analysis.parent_subset  -> the stored label (strict / word_only / full_name)
  r2_heuristics.features     -> the stored 0/1 predictions of the text heuristics H1, H2, H6, H9, H2andH9
  checker.displayed_outputs  -> {"c"}: each missing input is stored as "c" (a displayed recipe line makes it) or "r"
  r3_gates.job_gpus          -> each shard's job GPU lists from data/r3_shards.json
The goal and partner names are replaced by tokens that sort in the same order (the two-item line's order).
Inputs the run read from gate records and git on the cluster (model states, Gemma slot, refusals) are not in data/:
they are the constants GATE_INPUTS below, and the output keys that only echo them or report provenance are listed in
NOT_COMPARED.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"
SNAP = ROOT / "repro/snapshots/textcraft-r3-f0ac203.tar.gz"
COMMITTED = ROOT / "notes/textcraft_r3_metrics.json"
R2_METRICS = ROOT / "notes/textcraft_r2_metrics.json"  # what the run read as round 2's filed analysis (sha checked)

# Read by run_textcraft_r3_analysis from the cluster's gate records and git (textcraft_r3_analysis_dg2, 2026-11-27):
# every model "scored", Gemma slot gemma4-12b-it, no family refused, no provenance problem.
GATE_INPUTS = {"gemma": "gemma4-12b-it", "refused": {}, "xproblems": {"gemma4-e4b-it": []},
               "state": {"state": "scored"}}
CFG = {"b3_old_scores": None, "gemma_core": None, "manifest": "wf/textcraft/data/r2_manifest.json",
       "r2_runs_root": None, "run_id": "textcraft_r3_analysis_dg2"}
REL_TOL = 1e-9  # numeric leaves whose last bits depend on set iteration order (see the comparison below)
NOT_COMPARED = {
    "/gemma_slot": "read from the filed smoke and float32-attention records on the cluster (an input, not recomputed)",
    "/declared_not_run": "read from gate files on the cluster (an input)",
    "/model_states": "read from gate files on the cluster (an input: GATE_INPUTS)",
    "/provenance_problems": "job commits, GPUs and git state of the run folders (provenance, not data)",
    "/round2_analysis_read/status_line": "first line of round 2's STATUS.md on the cluster (not in the repository)",
    "/freeze_commit": "git tag lookup on the cluster",
    "/deviation_t1": "job commits of the thinking and r3x shards (provenance)",
    "/deviation_g2": "job commits and float32-attention records of the D-G2 runs (provenance)",
}


def gz_text(p: Path) -> str:
    return gzip.decompress(p.read_bytes()).decode("utf-8")


def main() -> int:
    t0 = time.time()
    tmp = tempfile.TemporaryDirectory()
    with tarfile.open(SNAP) as tf:
        tf.extractall(tmp.name, filter="data")
    code = Path(tmp.name) / "textcraft-r3-f0ac203"
    sys.path.insert(0, str(code))
    sys.path.insert(1, str(HERE))
    import _compare as _cmp  # noqa: E402
    from _compare import compare  # noqa: E402
    from wf import families as FAM
    from wf.textcraft import checker as K
    from wf.textcraft import r2 as R
    from wf.textcraft import r2_analysis as A
    from wf.textcraft import r3 as R3
    from wf.textcraft import r3_analysis as X
    from wf.textcraft import r3_gates as G
    assert str(Path(X.__file__).resolve()).startswith(str(code.resolve())), X.__file__

    # ---- records, with order-preserving tokens in place of names ----
    raw = [json.loads(x) for x in gz_text(DATA / "r3_records.jsonl.gz").splitlines() if x]
    records, by_id = [], {}
    for d in raw:
        first = d["goal_sorts_first"]
        r = {"id": d["id"], "pair_id": d["pair_id"], "kind": d["kind"], "population": d["population"],
             "role": d["role"], "failure_class": d["failure_class"], "length_bin": d["length_bin"],
             "arms": d["arms"], "fit_measures": d["fit_measures"], "item_hash": d["item_hash"],
             "goal": f"{0 if first else 1}|{d['id']}", "partner": f"{1 if first else 0}|{d['id']}",
             "object": f"object|{d['id']}", "parent": f"parent|{d['id']}", "recipe_lines": [],
             "both_task_line": "two-item line" if d["has_both_task_line"] else None,
             "short_inputs": [{"name": k} for k in d["short_inputs_made_by_display"]]}
        if d["parent_rule"] is not None:
            r["parent_rule"] = d["parent_rule"]
        records.append(r)
        by_id[d["id"]] = d
    overlap = {f"object|{d['id']}": d["overlap_kind"] for d in raw}
    R.item_hash = lambda rec, shots=None: rec["item_hash"]
    R.two_item_partner_done = lambda rec: by_id[rec["id"]]["two_item_partner_done"]
    A.overlap_kind = lambda obj, goal: overlap[obj]
    A.parent_subset = lambda rec: by_id[rec["id"]]["parent_subset"]
    K.displayed_outputs = lambda lines: {"c"}
    from wf.textcraft import r2_heuristics as H
    H.features = lambda rec: dict(by_id[rec["id"]]["heuristics"])
    shard_gpus = json.loads((DATA / "r3_shards.json").read_text())
    G.job_gpus = lambda folder: shard_gpus[Path(folder).parent.name][int(Path(folder).name)]["job_gpus"]

    # ---- scores ----
    models = {f"score:{t}": t for t in list(R3.core_tags()) + list(R3.EXTENSION)}
    for t in R3.ENVCHECK_MODELS:
        models[f"rescore:{t}"] = t  # the run saves them as <tag>-serve2 and reads them under <tag> (old_scores)
        models[f"envcheck:{t}"] = t + R3.ENVCHECK_SUFFIX
        models[f"r2old:{t}"] = t
    models.update({"placement": "gemma4-12b-it" + FAM.FIRST_TURN, "nopreserve": "qwen3.8-27b" + FAM.NO_PRESERVE,
                   "think": R3.THINK_TAG, "r3x:gemma4-e4b-it": "gemma4-e4b-it"})
    think_rows = {}
    for row in csv.DictReader(io.StringIO(gz_text(DATA / "r3_think.csv.gz"))):
        think_rows[(int(row["shard"]), int(row["rec"]), row["arm"])] = row
    runs: dict[str, list[tuple[int, dict]]] = {k: [] for k in models}
    for row in csv.DictReader(io.StringIO(gz_text(DATA / "r3_scores.csv.gz"))):
        key, shard, rec = row["run"], int(row["shard"]), raw[int(row["rec"])]
        s = {"model": models[key], "transition_id": rec["id"], "condition": row["arm"], "L": float(row["L"]),
             "item_hash": rec["item_hash"]}
        for f in ("logp_first_plus", "logp_first_minus", "logp_plus", "logp_minus"):
            if row[f]:
                s[f] = float(row[f])
        if row["logp_first_plus"] and not row["logp_first_minus"]:  # stored as the difference (extract_r3.py)
            s["logp_first_minus"] = 0.0
        if key == "think":
            t = think_rows[(shard, int(row["rec"]), row["arm"])]
            s.update({"forced": bool(int(t["forced"])), "forced_reason": t["forced_reason"] or None,
                      "n_new_tokens": int(t["n_new_tokens"]), "mentions_goal_word": bool(int(t["mentions_goal_word"])),
                      "mentions_crafted_item": bool(int(t["mentions_crafted_item"])), "boundary_ok": bool(int(t["boundary_ok"]))})
        runs[key].append((shard, s))
    flat = lambda k: [s for _sh, s in runs[k]]  # noqa: E731

    gemma = GATE_INPUTS["gemma"]
    tags = list(R3.core_tags(gemma)) + list(R3.EXTENSION)
    scores = {t: flat(f"score:{t}") for t in tags}
    formats = {}
    for name, (model, suffix) in (("placement", ("gemma4-12b-it", FAM.FIRST_TURN)),
                                  ("nopreserve", ("qwen3.8-27b", FAM.NO_PRESERVE))):
        scores[model + suffix] = flat(name)
        formats[name] = (model, model + suffix)
    states = {t: dict(GATE_INPUTS["state"]) for t in tags}

    # ---- the environment check, as run_textcraft_r3_analysis builds it ----
    def by_shard(key: str) -> list[tuple[Path, list[dict]]]:
        out: dict[int, list[dict]] = {}
        for sh, s in runs[key]:
            out.setdefault(sh, []).append(s)
        return [(Path(key) / str(sh), out[sh]) for sh in sorted(out)]
    gdir = code / "wf/textcraft/data"
    load = lambda f: json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}  # noqa: E731
    environment = {"models": {}, "tokens": {}}
    for t in R3.ENVCHECK_MODELS:
        environment["models"][t] = X.envcheck_block(by_shard(f"r2old:{t}"), by_shard(f"envcheck:{t}"), t, records,
                                                    G.shard_gpu, unobtainable=False)
        environment["tokens"][t] = X.golden_tokens_check(load(gdir / "r3_chat_golden.json"), load(gdir / "r2_chat_golden.json"), t)
    environment["status"] = X.environment_status(environment["models"], environment["tokens"])
    environment["pass"] = environment["status"] == "pass"
    source = X.b3_source(environment["status"], CFG)
    old_scores = {}
    if source == "rescore":
        for old, _new in R3.pairs(gemma):
            old_scores[old] = [{**s, "model": old} for s in flat(f"rescore:{old}")]
    elif source == "round2":
        raise SystemExit("environment check passed: round 2's full scores would be needed (not in data/)")
    assert hashlib.sha256(R2_METRICS.read_bytes()).hexdigest() == json.loads(COMMITTED.read_text())["round2_analysis_read"]["metrics_sha256"]
    r2 = X.read_round2(R2_METRICS)
    xscores = {"gemma4-e4b-it": flat("r3x:gemma4-e4b-it")}
    metrics = X.analyse(records, None, scores, CFG, r2, old_scores, environment, flat("think"), formats, states, gemma,
                        GATE_INPUTS["refused"], xscores, GATE_INPUTS["xproblems"])
    metrics["environment_rule"] = G.rule_fingerprint()
    metrics["round2_analysis_read"] = {"metrics_sha256": hashlib.sha256(R2_METRICS.read_bytes()).hexdigest()}

    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    for p, why in NOT_COMPARED.items():
        print(f"NOTCOMPARED r3{p}: {why}")
    # Exact comparison first (_compare.compare); a numeric leaf that differs only in the last bits (relative difference
    # at most REL_TOL) is then counted as a match within tolerance and printed as MATCH_TOL. Such leaves are sums or
    # standard deviations taken in the iteration order of a Python set of (record id, arm) keys (e.g.
    # envcheck_block's `pairs`), which depends on the process's string-hash seed, so their last bits are not fixed.
    lines: list[str] = []
    n, m, worst = compare("r3", metrics, committed, skip_prefixes=tuple(NOT_COMPARED), out=lines.append)
    rec_leaves = dict(_cmp.leaves(_cmp.roundtrip(metrics)))
    com_leaves = dict(_cmp.leaves(committed))
    tol = 0
    for line in lines:
        if line.startswith("MISMATCH r3/"):
            path = line.split(" ", 2)[1][len("r3"):]
            a, b = rec_leaves.get(path), com_leaves.get(path)
            if _cmp._num(a) and _cmp._num(b) and _cmp.reldiff(a, b) <= REL_TOL:
                line = f"MATCH_TOL r3{path} relative difference {_cmp.reldiff(a, b):.3g} (recomputed={a!r} committed={b!r})"
                tol += 1
        print(line)
    print(f"r3: {n} compared, {m} exact, {tol} within relative {REL_TOL:g}, {n - m - tol} mismatched; "
          f"max relative difference {worst:.3g}; runtime {time.time() - t0:.0f} s")
    print(f"SUMMARY r3 {n} {m + tol} {worst:.3g}")
    tmp.cleanup()
    return 0 if n == m + tol else 1


if __name__ == "__main__":
    sys.exit(main())
