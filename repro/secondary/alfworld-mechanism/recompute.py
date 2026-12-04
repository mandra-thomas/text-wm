"""Recompute the ALFWorld mechanism studies' committed metrics from per-item scores, on a CPU.

    python repro/secondary/alfworld-mechanism/recompute.py

Run from the top of the repository (or the extracted submission ZIP). Needs Python 3.11 with numpy, scipy and PyYAML
(repro/requirements-rq2.txt); no GPU, no network. Compares, value by value:

1. notes/mech_metrics.json           mechanism diagnostic (facts / rules notes, state, rule and precondition
                                     questions, agent preference): wf.mech._model_block, as run_mech_analysis calls it
2. notes/mechanism2_metrics.json     mechanism battery 2 (frozen): the body of wf.mech2.run_mech2_analysis (integrity
                                     check, model_block, fewshot_overlap, knowledge_split, cross-model share)
3. notes/mechanism2_dx_metrics.json  the battery's post hoc deep-dive: scripts/mech2_dx.py, run unchanged in a
                                     subprocess on score files rebuilt from data/

All analysis code is this repository's own (main); none is reimplemented. The items (games, steps, task lines,
actions, histories) come from repro/rq2-headline-inputs.tar.gz, unpacked into a temporary folder; the scores come from
data/ (see data/SOURCES.json). Floats must be bit-identical; a value that differs by a relative 1e-12 or less is
printed as MATCH with its difference and counted in the summary's maximum, anything larger is a MISMATCH. Exits 1 on
any mismatch. Excluded from comparison: each file's `provenance` block (paths, hosts and times of the original run)
and, in the deep-dive, `meta.scores_sha256` (hashes of the original score files, which are not shipped; data/SOURCES.json
records them).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = HERE.parents[2]
DATA = HERE / "data"
GROUP = "alfworld-mechanism"
REL_TOL = 1e-12
INPUTS = TOP / "repro" / "rq2-headline-inputs.tar.gz"
ITEM_SOURCES = ("rq12_transitions_s0", "rq12_transitions_s1", "rq12_transitions_s2")


def rows(name: str) -> list[list]:
    with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
        header = json.loads(f.readline())["columns"]
        return [header] + [json.loads(line) for line in f]


def unpack_items(dest: Path) -> None:
    with tarfile.open(INPUTS, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.split("/")[0] in ITEM_SOURCES
                   and m.name.endswith(("transitions.jsonl", "config.json", "git_sha", "STATUS.md"))]
        for m in members:
            if m.name.startswith("/") or ".." in m.name.split("/"):
                raise SystemExit(f"unsafe path in archive: {m.name}")
        tf.extractall(dest, members=members, filter="data")


# ---------------- comparison ----------------


class Compare:
    def __init__(self) -> None:
        self.n = self.match = 0
        self.max_rel = 0.0
        self.lines: list[str] = []

    def leaf(self, path: str, got, exp) -> None:
        self.n += 1
        if isinstance(got, float) and isinstance(exp, float):
            if got == exp or (math.isnan(got) and math.isnan(exp)):
                self.match += 1
                print(f"MATCH {path} = {exp!r}")
                return
            rel = abs(got - exp) / max(abs(got), abs(exp)) if not (math.isnan(got) or math.isnan(exp)) else math.inf
            if rel <= REL_TOL:
                self.match += 1
                self.max_rel = max(self.max_rel, rel)
                print(f"MATCH {path} = {exp!r} (recomputed {got!r}, relative difference {rel:.1e})")
                return
            self.max_rel = max(self.max_rel, rel)
            print(f"MISMATCH {path}: recomputed {got!r}, committed {exp!r} (relative difference {rel:.1e})")
            return
        if type(got) is type(exp) and got == exp:
            self.match += 1
            print(f"MATCH {path} = {exp!r}")
        else:
            print(f"MISMATCH {path}: recomputed {got!r}, committed {exp!r}")

    def walk(self, got, exp, path: str, skip: tuple[str, ...] = ()) -> None:
        if path in skip:
            return
        if isinstance(got, dict) and isinstance(exp, dict):
            for k in sorted(set(got) | set(exp)):
                p = f"{path}/{k}"
                if p in skip:
                    continue
                if k not in got or k not in exp:
                    self.n += 1
                    print(f"MISMATCH {p}: only in the {'committed' if k in exp else 'recomputed'} file")
                else:
                    self.walk(got[k], exp[k], p, skip)
        elif isinstance(got, list) and isinstance(exp, list):
            if len(got) != len(exp):
                self.n += 1
                print(f"MISMATCH {path}: list lengths {len(got)} (recomputed) and {len(exp)} (committed)")
                return
            for i, (a, b) in enumerate(zip(got, exp)):
                self.walk(a, b, f"{path}[{i}]", skip)
        else:
            self.leaf(path, got, exp)


def roundtrip(obj):
    """The report as wf.util.write_json would have saved it (tuples become lists, keys strings)."""
    return json.loads(json.dumps(obj, sort_keys=True))


# ---------------- record rebuild ----------------


def item_check(items: dict[str, dict]) -> tuple[dict[str, str], int]:
    from wf.runs import _item_hash
    stored = {tid: h for tid, h in rows("item_hashes.jsonl.gz")[1:]}
    missing = [t for t in stored if t not in items]
    bad = [t for t in stored if t in items and _item_hash(items[t]) != stored[t]]
    if missing or bad:
        raise SystemExit(f"items in the archive do not match the scored items: {len(missing)} missing, {len(bad)} "
                         f"with another item hash (e.g. {(missing + bad)[:3]})")
    return stored, len(stored)


def mech_records(hashes: dict[str, str], games: dict[str, str]) -> list[dict]:
    out = []
    for m, tid, cond, L, lf, fm in rows("mech_score.jsonl.gz")[1:]:
        x = {"model": m, "transition_id": tid, "condition": cond, "L": L, "game_id": games[tid], "item_hash": hashes[tid]}
        if cond.startswith("pred_"):
            # extract.py checked that every stored c_hat equals L_first - L exactly
            x.update(L_first=lf, c_hat=lf - L, first_mass=fm)
        out.append(x)
    return out


def mech2_records(hashes: dict[str, str], games: dict[str, str]) -> list[dict]:
    from wf.mech2 import split_condition
    out = []
    for m, tid, cond, L, lf in rows("mech2_score.jsonl.gz")[1:]:
        arm, fmt = split_condition(cond)
        out.append({"model": m, "transition_id": tid, "condition": cond, "arm": arm, "format": fmt, "L": L,
                    "L_first": L if lf is None else lf, "game_id": games[tid], "item_hash": hashes[tid]})
    return out


def rq1_records(hashes: dict[str, str], games: dict[str, str]) -> list[dict]:
    return [{"model": m, "transition_id": tid, "condition": cond, "L": L, "game_id": games[tid], "item_hash": hashes[tid]}
            for m, tid, cond, L in rows("rq1_fewshot_sets.jsonl.gz")[1:]]


# ---------------- the analyses ----------------


def mech_report(primary: list[dict], scores: list[dict]) -> dict:
    """wf.mech.run_mech_analysis without its file I/O (config: models qwen3-8b-fewshot, llama3.1-8b-fewshot)."""
    from wf import mech
    report = {"items": {"n_primary": len(primary),
                        "n_rule_sample": len(mech.rule_sample(primary) & {t["id"] for t in primary}),
                        "n_state_question": sum(1 for t in primary if mech.state_questions(t))}}
    for tag in ("qwen3-8b-fewshot", "llama3.1-8b-fewshot"):
        report[tag] = mech._model_block([x for x in scores if x["model"] == tag], primary)
    return report


def mech2_report(primary: list[dict], scores: list[dict], ov_scores: list[dict], mech_scores: list[dict]) -> dict:
    """wf.mech2.run_mech2_analysis without its file I/O, with the run's config (sample_n 1000, models qwen3-8b-fewshot,
    llama3.1-8b-fewshot, mistral-7b-v0.3; overlap_source rq1_score; mech_source mech_score; default B and permutations)."""
    from collections import Counter

    from wf import constants as C
    from wf import mech2 as M
    sets = M.battery_items(primary, 1000)
    tags = ["qwen3-8b-fewshot", "llama3.1-8b-fewshot", "mistral-7b-v0.3"]
    integrity = M.score_integrity(scores, sets["union"], tags, sets["sample"])
    if integrity["refuse"]:
        raise SystemExit(f"mech2 integrity check refuses: {integrity}")
    B, perms = C.BOOTSTRAP_RESAMPLES, C.PERMUTATIONS
    pops = M.populations(sets["union"], sets["sample"], sets["step0"])
    report = {"items": {"n_primary": len(primary), "n_sample": len(sets["sample"]), "n_step0": len(sets["step0"]),
                        "n_union": len(sets["union"]), "n_sample_placement": len(pops["sample_placement"]),
                        "n_p5": len(pops["p5"]), "n_sample_take": len(pops["sample_take"]),
                        "n_games_sample": len({t["game_id"] for t in pops["sample"]}),
                        "task_types_sample": dict(Counter(M.task_type(t["task_line"]) for t in pops["sample"]))},
              "integrity": integrity,
              "design": {"separations": M.separations(),
                         "secondary_predictions": {k: {h: sorted(z, key=M.ZONES.index) for h, z in v.items()}
                                                   for k, v in M.SECONDARY_PREDICTIONS.items()}}}
    scored = [tag for tag in tags if integrity[tag]["status"] == "complete"]
    report["models_not_scored"] = [tag for tag in tags if tag not in scored]
    for tag in scored:
        s = [x for x in scores if x["model"] == tag]
        block = {"role": ("primary" if tag in M.PRIMARY_MODELS else
                          "secondary: reported descriptively, not part of any primary family or conclusion"),
                 **M.model_block(s, sets["union"], sets["sample"], sets["step0"], B=B, perms=perms)}
        ov = [x for x in ov_scores if x["model"] == tag]
        if ov:
            block["fewshot_overlap"] = M.fewshot_overlap(ov, primary, B=B)
        ms = [x for x in mech_scores if x["model"] == tag]
        if ms:
            block["knowledge_split"] = M.knowledge_split(s, ms, pops["sample"], B=B)
        report[tag] = block
    report["cross_model_item_share"] = {
        arm: {tag: report[tag]["arms_on_sample"][arm]["yn_item_share_toward_yes_vs_swapped"]["estimate"] for tag in scored}
        for arm in M.CONTENT_ARMS if arm != "swapped"}
    report["waiting_for_analysis_only_sources"] = {}
    return report


def run_dx(tmp: Path, mech2_scores: list[dict]) -> dict:
    """scripts/mech2_dx.py, unchanged, in a subprocess, on shard files rebuilt from data/ (fields it reads only)."""
    folder = tmp / "dx_scores" / "mech2_score"
    by_shard: dict[int, list[str]] = {}
    # one shard file is enough for the script (it reads every shard_*/scoring.jsonl into one dict)
    lines = [json.dumps({k: x[k] for k in ("model", "transition_id", "arm", "format", "L", "L_first")})
             for x in mech2_scores]
    by_shard[0] = lines
    for i, ls in by_shard.items():
        d = folder / f"shard_{i:02d}_of_01"
        d.mkdir(parents=True)
        (d / "scoring.jsonl").write_text("\n".join(ls) + "\n")
    out, tables = tmp / "dx_metrics.json", tmp / "dx_tables.txt"
    env = {**os.environ, "PYTHONHASHSEED": "0"}  # RUNS_DIR: the unpacked items, set by load_primary
    r = subprocess.run([sys.executable, str(TOP / "scripts" / "mech2_dx.py"), "--scores", str(folder),
                        "--metrics", str(TOP / "notes" / "mechanism2_metrics.json"), "--out", str(out),
                        "--tables", str(tables)], env=env, cwd=str(TOP), capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit("scripts/mech2_dx.py failed")
    return json.loads(out.read_text())


PARTS = {
    "mech": ("mechanism diagnostic", "mech_metrics.json", ()),
    "mech2": ("mechanism battery 2 (frozen analysis)", "mechanism2_metrics.json", ()),
    "dx": ("mechanism battery 2 deep-dive (scripts/mech2_dx.py)", "mechanism2_dx_metrics.json", ("/meta/scores_sha256",)),
}


def load_primary(runs: Path) -> list[dict]:
    os.environ["RUNS_DIR"] = str(runs)
    sys.path.insert(0, str(TOP))
    from wf import rq1
    from wf.rq2 import load_items
    return rq1.rq1_sets(load_items(ITEM_SOURCES))["primary"]


def worker(part: str, runs: Path, tmp: Path) -> int:
    """One of the three comparisons, in its own process (the three run in parallel)."""
    primary = load_primary(runs)
    hashes = {tid: h for tid, h in rows("item_hashes.jsonl.gz")[1:]}
    games = {t["id"]: t["game_id"] for t in primary}
    if part == "mech":
        got = mech_report(primary, mech_records(hashes, games))
    elif part == "mech2":
        got = mech2_report(primary, mech2_records(hashes, games), rq1_records(hashes, games),
                           mech_records(hashes, games))
    else:
        got = run_dx(tmp, mech2_records(hashes, games))
    label, name, skip = PARTS[part]
    committed = TOP / "notes" / name
    c = Compare()
    print(f"== {label}: notes/{name}")
    c.walk(roundtrip(got), json.loads(committed.read_text()), "", skip=("/provenance",) + skip)
    print(f"-- {name}: {c.n} compared, {c.match} match (max relative difference {c.max_rel:.1e})")
    print("##SUMMARY " + json.dumps({"name": name, "n": c.n, "match": c.match, "max_rel": c.max_rel}))
    return 0


def main() -> int:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        unpack_items(tmp / "runs")
        primary = load_primary(tmp / "runs")
        hashes, n_hashed = item_check({t["id"]: t for t in primary})
        print(f"items: {len(primary)} primary items from repro/rq2-headline-inputs.tar.gz; the stored item hash of "
              f"all {n_hashed} scored items equals wf.runs._item_hash of the archive's item", flush=True)
        procs = {}
        for part in PARTS:
            (tmp / part).mkdir()
            procs[part] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--part", part,
                                            str(tmp / "runs"), str(tmp / part)], cwd=str(TOP),
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        totals = []
        failed = False
        for part, p in procs.items():
            out, err = p.communicate()
            summary = None
            for line in out.splitlines():
                if line.startswith("##SUMMARY "):
                    summary = json.loads(line[len("##SUMMARY "):])
                else:
                    print(line)
            if p.returncode != 0 or summary is None:
                failed = True
                print(f"MISMATCH {PARTS[part][1]}: the comparison did not finish (exit {p.returncode})\n{err[-3000:]}")
            else:
                totals.append(summary)
    for s in totals:
        print(f"{s['name']}: {s['n']} compared, {s['match']} match (max relative difference {s['max_rel']:.1e})")
    n, m = sum(s["n"] for s in totals), sum(s["match"] for s in totals)
    mx = max([s["max_rel"] for s in totals] or [0.0])
    print(f"{GROUP}: {n} compared, {m} match (max relative difference {mx:.1e}); {time.time() - t0:.0f} s")
    return 0 if n == m and not failed and len(totals) == len(PARTS) else 1


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--part":
        sys.exit(worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])))
    sys.exit(main())
