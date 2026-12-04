"""Recompute the ALFWorld readout studies (yes/no readout, object-free goal and example sets, Qwen3 size series)
from the per-item numbers in data/, with the studies' own analysis code on main, and compare with the committed
metrics files.

Run from the repository (or extracted ZIP) top level:

    python repro/secondary/alfworld-readouts/recompute.py            # all four parts, run in parallel
    python repro/secondary/alfworld-readouts/recompute.py rq1v rq1   # a subset of: rq1v rq1x size rq1

What it does:
1. Makes a temporary runs/ folder: the item collection from repro/rq2-headline-inputs.tar.gz (the same 12,987
   items the analyses read, less the hidden_state field they do not read), runs/FILED.txt, and one folder per
   scoring shard rebuilt from data/*.csv.gz, records in their original order.
2. Runs the three analyses through the repository's own entry point, `python -m wf.runs <run_id>`, with
   RUNS_DIR pointing at that folder: rq1v_analysis_v2, rq1x_analysis_v2, size_analysis_v2 (wf/rq1v.py,
   wf/rq1x.py, wf/sizes.py, configs in wf/config/).
3. Calls wf.rq1._secondary, the function that wrote rq1_v2_metrics.json's per_model.<model>.rq2_secondary, on
   the rebuilt rq1_score records, for the parts whose arms are in data/ (the three example sets and more).
4. Compares every number with notes/rq1v_v2_metrics.json, notes/rq1x_v2_metrics.json, notes/size_v2_metrics.json
   and those parts of notes/rq1_v2_metrics.json: exact equality, or a relative difference of at most 1e-9
   (reported); the provenance blocks are skipped. Exits non-zero on any mismatch.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = HERE / "data"
GROUP = "alfworld-readouts"
REL_TOL = 1e-9
ANALYSES = {"rq1v": ("rq1v_analysis_v2", "rq1v_v2_metrics.json"), "rq1x": ("rq1x_analysis_v2", "rq1x_v2_metrics.json"),
            "size": ("size_analysis_v2", "size_v2_metrics.json")}
# Keys that main's code adds and the analysis commit (28b4d30) did not write: cluster_bootstrap's count of NaN
# resamples, which rq1v's top_candidate_fails.difference passes through. Reported, not compared.
ADDED_ON_MAIN = ("n_dropped",)
# Parts of rq1_v2_metrics.json per_model.<model>.rq2_secondary that are recomputed (their arms are in data/);
# full_state, ignore_goal and the full/ignore arms' mean_p_success need arms left out of data/.
RQ1_PARTS = ("per_example_set", "per_example_set_sd_nats", "no_goal", "extra_mention")
RQ1_MEAN_P_ARMS = ("aligned", "swapped", "absent")
FEWSHOT = ("qwen3-8b-fewshot", "llama3.1-8b-fewshot")


def read_csv_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def rebuild_runs(runs: Path) -> None:
    runs.mkdir(parents=True)
    with tarfile.open(REPO / "repro" / "rq2-headline-inputs.tar.gz") as tf:
        members = [m for m in tf.getmembers() if m.name.split("/", 1)[0].startswith("rq12_transitions_s")]
        for m in members:
            if not (m.isdir() or m.isfile()) or m.name.startswith("/") or ".." in m.name.split("/"):
                raise SystemExit(f"unexpected archive member {m.name}")
        tf.extractall(runs, members=members, filter="data")
    shutil.copy(REPO / "runs" / "FILED.txt", runs / "FILED.txt")
    sources = json.loads((DATA / "SOURCES.json").read_text())["files"]

    def shard_sha(name: str, run: str, shard: str) -> str:
        for s in sources[name]["sources"]:
            if f"/runs/{run}/{shard}/" in s["file"]:
                return s["git_sha"]
        raise SystemExit(f"no source for {run}/{shard}")

    for name, run_of in (("rq1v_score.csv.gz", lambda s: ("rq1v_score", s)),
                         ("rq1x_score.csv.gz", lambda s: ("rq1x_score", s)),
                         ("rq1_score.csv.gz", lambda s: ("rq1_score", s)),
                         ("size_score.csv.gz", lambda s: tuple(s.split("/", 1)))):
        out: dict[tuple[str, str], list[str]] = {}
        for r in read_csv_gz(DATA / name):
            L = float(r["L"])
            Lf = L if r["L_first"] == "=" else float(r["L_first"])
            rec = {"transition_id": r["transition_id"], "model": r["model"], "condition": r["condition"],
                   "L": L, "p_success": float(r["p_success"]), "L_first": Lf, "first_mass": float(r["first_mass"]),
                   "c_hat": Lf - L, "game_id": r["game_id"]}
            out.setdefault(run_of(r["shard"]), []).append(json.dumps(rec))
        for (run, shard), lines in out.items():
            d = runs / run / shard
            d.mkdir(parents=True)
            (d / "scoring.jsonl").write_text("\n".join(lines) + "\n")
            (d / "STATUS.md").write_text(f"# STATUS — {run}/{shard} — REPORTED (shard complete)\n\nrebuilt by {GROUP}/recompute.py\n")
            (d / "git_sha").write_text(shard_sha(name, run, shard) + "\n")
    # manipulation check: object types from their salted hashes (the names are wf.rq1x.DESCRIPTIONS' keys);
    # the written answers are not in data/, so "answer" is empty
    sys.path.insert(0, str(REPO))
    from wf.rq1x import DESCRIPTIONS  # noqa: E402  (main code; nothing else is imported in this process)
    names = {hashlib.sha256(f"tw|{o}".encode()).hexdigest()[:12]: o for o in DESCRIPTIONS}
    checks = read_csv_gz(DATA / "rq1x_checks.csv.gz")
    with open(runs / "rq1x_score" / "shard_00_of_08" / "checks.jsonl", "w") as fh:
        for c in checks:
            fh.write(json.dumps({"model": c["model"], "object": names[c["object_id"]], "answer": "",
                                 "correct": c["correct"] == "1"}) + "\n")


RQ1_SNIPPET = r"""
import json, sys
from wf.rq1 import _secondary, rq1_sets
from wf.rq2 import load_items
from wf.util import read_jsonl, runs_root
primary = rq1_sets(load_items())["primary"]
folders = sorted(p for p in (runs_root() / "rq1_score").glob("shard_*_of_*") if p.is_dir())
scores = [s for p in folders for s in read_jsonl(p / "scoring.jsonl")]
out = {}
for tag in sys.argv[1:]:
    out[tag] = _secondary([s for s in scores if s["model"] == tag], primary)
json.dump(out, open(runs_root() / "rq1_secondary.json", "w"), indent=1, allow_nan=True)
"""


class Compare:
    def __init__(self) -> None:
        self.n = self.ok = 0
        self.max_rel = 0.0
        self.bad: list[str] = []
        self.skipped: list[str] = []

    def line(self, path: str, good: bool, a, b, rel: float | None = None) -> None:
        self.n += 1
        if good:
            self.ok += 1
            extra = f" (relative difference {rel:.3g})" if rel else ""
            print(f"MATCH     {path} = {a!r}{extra}")
        else:
            self.bad.append(path)
            print(f"MISMATCH  {path}: recomputed {a!r}, committed {b!r}")

    def walk(self, path: str, a, b, skip_values: tuple[str, ...] = ()) -> None:
        if isinstance(b, dict):
            if not isinstance(a, dict):
                return self.line(path, False, a, b)
            if any(path.endswith(s) for s in skip_values):
                self.line(path + " (keys only; values are written answers, not in data/)", sorted(a) == sorted(b),
                          sorted(a), sorted(b))
                return
            for k in sorted(set(a) | set(b)):
                if k == "provenance":
                    continue
                if k in a and k not in b and k in ADDED_ON_MAIN:
                    self.skipped.append(f"{path}.{k} = {a[k]!r}")
                    print(f"NOTE      {path}.{k} = {a[k]!r}: key added on main after the analysis commit; not compared")
                    continue
                if k not in a or k not in b:
                    self.line(f"{path}.{k}", False, a.get(k, "<absent>"), b.get(k, "<absent>"))
                    continue
                self.walk(f"{path}.{k}", a[k], b[k], skip_values)
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b):
                return self.line(path, False, a, b)
            for i, (x, y) in enumerate(zip(a, b)):
                self.walk(f"{path}[{i}]", x, y, skip_values)
        elif isinstance(b, float) and not isinstance(b, bool):
            if not isinstance(a, (int, float)) or isinstance(a, bool):
                return self.line(path, False, a, b)
            a = float(a)
            if a == b or (a != a and b != b):
                return self.line(path, True, a, b)
            rel = abs(a - b) / max(abs(a), abs(b))
            if math.isfinite(rel) and rel <= REL_TOL:
                self.max_rel = max(self.max_rel, rel)
                return self.line(path, True, a, b, rel)
            self.line(path, False, a, b)
        else:
            self.line(path, a == b and type(a) is type(b), a, b)


def main() -> int:
    parts = sys.argv[1:] or ["rq1v", "rq1x", "size", "rq1"]
    if any(p not in (*ANALYSES, "rq1") for p in parts):
        raise SystemExit(f"parts must be among rq1v rq1x size rq1, not {parts}")
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="alfworld-readouts-"))
    try:
        runs = tmp / "runs"
        rebuild_runs(runs)
        env = {**os.environ, "RUNS_DIR": str(runs), "PYTHONHASHSEED": "0"}
        for k in ("WF_MOCK_ENV", "WF_MOCK_AGENT", "WF_MOCK_SCORE"):
            env.pop(k, None)
        # the analyses write to different run folders and only read the shared inputs, so they run side by side
        procs = {}
        for part in parts:
            cmd = ([sys.executable, "-m", "wf.runs", ANALYSES[part][0]] if part in ANALYSES
                   else [sys.executable, "-c", RQ1_SNIPPET, *FEWSHOT])
            print(f"running {'python -m wf.runs ' + ANALYSES[part][0] if part in ANALYSES else 'wf.rq1._secondary on the rebuilt rq1_score records'} ...", flush=True)
            procs[part] = subprocess.Popen(cmd, cwd=REPO, env=env)
        failed = []
        for part, p in procs.items():
            if p.wait() != 0:
                failed.append(part)
                status = runs / ANALYSES[part][0] / "STATUS.md" if part in ANALYSES else None
                print(status.read_text() if status and status.exists() else f"({part}: see the error above)")
        if failed:
            print(f"{GROUP}: {failed} failed")
            return 1

        cmp = Compare()
        for part in [p for p in parts if p in ANALYSES]:
            run_id, committed = ANALYSES[part]
            print(f"\n== {committed} (recomputed by {run_id})")
            cmp.walk(committed, json.loads((runs / run_id / "metrics.json").read_text()),
                     json.loads((REPO / "notes" / committed).read_text()), skip_values=("manipulation_check.wrong",))
        if "rq1" in parts:
            print("\n== rq1_v2_metrics.json, per_model.<few-shot model>.rq2_secondary (parts whose arms are in data/)")
            sec = json.loads((runs / "rq1_secondary.json").read_text())
            ref = json.loads((REPO / "notes" / "rq1_v2_metrics.json").read_text())["per_model"]
        for tag in (FEWSHOT if "rq1" in parts else ()):
            base = f"rq1_v2_metrics.json.per_model.{tag}.rq2_secondary"
            for part in RQ1_PARTS:
                cmp.walk(f"{base}.{part}", sec[tag][part], ref[tag]["rq2_secondary"][part])
            for arm in RQ1_MEAN_P_ARMS:
                cmp.walk(f"{base}.mean_p_success.{arm}", sec[tag]["mean_p_success"][arm],
                         ref[tag]["rq2_secondary"]["mean_p_success"][arm])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nNot compared: rq1x_v2 manipulation_check.wrong values (the models' written answers; their keys are "
          f"compared); rq1_v2 rq2_secondary full_state, ignore_goal and the full/ignore arms' mean_p_success "
          f"(arms not in data/); every provenance block; {len(cmp.skipped)} key(s) added on main (n_dropped).")
    print(f"{GROUP}: {cmp.n} compared, {cmp.ok} match (max relative difference {cmp.max_rel:.3g}); "
          f"{time.time() - t0:.0f} s")
    return 0 if not cmp.bad else 1


if __name__ == "__main__":
    sys.exit(main())
