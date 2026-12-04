"""TextCraft round 2: rerun wf.textcraft.r2_analysis.analyse from the pinned snapshot of commit 4ccf84b
(repro/snapshots/textcraft-r2-4ccf84b.tar.gz; the code is not on main) on data/r2_records.jsonl.gz and data/r2_scores.csv.gz, and compare the result
with notes/textcraft_r2_metrics.json.

    python repro/secondary/textcraft/r2.py        (from the repository's top level)

Scores keep the log-odds L of every arm; the candidate log-probs are kept on yn_neutral and the first-token log-probs
on neutral, the only arms where analyse reads them (gate_checks' _mass and competence's _first_mass).
The snapshot is extracted to a temporary folder and put first on sys.path; main's wf/ is never imported here.
Where the analysis reads prompt text, the value it derives was computed at extract time by the snapshot's own function
and is returned from the stored label (module attributes, looked up at call time):
  r2.item_hash -> the stored record hash. Each score takes its record's hash: extract_r12.py checked every score's
    stored hash against the hash the snapshot's r2.item_hash computes from the record text (the check index_scores
    makes), so the data do not repeat it per score;
  r2.two_item_partner_done, r2_analysis.parent_subset, r2_analysis.overlap_kind -> stored labels;
  r2_heuristics.features -> the stored heuristic predictions;
  checker.displayed_outputs -> {"c"}, with each missing input stored as "c" (craftable) or "r" (raw);
  goal and partner names -> opaque tokens that sort in the same order as the names.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SNAP = "textcraft-r2-4ccf84b"
MODELS = ["qwen3-8b", "llama3.1-8b", "gemma2-9b-it", "mistral-7b-v0.3", "llama3.2-3b"]  # the run's config.json


def load(name: str) -> list[dict]:
    with gzip.open(HERE / "data" / name, "rt") as f:
        return [json.loads(x) for x in f]


def main() -> int:
    tmp = Path(tempfile.mkdtemp())
    with tarfile.open(ROOT / "repro" / "snapshots" / f"{SNAP}.tar.gz") as tf:
        tf.extractall(tmp, filter="data")
    sys.path.insert(0, str(tmp / SNAP))
    sys.path.insert(1, str(HERE))
    import _compare
    from wf.textcraft import checker as K
    from wf.textcraft import r2 as R
    from wf.textcraft import r2_analysis as A
    from wf.textcraft import r2_heuristics as H
    assert Path(A.__file__).resolve().is_relative_to(tmp.resolve()), A.__file__

    records = []
    for d in load("r2_records.jsonl.gz"):
        rid = d["id"]
        g, p = ("0", "1") if d["goal_sorts_first"] else ("1", "0")
        d["goal"], d["partner"] = f"{g}:{rid}", f"{p}:{rid}"
        d["object"] = f"o:{rid}"
        d["recipe_lines"] = []
        d["short_inputs"] = [{"name": k} for k in d.pop("short_kinds")]
        records.append(d)
    by_id = {r["id"]: r for r in records}
    R.item_hash = lambda rec, shots=None: rec["item_hash"]
    R.two_item_partner_done = lambda rec: rec["two_item_partner_done"]
    A.parent_subset = lambda r: r["parent_subset"]
    A.overlap_kind = lambda obj, goal: by_id[obj[2:]]["overlap_kind"]
    H.features = lambda item: item["features"]
    K.displayed_outputs = lambda lines: {"c"}

    scores: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(HERE / "data" / "r2_scores.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            s = {"model": row["tag"], "transition_id": row["transition_id"], "condition": row["condition"],
                 "L": float(row["L"]), "item_hash": by_id[row["transition_id"]]["item_hash"]}
            for k in ("logp_plus", "logp_minus", "logp_first_plus", "logp_first_minus"):
                if row[k]:
                    s[k] = float(row[k])
            scores[row["tag"]].append(s)
    scores = {t: scores[t] for t in MODELS if scores.get(t)}  # as run_textcraft_r2_analysis builds it
    metrics = A.analyse(records, None, scores, list(MODELS))
    committed = json.loads((ROOT / "notes" / "textcraft_r2_metrics.json").read_text())
    n, m, k, worst = _compare.compare_tol("r2", metrics, committed, tol=1e-9)
    print(f"SUMMARY r2 {n} {m + k} {worst:.3g} ({m} exact, {k} within relative 1e-9)")
    return 0 if n == m + k else 1


if __name__ == "__main__":
    sys.exit(main())
