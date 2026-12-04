"""Build data/r1_* and data/r2_* (TextCraft rounds 1 and 2) from the run archive. Run by the authors, not the grader.

    python extract_r12.py <archive root> <repo root at 40d3664> <extracted snapshot textcraft-r2-4ccf84b dir>

Round 1 (analysis run text-wm-fix24/runs/textcraft_analysis, commit 5a3702a): the item labels come from
wf/textcraft/data/items.jsonl (same blob at 5a3702a and at 40d3664), the item hashes are recomputed with
wf.textcraft.score.item_hash (same blob at both commits) under the verified prompt context. Round 2 (text-wm-fix42/runs/textcraft_r2_analysis, commit 4ccf84b): record labels from the
snapshot's wf/textcraft/data/r2_items.jsonl, derived with the snapshot's own functions (run in a subprocess with the
snapshot first on sys.path). No text is written: only ids, labels, hashes and numbers.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

R1_ITEM_FIELDS = ("id", "pair_id", "couple_id", "population", "role", "failure_class", "length_bin", "history_fit",
                  "pure_class", "needs_arithmetic", "object_goal_overlap", "object_partner_overlap",
                  "inventory_shown_after_last_change", "fit_measures")
R1_SCORE_FIELDS = ("model", "transition_id", "condition", "L", "L_first", "item_hash")
R2_REC_FIELDS = ("id", "pair_id", "couple_id", "kind", "population", "role", "failure_class", "length_bin",
                 "parent_rule", "arms", "fit_measures")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_gz(path: Path, rows: list[dict]) -> None:
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
        g.write(raw)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def shard_folders(run: Path) -> list[Path]:
    return sorted(p for p in run.glob("shard_*_of_*") if p.is_dir())


def round1(archive: Path, repo: Path, sources: dict) -> None:
    sys.path.insert(0, str(repo))
    from wf.textcraft.prompts import fewshot_examples
    from wf.textcraft.score import item_hash
    runs = archive / "text-wm-fix24" / "runs"
    items_path, shots_path = repo / "wf/textcraft/data/items.jsonl", repo / "wf/textcraft/data/fewshot.json"
    items = read_jsonl(items_path)
    shots = fewshot_examples(shots_path)
    out_items = []
    for t in items:
        rec = {k: t[k] for k in R1_ITEM_FIELDS}
        # analysis.shows_inventory reads the history text; store its value
        rec["shows_inventory"] = any(o.startswith("Inventory: ") for _a, o in t["history"])
        rec["item_hash"] = item_hash(t, shots)
        out_items.append(rec)
    write_gz(DATA / "r1_items.jsonl.gz", out_items)
    sources["r1_items.jsonl.gz"] = {"from": ["repo wf/textcraft/data/items.jsonl and fewshot.json at 5a3702a (blobs "
                                             "identical at 40d3664); hashes by wf.textcraft.score.item_hash"],
                                    "sha256": {"wf/textcraft/data/items.jsonl": sha(items_path),
                                               "wf/textcraft/data/fewshot.json": sha(shots_path)}}
    rows, src = [], {}
    # Only the main scoring run: the analysis run did not read the two exploratory variant runs (its metrics record
    # "shards missing or from different splits: []" for both), so their scores feed no committed number.
    for run in ("textcraft_score",):
        for p in shard_folders(runs / run):
            f = p / "scoring.jsonl"
            src[f"text-wm-fix24/runs/{run}/{p.name}/scoring.jsonl"] = {"sha256": sha(f), "git_sha": (p / "git_sha").read_text().strip()}
            for s in read_jsonl(f):
                rows.append({"run": run, "shard": p.name, **{k: s[k] for k in R1_SCORE_FIELDS}})
    write_gz(DATA / "r1_scores.jsonl.gz", rows)
    a = runs / "textcraft_analysis"
    sources["r1_scores.jsonl.gz"] = {"from": src}
    sources["r1_analysis_run"] = {"run": "text-wm-fix24/runs/textcraft_analysis", "git_sha": (a / "git_sha").read_text().strip(),
                                  "config.json": json.loads((a / "config.json").read_text()),
                                  "sha256": {"config.json": sha(a / "config.json"), "metrics.json": sha(a / "metrics.json")}}


R2_DERIVE = r'''
import json, sys
snap, items_path, shots_path = sys.argv[1:4]
sys.path.insert(0, snap)
from wf.textcraft import r2 as R, r2_analysis as A, r2_heuristics as H, checker as K
from wf.textcraft import prompts as P
recs = [json.loads(x) for x in open(items_path) if x.strip()]
shots = P.fewshot_examples(__import__("pathlib").Path(shots_path))
out = []
for r in recs:
    d = {"id": r["id"], "item_hash": R.item_hash(r, shots)}
    d["parent_subset"] = A.parent_subset(r) if r["kind"] == "parent" else None
    d["overlap_kind"] = A.overlap_kind(r["object"], r["goal"])
    d["both_task_line"] = bool(r.get("both_task_line"))
    d["two_item_partner_done"] = R.two_item_partner_done(r)
    d["goal_sorts_first"] = sorted((r["goal"], r["partner"]))[0] == r["goal"]
    outs = K.displayed_outputs(r["recipe_lines"])
    d["short_kinds"] = ["c" if s["name"] in outs else "r" for s in r["short_inputs"]]
    d["features"] = H.features(r)
    out.append(d)
print(json.dumps(out))
'''


def round2(archive: Path, snap: Path, sources: dict) -> None:
    runs = archive / "text-wm-fix42" / "runs"
    items_path, shots_path = snap / "wf/textcraft/data/r2_items.jsonl", snap / "wf/textcraft/data/fewshot.json"
    derived = json.loads(subprocess.run([sys.executable, "-I", "-c", R2_DERIVE, str(snap), str(items_path), str(shots_path)],
                                        check=True, capture_output=True, text=True).stdout)
    recs = read_jsonl(items_path)
    assert [r["id"] for r in recs] == [d["id"] for d in derived]
    out = []
    for r, d in zip(recs, derived):
        rec = {k: r.get(k) for k in R2_REC_FIELDS}
        rec.update({k: v for k, v in d.items() if k != "id"})
        out.append(rec)
    write_gz(DATA / "r2_records.jsonl.gz", out)
    sources["r2_records.jsonl.gz"] = {"from": ["snapshot textcraft-r2-4ccf84b wf/textcraft/data/r2_items.jsonl and fewshot.json; "
                                               "derived labels by the snapshot's own functions"],
                                      "sha256": {"wf/textcraft/data/r2_items.jsonl": sha(items_path),
                                                 "wf/textcraft/data/fewshot.json": sha(shots_path)}}
    a = runs / "textcraft_r2_analysis"
    cfg = json.loads((a / "config.json").read_text())
    rec_hash = {d["id"]: d["item_hash"] for d in derived}
    rows, src = [], {}
    for tag in cfg["models"]:
        run = f"textcraft_r2_score_{tag}"
        for p in sorted((runs / run).glob("shard_*/scoring.jsonl")):
            src[f"text-wm-fix42/runs/{run}/{p.parent.name}/scoring.jsonl"] = {"sha256": sha(p), "git_sha": (p.parent / "git_sha").read_text().strip()}
            for s in read_jsonl(p):
                # the analysis's stale-score check (index_scores), done here against the hash the snapshot's own
                # r2.item_hash computes from the record text; r2.py then gives each score its record's hash
                assert s["model"] == tag and s["item_hash"] == rec_hash[s["transition_id"]], (p, s["transition_id"])
                # analyse reads the candidate log-probs only on yn_neutral (_mass) and the first-token log-probs only
                # on neutral (_first_mass); elsewhere they are left empty
                yn, two = s["condition"] == "yn_neutral", s["condition"] == "neutral"
                rows.append([tag, s["transition_id"], s["condition"], repr(s["L"]),
                             repr(s["logp_plus"]) if yn else "", repr(s["logp_minus"]) if yn else "",
                             repr(s["logp_first_plus"]) if two else "", repr(s["logp_first_minus"]) if two else ""])
    raw = "tag,transition_id,condition,L,logp_plus,logp_minus,logp_first_plus,logp_first_minus\n" + "".join(",".join(r) + "\n" for r in rows)
    with open(DATA / "r2_scores.csv.gz", "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
        g.write(raw.encode())
    sources["r2_scores.csv.gz"] = {"from": src}
    sources["r2_analysis_run"] = {"run": "text-wm-fix42/runs/textcraft_r2_analysis", "git_sha": (a / "git_sha").read_text().strip(),
                                  "config.json": cfg,
                                  "sha256": {"config.json": sha(a / "config.json"), "metrics.json": sha(a / "metrics.json")}}


if __name__ == "__main__":
    archive, repo, snap = (Path(x).expanduser() for x in sys.argv[1:4])
    DATA.mkdir(exist_ok=True)
    sources: dict = {}
    which = sys.argv[4:] or ["r1", "r2"]
    if "r1" in which:
        round1(archive, repo, sources)
    if "r2" in which:
        round2(archive, snap, sources)
    p = DATA / "SOURCES_r12.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **sources}, indent=2, sort_keys=True) + "\n")
