"""Build data/ for the ALFWorld mechanism group from the archived run folders (run by the authors, not the grader).

    python repro/secondary/alfworld-mechanism/extract.py [ARCHIVE_ROOT]

ARCHIVE_ROOT defaults to ~/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive. Reads, read-only:

- text-wm-fix19/runs/mech_score/shard_*_of_08/scoring.jsonl   (mechanism diagnostic, scored at 10a61a7)
- text-wm-fix36/runs/mech2_score/shard_*_of_08/scoring.jsonl  (mechanism battery 2, scored at 6eab8af)
- text-wm-fix16/runs/rq1_score/shard_*_of_08/scoring.jsonl    (read by battery 2's few-shot overlap check)

and writes numbers and opaque identifiers only (no prompt, task, action or reply text):

- data/mech_score.jsonl.gz   [model, item id, condition, L, L_first, first_mass]; the last two only on the two-candidate
                             prediction arms (pred_*), the only arms whose analysis reads them, else null. The stored
                             c_hat is not written: on every pred_* record it equals L_first - L exactly (checked here),
                             and recompute.py rebuilds it that way
- data/mech2_score.jsonl.gz  [model, item id, condition, L, L_first]; L_first is null where it equals L exactly
                             (every yes/no record and 40 two-candidate records), and recompute.py restores it as L
- data/rq1_fewshot_sets.jsonl.gz  [model, item id, condition, L] for the six conditions the overlap check reads
                             (aligned, swapped, aligned_set2, swapped_set2, aligned_set3, swapped_set3), few-shot models
- data/item_hashes.jsonl.gz  [item id, item_hash]: the 16-hex hash the runs stored with every score (one per item,
                             identical across all three runs; checked here)

Rows keep the source order (shards 00..07, file order), which the game-clustered bootstraps depend on. Every file's
first line is a header {"columns": [...]}. Floats are written with repr, so they round-trip exactly; NaN stays NaN.
Records of the Word2World checkpoints (w2w-*) in rq1_score are not read. The item ids are the collection's own
opaque ids (t_000001, ...); games, steps and item text come from repro/rq2-headline-inputs.tar.gz.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

ARCHIVE = Path(sys.argv[1] if len(sys.argv) > 1 else
               "~/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive").expanduser()
OUT = Path(__file__).resolve().parent / "data"
RUNS = {
    "mech_score": "text-wm-fix19/runs/mech_score",
    "mech2_score": "text-wm-fix36/runs/mech2_score",
    "rq1_score": "text-wm-fix16/runs/rq1_score",
}
FEWSHOT = ("qwen3-8b-fewshot", "llama3.1-8b-fewshot")
ALLOWED_MODELS = FEWSHOT + ("mistral-7b-v0.3",)
RQ1_CONDS = ("aligned", "swapped", "aligned_set2", "swapped_set2", "aligned_set3", "swapped_set3")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shards(run: str) -> list[Path]:
    return sorted(p for p in (ARCHIVE / RUNS[run]).glob("shard_*_of_*") if p.is_dir())


def write_gz(path: Path, columns: list[str], rows: list[list]) -> None:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as g:
        g.write((json.dumps({"columns": columns}) + "\n").encode())
        for r in rows:
            g.write((json.dumps(r, separators=(",", ":")) + "\n").encode())
    path.write_bytes(buf.getvalue())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sources: dict = {"archive_root": "text-wm-runs-archive (local mirror of the ICE run folders)", "files": {}}
    hashes: dict[str, str] = {}
    games: dict[str, str] = {}

    def note(x: dict, run: str) -> None:
        tid = x["transition_id"]
        h = x.get("item_hash")
        if h is not None and hashes.setdefault(tid, h) != h:
            raise SystemExit(f"{run}: item {tid} has two hashes")
        if games.setdefault(tid, x["game_id"]) != x["game_id"]:
            raise SystemExit(f"{run}: item {tid} has two games")

    def read(run: str):
        folders = shards(run)
        shas = {(p / "git_sha").read_text().strip() for p in folders}
        assert len(shas) == 1, (run, shas)
        files = {}
        for p in folders:
            f = p / "scoring.jsonl"
            files[str(f.relative_to(ARCHIVE))] = sha256(f)
            with open(f) as fh:
                for line in fh:
                    yield json.loads(line)
        info[run] = {"run_folder": RUNS[run], "git_sha": shas.pop(), "files_sha256": files}

    info: dict = {}
    # mechanism diagnostic
    rows = []
    for x in read("mech_score"):
        assert x["model"] in FEWSHOT, x["model"]
        note(x, "mech_score")
        pred = x["condition"].startswith("pred_")
        if pred and x["c_hat"] != x["L_first"] - x["L"]:
            raise SystemExit(f"mech_score: c_hat is not L_first - L for {x['transition_id']} {x['condition']}")
        rows.append([x["model"], x["transition_id"], x["condition"], x["L"],
                     x["L_first"] if pred else None, x["first_mass"] if pred else None])
    write_gz(OUT / "mech_score.jsonl.gz", ["model", "transition_id", "condition", "L", "L_first", "first_mass"], rows)
    print("mech_score rows", len(rows))
    # battery 2
    rows = []
    for x in read("mech2_score"):
        assert x["model"] in ALLOWED_MODELS, x["model"]
        note(x, "mech2_score")
        lf = x["L_first"]
        same = lf == x["L"] and not (lf != lf)
        rows.append([x["model"], x["transition_id"], x["condition"], x["L"], None if same else lf])
    write_gz(OUT / "mech2_score.jsonl.gz", ["model", "transition_id", "condition", "L", "L_first"], rows)
    print("mech2_score rows", len(rows))
    # rq1_score: only the few-shot models' set-1/2/3 conditions (Word2World checkpoints are not read)
    rows, skipped = [], {}
    for x in read("rq1_score"):
        if x["model"] not in FEWSHOT or x["condition"] not in RQ1_CONDS:
            skipped[x["model"]] = skipped.get(x["model"], 0) + 1
            continue
        note(x, "rq1_score")
        rows.append([x["model"], x["transition_id"], x["condition"], x["L"]])
    write_gz(OUT / "rq1_fewshot_sets.jsonl.gz", ["model", "transition_id", "condition", "L"], rows)
    print("rq1_score rows", len(rows), "skipped", skipped)
    write_gz(OUT / "item_hashes.jsonl.gz", ["transition_id", "item_hash"], [[k, v] for k, v in sorted(hashes.items())])

    sources["files"] = {
        "mech_score.jsonl.gz": {"runs": [info["mech_score"]]},
        "mech2_score.jsonl.gz": {"runs": [info["mech2_score"]]},
        "rq1_fewshot_sets.jsonl.gz": {"runs": [info["rq1_score"]],
                                      "records_not_read": {"models": sorted(m for m in skipped if m not in FEWSHOT),
                                                           "note": "w2w-* (Word2World checkpoints, licence 'other') "
                                                                   "and the few-shot models' other conditions are "
                                                                   "not extracted"}},
        "item_hashes.jsonl.gz": {"runs": [info["mech_score"], info["mech2_score"], info["rq1_score"]]},
    }
    sources["items"] = ("repro/rq2-headline-inputs.tar.gz (rq12_transitions_s0..s2, the same items as the runs: every "
                        "item_hash above equals wf.runs._item_hash of the archive's item; recompute.py checks this)")
    sources["output_sha256"] = {p.name: sha256(p) for p in sorted(OUT.glob("*.gz"))}
    (OUT / "SOURCES.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")
    for p in sorted(OUT.iterdir()):
        print(p.name, p.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
