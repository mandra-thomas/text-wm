"""Build data/ for the alfworld-readouts group from the archived run folders (run by the authors, not the grader).

Reads the scoring shards that the committed analyses read (identified by the SHA-256 recorded in each committed
metrics file's provenance block) and keeps, per score record, only numbers and labels:

    shard, model, transition_id, condition, game_id, L, L_first, p_success, first_mass

in the original record order (the analyses build dictionaries in that order, so it is kept to reproduce every
float exactly). Every other stored field is either text (first_token_plus/minus), a hash of text (item_hash),
or derivable: c_hat is L_first - L (checked bitwise below), and the log-probabilities are not read by the
analyses. The manipulation check of rq1x keeps only (model, salted hash of the object type, correct): the
models' written answers are left out.

Usage: python extract.py [ARCHIVE_ROOT]
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ARCHIVE = Path(sys.argv[1] if len(sys.argv) > 1 else
               Path.home() / "Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive")
FIX = "text-wm-fix20"  # the checkout the three v2 analyses ran in (provenance paths); hashes are checked below
MODELS_FEWSHOT = ("qwen3-8b-fewshot", "llama3.1-8b-fewshot")  # W2W checkpoints are excluded (licence)
SIZE_TAGS = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b")
# rq1_score arms kept: those rq1x's analysis reads (aligned, swapped, absent, the extra-mention pair) and the
# example-set-2 and -3 pairs (rq1_v2 per_example_set); the full-state and ignore-the-goal arms are left out.
RQ1_ARMS = ("aligned", "swapped", "absent", "aligned_plus", "swapped_plus",
            "aligned_set2", "swapped_set2", "aligned_set3", "swapped_set3")
COLUMNS = ["shard", "model", "transition_id", "condition", "game_id", "L", "L_first", "p_success", "first_mass"]
FLOATS = ("L", "L_first", "p_success", "first_mass")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def obj_id(obj: str) -> str:
    return hashlib.sha256(f"tw|{obj}".encode()).hexdigest()[:12]


def committed_inputs() -> dict[str, str]:
    """path relative to runs/ -> SHA-256, from the provenance of every committed metrics file this group backs."""
    out: dict[str, str] = {}
    for name in ("rq1v_v2_metrics.json", "rq1x_v2_metrics.json", "size_v2_metrics.json", "rq1_v2_metrics.json"):
        pv = json.loads((REPO / "notes" / name).read_text())["provenance"]
        for path, h in pv["input_sha256"].items():
            rel = path.split("/runs/", 1)[1]
            if out.get(rel, h) != h:
                raise SystemExit(f"{rel}: different hashes across metrics files")
            out[rel] = h
    return out


def write_gz_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=9) as gz:
        gz.write(buf.getvalue().encode())


def fl(x) -> str:
    x = float(x)
    return "nan" if x != x else repr(x)


def main() -> None:
    want = committed_inputs()
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    sources: dict[str, dict] = {}

    def read_run(run: str, keep_models: tuple[str, ...], arms: tuple[str, ...] | None = None) -> tuple[list[list[str]], list[dict]]:
        root = ARCHIVE / FIX / "runs" / run
        shards = sorted(p for p in root.glob("shard_*_of_*") if p.is_dir())
        rows, src = [], []
        for p in shards:
            f = p / "scoring.jsonl"
            rel = f"{run}/{p.name}/scoring.jsonl"
            h = sha(f)
            if want.get(rel) != h:
                raise SystemExit(f"{rel}: hash {h} is not the one the committed analysis read ({want.get(rel)})")
            src.append({"file": f"{FIX}/runs/{rel}", "git_sha": (p / "git_sha").read_text().strip(), "sha256": h})
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["model"] not in keep_models or (arms is not None and r["condition"] not in arms):
                    continue
                ch = r["L_first"] - r["L"]
                if not (ch == r["c_hat"] or (ch != ch and r["c_hat"] != r["c_hat"])):
                    raise SystemExit(f"{rel}: c_hat is not L_first - L for {r['transition_id']}/{r['condition']}")
                vals = [fl(r[k]) for k in FLOATS]
                if r["L_first"] == r["L"]:  # one-token (yes/no) scores: L_first is L, bit for bit
                    vals[1] = "="
                rows.append([p.name, r["model"], r["transition_id"], r["condition"], r["game_id"]] + vals)
        return rows, src

    # 1. rq1v_score (yes/no readout and counterfactual task), both few-shot models
    rows, src = read_run("rq1v_score", MODELS_FEWSHOT)
    write_gz_csv(data / "rq1v_score.csv.gz", COLUMNS, rows)
    sources["rq1v_score.csv.gz"] = {"records": len(rows), "sources": src}

    # 2. rq1x_score (object-free goal, working actions) and its base rq1_score (all 13 arms of the two
    #    few-shot models; the 2 W2W models' records are dropped)
    for run in ("rq1x_score", "rq1_score"):
        rows, src = read_run(run, MODELS_FEWSHOT, RQ1_ARMS if run == "rq1_score" else None)
        write_gz_csv(data / f"{run}.csv.gz", COLUMNS, rows)
        sources[f"{run}.csv.gz"] = {"records": len(rows), "sources": src}

    # manipulation check (rq1x_score shard 0): answers left out, object type as a salted hash
    root = ARCHIVE / FIX / "runs" / "rq1x_score" / "shard_00_of_08"
    f = root / "checks.jsonl"
    h = sha(f)
    assert want["rq1x_score/shard_00_of_08/checks.jsonl"] == h
    checks = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    write_gz_csv(data / "rq1x_checks.csv.gz", ["shard", "model", "object_id", "correct"],
                 [[root.name, c["model"], obj_id(c["object"]), "1" if c["correct"] else "0"] for c in checks])
    sources["rq1x_checks.csv.gz"] = {"records": len(checks), "note": "object_id = sha256('tw|' + object type)[:12]; "
                                     "the models' written answers are not included",
                                     "sources": [{"file": f"{FIX}/runs/rq1x_score/shard_00_of_08/checks.jsonl",
                                                  "git_sha": (root / "git_sha").read_text().strip(), "sha256": h}]}

    # 3. size series, one run per model
    rows, src = [], []
    for tag in SIZE_TAGS:
        r, s = read_run(f"size_score_{tag}", (tag,))
        rows += [[f"size_score_{tag}/{x[0]}"] + x[1:] for x in r]
        src += s
    write_gz_csv(data / "size_score.csv.gz", COLUMNS, rows)
    sources["size_score.csv.gz"] = {"records": len(rows), "note": "shard column is <run>/<shard>", "sources": src}

    # items: not duplicated here; recompute.py reads them from repro/rq2-headline-inputs.tar.gz
    # (the archive's copies lack only the hidden_state field, which these analyses do not read; its manifest
    # records the original SHA-256, checked here against the one the committed analyses read)
    items = {}
    with tarfile.open(REPO / "repro" / "rq2-headline-inputs.tar.gz") as tf:
        manifest = json.loads(tf.extractfile("rq2_release/MANIFEST.json").read())
        for s in ("rq12_transitions_s0", "rq12_transitions_s1", "rq12_transitions_s2"):
            b = tf.extractfile(f"{s}/transitions.jsonl").read()
            hh = hashlib.sha256(b).hexdigest()
            m = manifest["files"][f"{s}/transitions.jsonl"]
            assert m["sha256"] == hh and m["original_sha256"] == want[f"{s}/transitions.jsonl"], s
            items[s] = {"file": f"repro/rq2-headline-inputs.tar.gz:{s}/transitions.jsonl", "sha256": hh,
                        "original_sha256_read_by_committed_analysis": m["original_sha256"],
                        "fields_removed": m.get("fields_removed")}
    out = {"archive_root": "text-wm-runs-archive (local copy of the cluster checkouts)",
           "files": sources, "items_read_by_recompute": items,
           "excluded": "records of w2w-llama3.1-8b and w2w-qwen2.5-7b (X1AOX1A/WorldModel-*) in rq1_score"}
    (data / "SOURCES.json").write_text(json.dumps(out, indent=2) + "\n")
    for p in sorted(data.iterdir()):
        print(f"{p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
