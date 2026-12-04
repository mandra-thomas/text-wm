"""Build repro/secondary/lexsem/data/ from the lexsem run folder (run by the authors, not by the grader; kept for
transparency).

Sources:
- ICE run folder `runs/lexsem` (fetched as ice/lexsem/lexsem): the ten arms' score files `<arm>.jsonl`, their floor
  rescorings `<arm>_floor.jsonl`, the base arms' competence successes `<arm>_successes.jsonl`, the item file
  `qwen_plain_items.jsonl` (the only item file the analysis reads) and the recognition checks `<arm>_check.json`.
  Every score file was made at the freeze tag commit 46e255b (`<arm>_commit.txt`, checked here).
- The archived stage-0 index `runs/interp_pilot_stage0/acts/index.jsonl` (archive text-wm-fix41, git_sha 7ade3b9),
  read by the analysis's descriptive "archived stage-0 vs rescored" comparison (`--stage0-index`).

What is kept (numbers and opaque ids only):
- scores: item id (`t_NNNNNN`), game id (`valid_unseen/k`), stratum, and per condition key and format the stored
  floats lp_a, lp_b, z_a, z_b, plus `tok_lp_sum` = Python `sum()` of the stored per-token log-probabilities in stored
  order (the analysis only ever uses that sum; `recompute.py` gives it back as a one-element `tok_lp`, and
  `sum([s]) == s` exactly). Dropped: prompt token counts, token strings, the first generated token, model/revision
  strings (the arm name says which model).
- items: id, game id, stratum, `goal_object_h` (salted hash of the object name), `fewshot_object` (bool),
  `action_is_take` (bool: the action's verb is "take", the only property of the action text the analysis uses),
  target and control scene prevalence (floats).
- checks: form ("desc"/"alias"), `object_h` (same salted hash), passed (bool), in stored order.
- stage-0 index: id, fmt, goal (condition key), d (float), only rows the analysis reads (fmt "yn", goal aligned /
  swapped / swapped_plus, ids among the 450 lexsem items), in stored order.

    python repro/secondary/lexsem/extract.py --ice <ice/lexsem/lexsem> --archive <text-wm-runs-archive>
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FREEZE_COMMIT = "46e255b2a0362de455a9432c53cc85245cd8dd95"
STAGE0_REL = "text-wm-fix41/runs/interp_pilot_stage0"
ARMS = ("qwen_plain", "qwen_block", "llama_chat", "qwen4b_plain", "qwen4b_block", "qwen14b_plain", "qwen14b_block",
        "llama3b_chat", "qwen8b_base_plain", "llama8b_base_plain")
BASE_ARMS = ("qwen8b_base_plain", "llama8b_base_plain")
KEEP = ("lp_a", "lp_b", "z_a", "z_b")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def obj_hash(name: str) -> str:
    return hashlib.sha256(("tw|" + name).encode()).hexdigest()[:12]


def write_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(body)


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def slim_score(r: dict) -> dict:
    scores = {}
    for cond, fmts in r["scores"].items():
        out = {}
        for fmt, s in fmts.items():
            if fmt == "fail":  # only its token sum is read (full two-candidate readout)
                out[fmt] = {"tok_lp_sum": sum(s["tok_lp"])}
                continue
            o = {k: s[k] for k in KEEP if k in s}
            if "tok_lp" in s:
                o["tok_lp_sum"] = sum(s["tok_lp"])
            out[fmt] = o
        scores[cond] = out
    return {"id": r["id"], "game_id": r["game_id"], "stratum": r["stratum"], "scores": scores}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ice", required=True, help="the fetched ICE run folder runs/lexsem")
    ap.add_argument("--archive", required=True, help="the local run archive root (text-wm-runs-archive)")
    a = ap.parse_args()
    ice, arch = Path(a.ice), Path(a.archive)
    sources: dict = {}

    def record(out: Path, srcs: list[Path], run: str, git_sha: str) -> None:
        sources[str(out.relative_to(DATA))] = {
            "source_run": run, "git_sha": git_sha,
            "files": {p.name: sha(p) for p in srcs}}

    # every score file at the freeze commit
    for p in sorted(ice.glob("*_commit.txt")):
        got = p.read_text().strip()
        if got != FREEZE_COMMIT:
            raise SystemExit(f"{p.name}: {got}, not the freeze commit")

    items = jsonl(ice / "qwen_plain_items.jsonl")
    ids = {r["id"] for r in items}
    item_rows = []
    for r in items:
        refs = r.get("references", {})
        row = {"id": r["id"], "game_id": r["game_id"], "stratum": r["stratum"],
               "goal_object_h": obj_hash(r["goal_object"]), "fewshot_object": r["fewshot_object"],
               "action_is_take": r.get("action", "").split(" ")[0] == "take"}
        if "target_prevalence" in refs:
            row["target_prevalence"] = refs["target_prevalence"]
        if "ctrl_prevalence" in refs:
            row["ctrl_prevalence"] = refs["ctrl_prevalence"]
        item_rows.append(row)
    out = DATA / "items.jsonl.gz"
    write_gz(out, item_rows)
    record(out, [ice / "qwen_plain_items.jsonl", ice / "qwen_plain_commit.txt"], "ICE runs/lexsem", FREEZE_COMMIT)

    for arm in ARMS:
        for suffix in ("", "_floor") + (("_successes",) if arm in BASE_ARMS else ()):
            src = ice / f"{arm}{suffix}.jsonl"
            rows = [slim_score(r) for r in jsonl(src)]
            out = DATA / "scores" / f"{arm}{suffix}.jsonl.gz"
            write_gz(out, rows)
            commit = ice / f"{arm}{suffix if suffix != '_successes' else ''}_commit.txt"
            record(out, [src, commit], "ICE runs/lexsem", commit.read_text().strip())
        chk = ice / f"{arm}_check.json"
        if chk.exists():
            rows = [{"form": c["form"], "object_h": obj_hash(c["object"]), "passed": c["passed"]}
                    for c in json.loads(chk.read_text())]
            out = DATA / "checks" / f"{arm}_check.jsonl.gz"
            write_gz(out, rows)
            record(out, [chk, ice / f"{arm}_commit.txt"], "ICE runs/lexsem", FREEZE_COMMIT)

    run0 = arch / STAGE0_REL
    idx = run0 / "acts" / "index.jsonl"
    rows = []
    for line in idx.read_text().splitlines():
        r = json.loads(line)
        if r["fmt"] == "yn" and r["goal"] in ("aligned", "swapped", "swapped_plus") and r["id"] in ids:
            rows.append({"id": r["id"], "fmt": r["fmt"], "goal": r["goal"], "d": r["d"]})
    out = DATA / "stage0_index.jsonl.gz"
    write_gz(out, rows)
    record(out, [idx, run0 / "git_sha"], f"archive {STAGE0_REL}", (run0 / "git_sha").read_text().strip())

    (DATA / "SOURCES.json").write_text(json.dumps(
        {"note": "per data file: the source run, its git_sha, and the SHA-256 of every source file read. ICE runs/lexsem "
                 "is the cluster run folder (fetched copy); the archive path is relative to text-wm-runs-archive/. "
                 "Object names are replaced by sha256('tw|'+name)[:12].",
         "files": sources}, indent=1, sort_keys=True) + "\n")
    total = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    print(f"wrote {len(sources)} data files, {total} bytes")


if __name__ == "__main__":
    main()
