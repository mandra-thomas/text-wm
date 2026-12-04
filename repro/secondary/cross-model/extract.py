"""Build repro/secondary/cross-model/data/ from the run folders (run by the authors, not by the grader).

Model families, waves A and B (ALFWorld, the RQ2 item collection). Writes:

- data/items.csv.gz: the analysis's item lists in their original order (rq1x.rq1x_sets on rq12_transitions_s0..s2),
  numbers and labels only: opaque item id, game, role (primary failure / determined success), history length,
  derived flags (contents_or_open, context_determined, history_goal_agnostic, failure) and the arms scored
  (sizes.size_jobs). No task, action, history or observation text.
- data/scores/<run>.csv.gz: per scoring record, in file order, of the models the analyses read: shard, model id,
  item id, condition, L, the two first-token log-probs, and a 12-hex salted hash of the first-token pair (the token
  strings themselves are not stored). L is left empty when it equals the first-token difference exactly (the yes/no
  format). L_first and c_hat are recomputed from these exactly as the scorer computed them (checked bit for bit
  against every record); first_mass = exp(lfp) + exp(lfm) and p_success = sigmoid(L) are recomputed too, and match
  the recorded values to the last bit except where the C library's exp differs (counted in SOURCES.json, at most
  a few parts in 1e16). Floats that are exactly float32 values are written as their shortest float32 text with an
  'f' suffix (lossless; checked on every value); others as repr().
- data/SOURCES.json: source folders, their git_sha, and the SHA-256 of every file read.

Every scoring.jsonl read is checked against the SHA-256 the analysis itself recorded in its provenance block
(notes/families_metrics.json for wave A, notes/families_waveb_metrics_2026-11-26.json for wave B).

Usage: python extract.py   (paths below; code imported from the families-waveb-0ef4672 snapshot)
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # the submission worktree
SCRATCH = REPO.parent
ARCHIVE = Path(os.path.expanduser("~/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive"))
ICE = SCRATCH / "ice" / "waveb53"  # fetched from the cluster checkout text-wm-fix53 (symlinks resolved)
SNAPSHOT = REPO / "repro" / "snapshots" / "families-waveb-0ef4672.tar.gz"
METRICS = {"A": REPO / "notes" / "families_metrics.json", "B": REPO / "notes" / "families_waveb_metrics_2026-11-26.json"}

# run -> (where it is read from, {model id kept: conditions kept or None for all})
WAVEB_TAGS = ("ministral3-8b-it", "qwen3.5-9b", "qwen3.5-9b-plain", "qwen3.5-9b-base-plain", "gemma4-e4b-it",
              "qwen3.8-27b", "gemma4-31b-it")
RESCORE = ("gemma2-9b-it", "llama3.1-8b", "mistral-7b-v0.3", "qwen3-32b", "qwen3-8b")
TWO = ["aligned", "swapped", "absent"]
YN = ["yn_aligned", "yn_swapped", "yn_absent"]
RUNS: dict[str, tuple[Path, dict[str, list[str] | None]]] = {}
for t in WAVEB_TAGS:
    RUNS[f"family_score_{t}"] = (ICE / f"family_score_{t}", {t: None})
for t in RESCORE:
    RUNS[f"family_rescore_{t}"] = (ICE / f"family_rescore_{t}", {f"{t}-serve2": TWO + YN})
RUNS["family_placement_gemma4-e4b-it"] = (ICE / "family_placement_gemma4-e4b-it", {"gemma4-e4b-it-firstturn": None})
RUNS["family_nopreserve_qwen3.8-27b"] = (ICE / "family_nopreserve_qwen3.8-27b", {"qwen3.8-27b-nopreserve": None})
# wave A scoring runs (also wave B's original-environment Gemma 2 and Mistral scores)
for t in ("gemma2-9b-it", "mistral-7b-v0.3", "llama3.2-1b", "llama3.2-3b"):
    RUNS[f"family_score_{t}"] = (ARCHIVE / "text-wm-fix21" / "runs" / f"family_score_{t}", {t: None})
RUNS["family_placement_mistral-7b-v0.3"] = (ARCHIVE / "text-wm-fix22" / "runs" / "family_placement_mistral-7b-v0.3",
                                            {"mistral-7b-v0.3-firstturn": None})
# references (wave A) / original-environment references (wave B); only the records the analysis reads
RUNS["rq1_score"] = (ARCHIVE / "text-wm-fix21" / "runs" / "rq1_score", {"llama3.1-8b-fewshot": TWO})
RUNS["rq1v_score"] = (ARCHIVE / "text-wm-fix21" / "runs" / "rq1v_score", {"llama3.1-8b-fewshot": YN})
RUNS["rq1x_score"] = (ARCHIVE / "text-wm-fix21" / "runs" / "rq1x_score", {"llama3.1-8b-fewshot": TWO})
RUNS["size_score_qwen3-8b"] = (ARCHIVE / "text-wm-fix21" / "runs" / "size_score_qwen3-8b", {"qwen3-8b": TWO + YN})
RUNS["size_score_qwen3-32b"] = (ARCHIVE / "text-wm-fix20" / "runs" / "size_score_qwen3-32b", {"qwen3-32b": TWO + YN})
TRANSITIONS = [ARCHIVE / "text-wm-fix21" / "runs" / f"rq12_transitions_s{i}" / "transitions.jsonl" for i in range(3)]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tok_hash(plus: str, minus: str) -> str:
    """The first-token pair as families.first_token_coverage keys it, salted-hashed (no token text stored)."""
    return hashlib.sha256(("tw|" + f"{plus!r} vs {minus!r}").encode()).hexdigest()[:12]


def provenance_hashes() -> dict[str, str]:
    """{'<run>/<shard or file>...': sha256} from both committed metrics files (suffix after '/runs/')."""
    out: dict[str, str] = {}
    for f in METRICS.values():
        for k, v in json.loads(f.read_text())["provenance"]["input_sha256"].items():
            key = k.split("/runs/", 1)[1]
            if key in out and out[key] != v:
                raise SystemExit(f"two analyses read different versions of {key}")
            out[key] = v
    return out


def same(x: float, y: float) -> bool:
    return x == y or (x != x and y != y)


def enc(v: float) -> str:
    """Lossless text for a float64: a value that is exactly a float32 (the first-token log-probs) is written as the
    shortest float32 text with an 'f' suffix; anything else as repr()."""
    import numpy as np

    if v == v and not math.isinf(v):
        f32 = np.float32(v)
        if float(f32) == v:
            s = str(f32)
            if float(np.float32(s)) == v:
                return s + "f"
    return repr(v)


def dec(s: str) -> float:
    import numpy as np

    return float(np.float32(s[:-1])) if s.endswith("f") else float(s)


def write_gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=9) as gz:
        gz.write(text.encode())


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    with tarfile.open(SNAPSHOT) as tf:
        tf.extractall(tmp, filter="data")
    sys.path.insert(0, str(tmp / "families-waveb-0ef4672"))
    from wf import rq1x, sizes
    from wf.util import read_jsonl, sigmoid

    prov = provenance_hashes()
    sources: dict[str, dict] = {}
    data = HERE / "data"

    # ---- items ----
    trans = []
    tsrc = []
    for p in TRANSITIONS:
        rel = p.relative_to(ARCHIVE)
        h = sha256(p)
        if h != prov[f"{p.parent.name}/transitions.jsonl"]:
            raise SystemExit(f"{p}: not the file the analyses read")
        tsrc.append({"path": str(rel), "git_sha": (p.parent / "git_sha").read_text().strip()
                     if (p.parent / "git_sha").exists() else None, "sha256": h})
        trans += read_jsonl(p)
    sets = rq1x.rq1x_sets(trans)
    primary, successes = sets["primary"], sets["successes"]
    arms = {}
    for t, a in sizes.size_jobs(primary, successes):
        arms.setdefault(t["id"], []).append(a)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "game_id", "role", "history_len", "contents_or_open", "context_determined",
                "history_goal_agnostic", "failure", "arms"])
    for role, items in (("primary", primary), ("success", successes)):
        for t in items:
            w.writerow([t["id"], t["game_id"], role, t.get("history_len", 0),
                        int(t.get("determination_reason") == "contents_or_open_state"),
                        int(bool(t.get("context_determined"))), int(bool(t.get("history_goal_agnostic", True))),
                        int((t.get("true_obs") or "").strip() == "Nothing happens."), "|".join(arms.get(t["id"], []))])
    write_gz(data / "items.csv.gz", buf.getvalue())
    sources["items.csv.gz"] = {"built_with": "rq1x.rq1x_sets + sizes.size_jobs at families-waveb-0ef4672",
                               "sources": tsrc, "n_primary": len(primary), "n_successes": len(successes)}

    # ---- scores ----
    for run, (root, keep) in RUNS.items():
        shards = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("shard_"))
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["shard", "model", "id", "condition", "L", "lfp", "lfm", "ftp"])
        src = []
        n = n_fm = n_ps = 0
        worst = 0.0
        for k, sh in enumerate(shards):
            f = sh / "scoring.jsonl"
            h = sha256(f)
            key = f"{run}/{sh.name}/scoring.jsonl"
            if prov.get(key) != h:
                raise SystemExit(f"{f}: sha256 {h} is not the one the analysis recorded ({prov.get(key)})")
            src.append({"shard_index": k, "path": str(f.relative_to(ARCHIVE) if ARCHIVE in f.parents else
                                                      Path("ice/text-wm-fix53/runs") / f.relative_to(ICE)),
                        "git_sha": (sh / "git_sha").read_text().strip(), "sha256": h})
            for x in read_jsonl(f):
                conds = keep.get(x["model"], False)
                if conds is False or (conds is not None and x["condition"] not in conds):
                    continue
                L, a, b = x["L"], x["logp_first_plus"], x["logp_first_minus"]
                # the scorer's derived fields, recomputed: L_first and c_hat exactly (checked bit for bit)
                Lf = a - b
                assert same(Lf, x["L_first"]), (run, x["transition_id"])
                assert same(Lf - L, x["c_hat"]), (run, x["transition_id"])
                # first_mass = exp(a) + exp(b) and p_success = sigmoid(L) go through math.exp, whose last bit differs
                # between C libraries (the cluster's glibc against this Mac): count those records and the largest
                # relative difference, which bounds what recompute.py's tolerance has to absorb
                for got, rec, cnt in ((math.exp(a) + math.exp(b), x["first_mass"], "fm"), (sigmoid(L), x["p_success"], "ps")):
                    if not same(got, rec):
                        worst = max(worst, abs(got - rec) / abs(rec))
                        if cnt == "fm":
                            n_fm += 1
                        else:
                            n_ps += 1
                for v in (L, a, b):
                    assert dec(enc(v)) == v or (v != v and dec(enc(v)) != dec(enc(v)))
                w.writerow([k, x["model"], x["transition_id"], x["condition"],
                            "" if same(Lf, L) else enc(L), enc(a), enc(b),
                            tok_hash(x.get("first_token_plus", ""), x.get("first_token_minus", ""))])
                n += 1
        write_gz(data / "scores" / f"{run}.csv.gz", buf.getvalue())
        sources[f"scores/{run}.csv.gz"] = {
            "run": run, "models_kept": {m: c for m, c in keep.items()}, "n_records": n,
            "derived_not_bit_identical_on_extracting_machine": {"first_mass": n_fm, "p_success": n_ps,
                                                                "max_relative_difference": worst},
            "sources": src}
        print(run, n, n_fm, n_ps, worst)
    # the analyses' own configurations (run names and model ids only)
    for wave, cfgdir in (("A", ARCHIVE / "text-wm-fix23" / "runs" / "families_analysis"),
                         ("B", ICE / "families_waveb_analysis")):
        src = cfgdir / "config.json"
        (data / f"analysis_config_{wave}.json").write_bytes(src.read_bytes())
        sources[f"analysis_config_{wave}.json"] = {
            "sources": [{"path": str(src.relative_to(ARCHIVE) if ARCHIVE in src.parents else
                                     Path("ice/text-wm-fix53/runs") / src.relative_to(ICE)),
                         "git_sha": (cfgdir / "git_sha").read_text().strip(), "sha256": sha256(src)}]}
    for f in sorted(list(data.rglob("*.csv.gz")) + list(data.glob("analysis_config_*.json"))):
        sources[str(f.relative_to(data))]["sha256_of_this_file"] = sha256(f)
    (data / "SOURCES.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
