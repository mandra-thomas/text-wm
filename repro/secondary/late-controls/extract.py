"""Build data/ for the late-controls group from the run folders (run by the authors, not the grader).

    python repro/secondary/late-controls/extract.py [posttrain] [bayesenv] [bridge]

Set LATE_CONTROLS_ICE to the folder holding the cluster fetch (posttrain/, lexsem/, bayesenv/, bridge/) and
TEXT_WM_ARCHIVE to the run archive root. Run from the repository's top level (a checkout that has every commit: the post-training loader compares scorer
files with `git diff`). Paths to the run folders are the constants below. Only numbers, opaque item ids, game ids,
condition/readout/arm names and boolean flags are written; object names are replaced by salted hashes.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

ICE = Path(os.environ.get("LATE_CONTROLS_ICE", "ice"))  # the folders fetched from the cluster checkout
POSTTRAIN_RUNS = ICE / "posttrain" / "posttrain"   # ICE checkout: runs/posttrain
LEXSEM_RUNS = ICE / "lexsem" / "lexsem"            # ICE checkout: runs/lexsem
BAYESENV_RUNS = ICE / "bayesenv" / "runs"
BRIDGE_RUNS = ICE / "bridge" / "runs"
ARCHIVE = Path(os.environ.get("TEXT_WM_ARCHIVE", Path.home() / "Documents/school-ms/fall-2026/cse-8803-llm/"
                                                               "text-wm-runs-archive"))
BRIDGE_ITEM_RUNS = ARCHIVE / "text-wm-fix17" / "runs"  # rq12_transitions_s0..s2 (the analysis's sources)

EXCLUDED_ARMS = {"w2w-llama_w2w"}  # X1AOX1A/WorldModel-* (licence "other"): outputs not redistributed


def h(x: str) -> str:
    return "h_" + hashlib.sha256(("tw|" + x).encode()).hexdigest()[:12]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def f2s(x) -> str:
    return "" if x is None else repr(float(x))


def write_csv_gz(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(buf.getvalue().encode())


SOURCES: dict = {}


def _rel(p: Path) -> str:
    for root, label in ((ICE, "ice"), (ARCHIVE, "archive")):
        try:
            return f"{label}:{p.relative_to(root)}"
        except ValueError:
            pass
    raise ValueError(p)


def record_sources(data_file: str, folders: list[Path], files_read: list[Path], _root: Path, label: str) -> None:
    """Paths are relative to the ICE fetch ("ice:", the cluster checkout's runs/ folders) or to the run archive
    root ("archive:")."""
    ent = SOURCES.setdefault(data_file, {"source_root": label, "runs": {}})
    for d in folders:
        sha = (d / "git_sha").read_text().strip() if (d / "git_sha").exists() else None
        ent["runs"].setdefault(_rel(d), {"git_sha": sha, "files": {}})
    for f in files_read:
        run = max((d for d in folders if d in f.parents), key=lambda d: len(d.parts), default=None)
        key = _rel(run) if run else "(other)"
        ent["runs"].setdefault(key, {"git_sha": None, "files": {}})["files"][_rel(f)] = sha256(f)


# ---------------------------------------------------------------- post-training pilot

def extract_posttrain() -> None:
    from wf import posttrain as P
    from wf import posttrain_analysis as A

    arms = [a for a in P.ARMS if (POSTTRAIN_RUNS / a / "scoring.jsonl").exists() and a not in EXCLUDED_ARMS]
    items: dict[str, tuple] = {}
    cells, recog, meta = [], [], {}
    folders, files = [], []
    for a in arms:
        x = A.load_arm(POSTTRAIN_RUNS, a, LEXSEM_RUNS if a in P.LEXSEM_REUSE else None)
        if a in P.LEXSEM_REUSE and not x["reuse"].get("ok"):
            raise SystemExit(f"{a}: lexsem merge refused: {x['reuse']}")
        d = POSTTRAIN_RUNS / a
        folders.append(d)
        files += [d / "scoring.jsonl", d / "git_sha", d / "STATUS.md"] + \
            ([d / "recognition.jsonl"] if (d / "recognition.jsonl").exists() else [])
        meta[a] = {"reuse": x["reuse"], "commit": x["commit"], "status_pass": "PASS" in x["status"]}
        plain7 = a.endswith("_plain7")
        for r in list(x["fail"].values()) + list(x["succ"].values()):
            key = (r["item_set"], r["stratum"], r["game_id"], bool(r.get("fewshot_object")),
                   h(r["goal_object"]) if r.get("goal_object") else "")
            if items.setdefault(r["id"], key) != key:
                raise SystemExit(f"item metadata differs across arms: {r['id']}")
            for c in r["scores"]:
                if plain7 and c != P.NEUTRAL:
                    continue  # D-PT3 read only this arm's gate, which uses the neutral task alone
                first, full, yn = (A.readout(r, c, ro) for ro in ("first", "full", "yn"))
                mf = A.mass(r, c, "first") if c == P.NEUTRAL else None
                my = A.mass(r, c, "yn") if c == P.NEUTRAL else None
                if first is None and full is None and yn is None:
                    continue
                cells.append([a, r["id"], c, f2s(first), f2s(full), f2s(yn), f2s(mf), f2s(my)])
        for obj, passed in sorted(x["recognition"].items()):
            recog.append([a, h(obj), int(bool(passed))])
    for lx in sorted(set(P.LEXSEM_REUSE.values())):
        for suf in (".jsonl", "_env.json", "_commit.txt", "_gpu.txt"):
            if (LEXSEM_RUNS / f"{lx}{suf}").exists():
                files.append(LEXSEM_RUNS / f"{lx}{suf}")
    write_csv_gz(DATA / "posttrain_items.csv.gz", ["id", "item_set", "stratum", "game_id", "fewshot_object",
                                                   "goal_object_hash"],
                 [[i, *k[:3], int(k[3]), k[4]] for i, k in sorted(items.items())])
    write_csv_gz(DATA / "posttrain_cells.csv.gz",
                 ["arm", "id", "cond", "first", "full", "yn", "mass_first", "mass_yn"], cells)
    write_csv_gz(DATA / "posttrain_recognition.csv.gz", ["arm", "goal_object_hash", "passed"], recog)
    (DATA / "posttrain_arms.json").write_text(json.dumps({"arm_order": arms, "arms": meta}, indent=1) + "\n")
    for f in ("posttrain_items.csv.gz", "posttrain_cells.csv.gz", "posttrain_recognition.csv.gz",
              "posttrain_arms.json"):
        record_sources(f, folders + [LEXSEM_RUNS], files, ICE, "ICE checkout (runs/posttrain, runs/lexsem)")
    print(f"posttrain: {len(arms)} arms, {len(items)} items, {len(cells)} cells")


# ---------------------------------------------------------------- controlled Bayesian environment

def extract_bayesenv() -> None:
    cfg = json.loads((BAYESENV_RUNS / "bayesenv_analysis" / "config.json").read_text())
    rows, meta, folders_all, files = [], {"analysis_config": cfg, "models": {}}, [], []
    files.append(BAYESENV_RUNS / "bayesenv_analysis" / "config.json")
    for tag, m in cfg["models"].items():
        mm = {}
        for role in ("main", "xgpu"):
            folders = sorted(p for p in (BAYESENV_RUNS / m[role]).glob("shard_*_of_*") if p.is_dir())
            folders_all += folders
            mm[f"{role}_design"] = json.loads((folders[0] / "config.json").read_text()).get("design", {})
            for f in folders:
                files += [f / "scoring.jsonl", f / "config.json", f / "git_sha", f / "STATUS.md"]
                for line in (f / "scoring.jsonl").read_text().splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for key, v in r["scores"].items():
                        rows.append([tag, role, r["space"], r["gen"], r["hist"], r["k"], key,
                                     f2s(v["lp_a"]), f2s(v["lp_b"]), f2s(v["z_a"]), f2s(v["z_b"])])
        cdir = BAYESENV_RUNS / m["checks"]
        folders_all.append(cdir)
        files += [cdir / "checks.json", cdir / "git_sha", cdir / "STATUS.md"]
        checks = json.loads((cdir / "checks.json").read_text())
        # sampled-continuation counts and the description check's numbers only; the example texts are dropped
        mm["checks"] = {"description": checks.get("description"),
                        "samples": {k: v for k, v in (checks.get("samples") or {}).items()
                                    if not k.endswith("|examples")}}
        for k, v in mm["checks"]["samples"].items():
            if not all(isinstance(x, (int, float)) for x in v.values()):
                raise SystemExit(f"non-numeric check entry {k}")
        meta["models"][tag] = mm
    write_csv_gz(DATA / "bayesenv_scores.csv.gz",
                 ["model", "run", "space", "gen", "hist", "k", "key", "lp_a", "lp_b", "z_a", "z_b"], rows)
    (DATA / "bayesenv_inputs.json").write_text(json.dumps(meta, indent=1) + "\n")
    folders_all.append(BAYESENV_RUNS / "bayesenv_analysis")
    for f in ("bayesenv_scores.csv.gz", "bayesenv_inputs.json"):
        record_sources(f, folders_all, files, ICE, "ICE checkout (runs/bayesenv_*)")
    print(f"bayesenv: {len(rows)} score cells")


# ---------------------------------------------------------------- natural ALFWorld bridge

def extract_bridge() -> None:
    os.environ["RUNS_DIR"] = str(BRIDGE_ITEM_RUNS)
    from wf import bridge_analysis as BA
    from wf.bridge import item_sets
    from wf.rq2 import load_items, primary_set
    from wf.runs import _item_hash

    cfg = json.loads((BRIDGE_RUNS / "bridge_analysis" / "config.json").read_text())
    sets = item_sets(primary_set(load_items(tuple(cfg["sources"]))))
    items, sub = sets["sample"], sets["subset"]
    hashes = {t["id"]: _item_hash(t) for t in items}
    sub_pos = {t["id"]: k for k, t in enumerate(sub)}
    item_rows = [[t["id"], t["game_id"], int(t.get("history_len") or 0), t.get("determination_reason") or "unknown",
                  int(BA.names_object(t)), sub_pos.get(t["id"], -1)] for t in items]
    if set(sub_pos) - set(hashes):
        raise SystemExit("subset items outside the sample")
    folders, files = [], [BRIDGE_RUNS / "bridge_analysis" / "config.json"]
    for src in cfg["sources"]:
        folders.append(BRIDGE_ITEM_RUNS / src)
        files += [BRIDGE_ITEM_RUNS / src / "transitions.jsonl", BRIDGE_ITEM_RUNS / src / "git_sha"]
    rows = []
    for kind, run_kind in (("score_runs", "score"), ("rescore_runs", "rescore")):
        for model, run in cfg[kind].items():
            for f in sorted(p for p in (BRIDGE_RUNS / run).glob("shard_*_of_*") if p.is_dir()):
                folders.append(f)
                files += [f / "scoring.jsonl", f / "git_sha", f / "STATUS.md"]
                for line in (f / "scoring.jsonl").read_text().splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("model") != model or hashes.get(r["transition_id"]) != r.get("item_hash"):
                        raise SystemExit(f"record check failed: {r['transition_id']}")
                    task, arm, ro = r["job"]
                    rows.append([model, run_kind, r["format"], task, arm, ro, r["transition_id"], f2s(r["L"]),
                                 f2s(r.get("L_first")) if ro == "cand" else "",
                                 f2s(r.get("first_mass")) if ro == "cand" else "",
                                 f2s(r.get("mass")) if ro == "yn" else ""])
    write_csv_gz(DATA / "bridge_items.csv.gz", ["id", "game_id", "history_len", "determination_reason",
                                                "history_names_object", "subset_position"], item_rows)
    write_csv_gz(DATA / "bridge_scores.csv.gz", ["model", "run", "format", "task", "arm", "readout", "id", "L",
                                                 "L_first", "first_mass", "mass"], rows)
    (DATA / "bridge_config.json").write_text(json.dumps({k: cfg[k] for k in ("score_runs", "rescore_runs")},
                                                        indent=1) + "\n")
    folders.append(BRIDGE_RUNS / "bridge_analysis")
    for f in ("bridge_items.csv.gz", "bridge_scores.csv.gz", "bridge_config.json"):
        record_sources(f, folders, files, Path("/"), "ICE checkout (runs/bridge_*) and archive text-wm-fix17/runs")
    print(f"bridge: {len(items)} items, {len(rows)} records")


def main() -> None:
    which = sys.argv[1:] or ["posttrain", "bayesenv", "bridge"]
    DATA.mkdir(exist_ok=True)
    src = DATA / "SOURCES.json"
    if src.exists():
        SOURCES.update(json.loads(src.read_text()))
    for w in which:
        globals()[f"extract_{w}"]()
    src.write_text(json.dumps(SOURCES, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
