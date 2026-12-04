"""Build data/r3_*.gz for the TextCraft round-3 recompute (r3.py) from the run folders. Run by us, not the grader.

Usage: python extract_r3.py <ice_tcr3_dir> <archive_root> <snapshot_dir_f0ac203>

  ice_tcr3_dir   the cluster runs fetched from ICE checkout text-wm-fix56 (textcraft_r3_score_*, _rescore_*,
                 _envcheck_*, _placement_*, _nopreserve_*, _think_*, textcraft_r3_analysis_dg2)
  archive_root   the local run archive (text-wm-fix42/runs/textcraft_r2_score_* for the environment check's round-2
                 scores; text-wm-fix49/runs/textcraft_r3x_gemma4-e4b-it for D-G1's exploratory run)
  snapshot_dir   repro/snapshots/textcraft-r3-f0ac203.tar.gz extracted (the analysis tag's code and its record file)

What is kept (numbers and opaque labels only; no prompt, recipe, history, action, object or goal text):
  r3_records.jsonl.gz  one line per round-2/3 record, in file order: id, pair_id, kind, population, role,
      failure_class, length_bin, parent_rule, arms, numeric fit_measures, whether a two-item goal line exists, and
      the five properties the analysis derives from text, computed here by the study's own functions:
      overlap_kind(object, goal), parent_subset(record), two_item_partner_done(record), whether the goal sorts before
      its partner (the two-item line's order), the 0/1 predictions of the text heuristics H1, H2, H6, H9 and H2andH9
      (r2_heuristics.features), and for each missing input whether a displayed recipe line makes it
      ("c") or not ("r"); plus item_hash, the record hash the scores were checked against (R.item_hash).
  r3_scores.csv.gz  one row per score: run key, shard index, record index, arm, L; logp_first_plus/minus on the
      two-candidate arms (on every arm but neutral only their difference, as logp_first_plus) and logp_plus/minus on yn_neutral of the per-model runs (the only places the analysis reads
      them). Every score's model tag and item_hash are checked here against the run and the record (the analysis's
      own staleness check), so r3.py restores them instead of storing them per row.
  r3_think.csv.gz  the thinking arm's per-generation flags and counts (forced, forced_reason, n_new_tokens,
      mention flags, boundary_ok); its L values are in r3_scores.csv.gz.
  r3_shards.json  per run key and shard index: the shard's job GPU list (the environment check compares them).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gz_write(path: Path, text: str) -> None:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as g:
        g.write(text.encode("utf-8"))
    path.write_bytes(buf.getvalue())


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _features(features, r: dict):
    """r2_heuristics.features (H1, H2, H6, H9, H2andH9: 0/1 each), or None where it does not apply (not a craft)."""
    try:
        return features(r)
    except Exception:  # noqa: BLE001
        return None


def main(ice: Path, arch: Path, snap: Path) -> None:
    sys.path.insert(0, str(snap))
    from wf.textcraft import r2 as R
    from wf.textcraft import r2_analysis as A
    from wf.textcraft import r3 as R3
    from wf.textcraft import prompts as P
    from wf.textcraft.checker import displayed_outputs
    from wf.textcraft.r2_heuristics import features
    from wf import families as FAM

    rpath = snap / "wf/textcraft/data/r2_items.jsonl"
    spath = snap / "wf/textcraft/data/fewshot.json"
    inputs = json.loads((ice / "textcraft_r3_analysis_dg2/inputs.json").read_text())["inputs"]
    want = {Path(k).name: v for k, v in inputs.items()}
    assert sha(rpath) == want["r2_items.jsonl"] and sha(spath) == want["fewshot.json"], "records differ from the run's"
    records = read_jsonl(rpath)
    shots = P.fewshot_examples(spath)
    idx = {r["id"]: i for i, r in enumerate(records)}
    hashes = {r["id"]: R.item_hash(r, shots) for r in records}
    sources: dict[str, dict] = {}

    out = []
    for r in records:
        fm = r.get("fit_measures")
        if isinstance(fm, str):
            fm = json.loads(fm)
        for v in (fm or {}).values():  # numbers only
            assert all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v), v
        outs = displayed_outputs(r["recipe_lines"])
        out.append({
            "id": r["id"], "pair_id": r["pair_id"], "kind": r["kind"], "population": r["population"],
            "role": r["role"], "failure_class": r["failure_class"], "length_bin": r["length_bin"],
            "parent_rule": r.get("parent_rule"), "arms": r["arms"], "fit_measures": fm,
            "has_both_task_line": bool(r.get("both_task_line")),
            "overlap_kind": A.overlap_kind(r["object"], r["goal"]),
            "parent_subset": A.parent_subset(r) if r["kind"] == "parent" else None,
            "two_item_partner_done": R.two_item_partner_done(r),
            "goal_sorts_first": sorted((r["goal"], r["partner"]))[0] == r["goal"],
            "short_inputs_made_by_display": ["c" if s["name"] in outs else "r" for s in r["short_inputs"]],
            "heuristics": _features(features, r),
            "item_hash": hashes[r["id"]]})
    gz_write(DATA / "r3_records.jsonl.gz", "".join(json.dumps(x, sort_keys=True) + "\n" for x in out))
    sources["r3_records.jsonl.gz"] = {"source": "repro/snapshots/textcraft-r3-f0ac203.tar.gz: wf/textcraft/data/r2_items.jsonl "
                                      "(= the file textcraft_r3_analysis_dg2 read, per its inputs.json)",
                                      "git_sha": "f0ac203", "files": {"r2_items.jsonl": sha(rpath), "fewshot.json": sha(spath)}}

    # (run key, folder, the model tag its scores carry, which logps to keep)
    runs = []
    for t in list(R3.core_tags()) + list(R3.EXTENSION):
        runs.append((f"score:{t}", ice / f"textcraft_r3_score_{t}", t, True, "ice:text-wm-fix56"))
    for t in R3.ENVCHECK_MODELS:
        runs.append((f"rescore:{t}", ice / f"textcraft_r3_rescore_{t}", t + R3.ENVCHECK_SUFFIX, True, "ice:text-wm-fix56"))
        runs.append((f"envcheck:{t}", ice / f"textcraft_r3_envcheck_{t}", t + R3.ENVCHECK_SUFFIX, False, "ice:text-wm-fix56"))
        runs.append((f"r2old:{t}", arch / f"text-wm-fix42/runs/textcraft_r2_score_{t}", t, False, "archive:text-wm-fix42"))
    runs.append(("placement", ice / "textcraft_r3_placement_gemma4-12b-it", "gemma4-12b-it" + FAM.FIRST_TURN, False, "ice:text-wm-fix56"))
    runs.append(("nopreserve", ice / "textcraft_r3_nopreserve_qwen3.8-27b", "qwen3.8-27b" + FAM.NO_PRESERVE, False, "ice:text-wm-fix56"))
    runs.append(("think", ice / "textcraft_r3_think_qwen3.5-9b", R3.THINK_TAG, False, "ice:text-wm-fix56"))
    runs.append(("r3x:gemma4-e4b-it", arch / "text-wm-fix49/runs/textcraft_r3x_gemma4-e4b-it", "gemma4-e4b-it", True, "archive:text-wm-fix49"))

    envsub = {r["id"] for r in __import__("wf.textcraft.r3_score", fromlist=["x"]).envcheck_subset(records)}
    rows = io.StringIO()
    w = csv.writer(rows, lineterminator="\n")
    w.writerow(["run", "shard", "rec", "arm", "L", "logp_first_plus", "logp_first_minus", "logp_plus", "logp_minus"])
    trow = io.StringIO()
    tw = csv.writer(trow, lineterminator="\n")
    tw.writerow(["shard", "rec", "arm", "forced", "forced_reason", "n_new_tokens", "mentions_goal_word",
                 "mentions_crafted_item", "boundary_ok"])
    shards_json: dict[str, list] = {}
    f = lambda x: repr(float(x))  # noqa: E731  full precision, round-trips exactly
    for key, folder, model, logps, origin in runs:
        shard_dirs = sorted(p.parent for p in folder.glob("shard_*/scoring.jsonl"))
        assert shard_dirs, folder
        shards_json[key] = []
        src = {"run": f"{origin}/{folder.name}", "git_sha": {}, "files": {}}
        for k, sd in enumerate(shard_dirs):
            jobs = read_jsonl(sd / "jobs.jsonl") if (sd / "jobs.jsonl").exists() else []
            gl = [j.get("gpu") or None for j in jobs]
            shards_json[key].append({"shard": sd.name, "job_gpus": gl})
            src["git_sha"][sd.name] = (sd / "git_sha").read_text().strip()
            src["files"][f"{sd.name}/scoring.jsonl"] = sha(sd / "scoring.jsonl")
            src["files"][f"{sd.name}/jobs.jsonl"] = sha(sd / "jobs.jsonl") if (sd / "jobs.jsonl").exists() else None
            for s in read_jsonl(sd / "scoring.jsonl"):
                assert s["model"] == model, (key, s["model"])
                if key.startswith("r2old:"):
                    if s["transition_id"] not in envsub:  # only the environment check's 300 records are compared
                        continue
                    # round 2 hashed with the same R.item_hash and records (r2 code identical at 4ccf84b and f0ac203)
                assert s["item_hash"] == hashes[s["transition_id"]], (key, s["transition_id"])
                arm = s["condition"]
                keep_first = logps and not arm.startswith("yn_")
                keep_mass = logps and arm == "yn_neutral"
                # The analysis reads logp_first_plus/minus only as their difference (first-token / tail split), except
                # on the neutral arm, where it also needs each (first-token mass): elsewhere the difference is stored
                # as logp_first_plus with logp_first_minus left empty (read back as 0.0; x - 0.0 == x exactly).
                both = keep_first and arm == "neutral"
                fp = (f(s["logp_first_plus"]) if both else f(s["logp_first_plus"] - s["logp_first_minus"])) if keep_first else ""
                w.writerow([key, k, idx[s["transition_id"]], arm, f(s["L"]), fp,
                            f(s["logp_first_minus"]) if both else "",
                            f(s["logp_plus"]) if keep_mass else "", f(s["logp_minus"]) if keep_mass else ""])
                if key == "think":
                    tw.writerow([k, idx[s["transition_id"]], arm, int(bool(s.get("forced"))), s.get("forced_reason") or "",
                                 s["n_new_tokens"], int(bool(s.get("mentions_goal_word"))),
                                 int(bool(s.get("mentions_crafted_item"))), int(bool(s.get("boundary_ok", True)))])
        sources.setdefault("r3_scores.csv.gz", {})[key] = src
    for reason in {r for r in trow.getvalue().split("\n")[1:] if r for r in [r.split(",")[4]]}:
        assert reason in ("", "cap", "ended unclosed"), reason  # categorical only
    gz_write(DATA / "r3_scores.csv.gz", rows.getvalue())
    gz_write(DATA / "r3_think.csv.gz", trow.getvalue())
    (DATA / "r3_shards.json").write_text(json.dumps(shards_json, indent=1, sort_keys=True) + "\n")
    sources["r3_think.csv.gz"] = {"same sources as": "r3_scores.csv.gz['think']"}
    sources["r3_shards.json"] = {"from": "each shard's jobs.jsonl listed under r3_scores.csv.gz"}
    an = ice / "textcraft_r3_analysis_dg2"
    sources["_analysis_run"] = {"run": "ice:text-wm-fix56/textcraft_r3_analysis_dg2", "git_sha": (an / "git_sha").read_text().strip(),
                                "files": {n: sha(an / n) for n in ("metrics.json", "config.json", "inputs.json")}}
    (DATA / "SOURCES_r3.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
