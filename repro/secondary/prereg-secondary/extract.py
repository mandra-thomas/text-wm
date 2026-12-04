"""Build data/ for the prereg-secondary group from the original run folders (run by the authors, not the grader).

    python repro/secondary/prereg-secondary/extract.py [ARCHIVE_ROOT]

ARCHIVE_ROOT defaults to ~/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive. Only numbers, opaque ids
(transition ids t_NNNNNN, game ids valid_unseen/k), condition and model labels are written; no prompt, observation,
generated text or object name. The confirmatory items (rq12_transitions_s0..s2) and the RQ2 scores (rq2_score) are
not copied: they ship in repro/rq2-headline-inputs.tar.gz and recompute.py reads them from there.

Part 1, audit analyses (notes/audit_metrics.json; run text-wm-fix20/runs/audit_analysis, commit 28b4d30). Inputs per
its config.json: rq1_score, rq1x_score (+ checks.jsonl), rq1v_score, thinking_probe, size_score_qwen3-*. Word2World
checkpoint records (model w2w-*) in rq1_score are dropped.

Part 2, RQ1 (notes/rq1_v2_metrics.json, run rq1_analysis_v2 at 28b4d30; notes/rq1_metrics.json, run rq1_analysis at
de40795 in text-wm-fix12): rq1_score scores (shared with part 1) and the class label of every written prediction
under each commit's parser. Part 3, RQ3 (text-wm-fix11/runs/rq3, analysis at ddeabc2): numeric episode fields.

    python extract.py [ARCHIVE_ROOT] [audit] [rq3] [rq1]    # default: all three
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

ARCHIVE = Path(sys.argv[1] if len(sys.argv) > 1 else
               Path.home() / "Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive")
REPO = Path.home() / "Documents/school-ms/fall-2026/cse-8803-llm/text-wm-pilot"  # has every commit
OUT = Path(__file__).resolve().parent / "data"
FEWSHOT = ("qwen3-8b-fewshot", "llama3.1-8b-fewshot")
SIZES = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b")
SOURCES: dict[str, list] = {}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def obj_hash(name: str) -> str:
    return hashlib.sha256(("tw|" + name).encode()).hexdigest()[:12]


def read(p: Path, src: list) -> list[dict]:
    src.append({"file": str(p.relative_to(ARCHIVE)), "sha256": sha(p),
                "git_sha": (p.parent / "git_sha").read_text().strip() if (p.parent / "git_sha").exists() else None})
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write(name: str, columns: list[str], rows: list[list], sources: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write((json.dumps({"columns": columns}) + "\n").encode())
        for r in rows:
            gz.write((json.dumps(r) + "\n").encode())
    SOURCES[name] = sources
    print(f"{name}: {len(rows)} rows, {(OUT / name).stat().st_size} bytes")


def shards(run: Path) -> list[Path]:
    return sorted(run.glob("shard_*_of_*"))


def rq1_scores(run: Path) -> None:
    """rq1_score scoring.jsonl, Qwen3-8B and Llama-3.1-8B few-shot rows only (Word2World rows dropped), every condition,
    L only. The audit reads L for the plain, ignore-note, full-layout and absent arms; RQ1's item check counts the
    (model, item, condition) keys. The RQ2-secondary block of the RQ1 files is backed by the alfworld-readouts group."""
    src: list = []
    rows = []
    dropped = 0
    for sh in shards(run):
        for s in read(sh / "scoring.jsonl", src):
            if s["model"].startswith("w2w-"):
                dropped += 1
                continue
            assert s["model"] in FEWSHOT, s["model"]
            rows.append([s["model"], s["transition_id"], s["condition"], s["L"]])
    print(f"rq1_score: dropped {dropped} Word2World rows")
    write("rq1_score.jsonl.gz", ["model", "transition_id", "condition", "L"], rows, src)


LABELLER = r"""
import json, sys
from wf.scoring.parser import parse_prediction
from wf.tools.parser_audit import parser_version
meta = {}
for p in sys.argv[2:]:
    if p.endswith("transitions.jsonl"):
        for line in open(p, encoding="utf-8"):
            t = json.loads(line)
            meta[t["id"]] = (t.get("goal_object"), t["action"])
out = {"parser_version": parser_version(), "labels": []}
for p in sys.argv[2:]:
    if p.endswith("generations.jsonl"):
        for line in open(p, encoding="utf-8"):
            g = json.loads(line)
            if g["model"].startswith("w2w-"):
                continue
            go, act = meta[g["transition_id"]]
            out["labels"].append([g["model"], g["transition_id"], g["condition"], parse_prediction(g["generated"], go, act),
                                  g["generated_class"]])
json.dump(out, open(sys.argv[1], "w"))
"""


def rq1_labels(run: Path, items: list[Path]) -> None:
    """The written predictions' class labels from each analysis's parser, computed here; no generated text is kept.

    rq1_analysis_v2 (28b4d30) re-reads every prediction with the parser at 28b4d30 (version 3c25d40cc71529e2);
    rq1_analysis (de40795, notes/rq1_metrics.json) used the parser at de40795. Each commit's wf/ is unpacked from git
    into a temporary folder and run in its own subprocess. Word2World rows are skipped."""
    import subprocess
    import tempfile
    repo = Path(__file__).resolve().parents[3]
    src: list = []
    gens = [sh / "generations.jsonl" for sh in shards(run)]
    for p in gens + items:
        src.append({"file": str(p.relative_to(ARCHIVE)), "sha256": sha(p),
                    "git_sha": (p.parent / "git_sha").read_text().strip()})
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "label.py"
        script.write_text(LABELLER)
        for name, commit in (("v2", "28b4d30"), ("v1", "de40795")):
            code = Path(tmp) / commit
            code.mkdir()
            arc = subprocess.run(["git", "-C", str(REPO), "archive", commit, "wf"], check=True, capture_output=True).stdout
            subprocess.run(["tar", "-x", "-C", str(code)], input=arc, check=True)
            out = Path(tmp) / f"{name}.json"
            subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(code)!r}); "
                            f"exec(open({str(script)!r}).read())", str(out), *map(str, items + gens)], check=True)
            res[name] = json.loads(out.read_text())
    v1, v2 = res["v1"]["labels"], res["v2"]["labels"]
    assert [r[:3] for r in v1] == [r[:3] for r in v2]
    stored_eq = sum(a[4] == a[3] for a in v1)
    print(f"labels: {len(v2)}; v1 parser {res['v1']['parser_version']}, v2 parser {res['v2']['parser_version']}; "
          f"labels stored at scoring time equal to v1 in {stored_eq}; v1 != v2 in {sum(a[3] != b[3] for a, b in zip(v1, v2))}")
    rows = [[b[0], b[1], b[2], b[3], a[3]] for a, b in zip(v1, v2)]
    write("rq1_prediction_labels.jsonl.gz", ["model", "transition_id", "condition", "class_parser_28b4d30",
                                             "class_parser_de40795"], rows, src)
    SOURCES["_rq1_parsers"] = [{"commit": "28b4d30", "parser_version": res["v2"]["parser_version"]},
                               {"commit": "de40795", "parser_version": res["v1"]["parser_version"]}]


def audit() -> None:
    fix20 = ARCHIVE / "text-wm-fix20" / "runs"
    cfg = json.loads((fix20 / "audit_analysis" / "config.json").read_text())["inputs"]
    rq1_scores(fix20 / cfg["rq1_score"])
    # rq1x_score: every row (object-free description arms; aligned/swapped/absent on successes)
    src, rows = [], []
    checks = []
    for sh in shards(fix20 / cfg["rq1x_score"]):
        for s in read(sh / "scoring.jsonl", src):
            assert s["model"] in FEWSHOT
            rows.append([s["model"], s["transition_id"], s["condition"], s["L"]])
        if (sh / "checks.jsonl").exists():
            for c in read(sh / "checks.jsonl", src):
                checks.append([c["model"], obj_hash(c["object"]), c["correct"]])
    write("rq1x_score.jsonl.gz", ["model", "transition_id", "condition", "L"], rows, src)
    write("rq1x_checks.jsonl.gz", ["model", "object_sha12", "correct"], checks, list(src))
    # rq1v_score: the yes/no arms used by the top-candidate tie count
    src, rows = [], []
    for sh in shards(fix20 / cfg["rq1v_score"]):
        for s in read(sh / "scoring.jsonl", src):
            assert s["model"] in FEWSHOT
            if s["condition"] in ("yn_aligned", "yn_absent"):
                rows.append([s["model"], s["transition_id"], s["condition"], s["L"]])
    write("rq1v_score.jsonl.gz", ["model", "transition_id", "condition", "L"], rows, src)
    # thinking probe: L after reasoning (finished answers), aligned and swapped only; no text
    src = []
    think = read(fix20 / cfg["thinking_probe"] / "thinking.jsonl", src)
    rows = [[r["transition_id"], r["condition"], r.get("L")] for r in think if r["condition"] in ("aligned", "swapped")]
    write("thinking_probe.jsonl.gz", ["transition_id", "condition", "L"], rows, src)
    # size scores: yes/no arms (L and the stored p_success; p_success is not always sigmoid(L) bit for bit)
    src, rows = [], []
    for tag, run in cfg["size_scores"].items():
        for sh in shards(fix20 / run):
            got = [s for s in read(sh / "scoring.jsonl", src) if s["model"] == tag and s["condition"].startswith("yn_")]
            rows += [[s["model"], s["transition_id"], s["condition"], s["L"], s["p_success"]] for s in got]
    write("size_scores.jsonl.gz", ["model", "transition_id", "condition", "L", "p_success"], rows, src)
    SOURCES["_audit_run"] = [{"run": "text-wm-fix20/runs/audit_analysis",
                              "git_sha": (fix20 / "audit_analysis" / "git_sha").read_text().strip(),
                              "metrics_sha256": sha(fix20 / "audit_analysis" / "metrics.json")}]


EP_FIELDS = ("game_id", "condition", "arm", "retention", "schedule_seed", "success", "steps", "delivered_errors",
             "planned_errors", "shortfall", "fallbacks", "restarts", "copied_from_baseline")


def rq3() -> None:
    """RQ3 episodes (text-wm-fix11/runs/rq3, commit ddeabc2): the episode fields wf.analysis.rq3_stats.rq3_summary reads.

    Per episode: design labels (game, condition, arm, retention, schedule seed), outcome (success, steps), error
    accounting (delivered/planned errors, shortfall, fallbacks, restart steps, copied flag). Per step: the two
    format-error flags, and the executed action as an opaque integer (its order of first appearance within the
    game), which keeps the step-for-step equality the determinism check tests and nothing else.
    """
    run = ARCHIVE / "text-wm-fix11" / "runs" / "rq3"
    src: list = []
    out = []
    codes: dict[str, dict[str, int]] = {}
    for sh in shards(run):
        for e in read(sh / "episodes.jsonl", src):
            ids = codes.setdefault(e["game_id"], {})
            rec = {k: e[k] for k in EP_FIELDS if k in e}
            assert isinstance(rec.get("restarts", []), list) and all(isinstance(x, int) for x in rec.get("restarts", []))
            rec["executed"] = [ids.setdefault(st["executed"], len(ids)) for st in e["trace"]]
            rec["proposal_format_error"] = [int(bool(st.get("proposal_format_error"))) for st in e["trace"]]
            rec["executed_format_error"] = [int(bool(st.get("executed_format_error"))) for st in e["trace"]]
            out.append(rec)
        for name in ("config.json", "shard.json"):
            src.append({"file": str((sh / name).relative_to(ARCHIVE)), "sha256": sha(sh / name),
                        "git_sha": (sh / "git_sha").read_text().strip()})
    cfg = json.loads((shards(run)[0] / "config.json").read_text())
    games = [g for sh in shards(run) for g in json.loads((sh / "shard.json").read_text())["games"]]
    meta = {"schedule_seeds": cfg["schedule_seeds"], "step_cap": cfg.get("step_cap"), "games": games}
    write("rq3_episodes.jsonl.gz", ["episode"], [[r] for r in out] + [[{"_meta": meta}]], src)
    SOURCES["_rq3_run"] = [{"run": "text-wm-fix11/runs/rq3_analysis",
                            "git_sha": (run.parent / "rq3_analysis" / "git_sha").read_text().strip(),
                            "metrics_sha256": sha(run.parent / "rq3_analysis" / "metrics.json")}]


def rq1() -> None:
    fix20 = ARCHIVE / "text-wm-fix20" / "runs"
    items = [fix20 / s / "transitions.jsonl" for s in ("rq12_transitions_s0", "rq12_transitions_s1", "rq12_transitions_s2")]
    rq1_labels(fix20 / "rq1_score", items)
    SOURCES["_rq1_run"] = [{"run": str(r.relative_to(ARCHIVE)), "git_sha": (r / "git_sha").read_text().strip(),
                            "metrics_sha256": sha(r / "metrics.json")}
                           for r in (fix20 / "rq1_analysis_v2", ARCHIVE / "text-wm-fix12" / "runs" / "rq1_analysis")]


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    parts = sys.argv[2:] or ["audit", "rq3", "rq1"]
    if "audit" in parts:
        audit()
    if "rq3" in parts:
        rq3()
    if "rq1" in parts:
        rq1()
    tarball = Path(__file__).resolve().parents[2] / "rq2-headline-inputs.tar.gz"
    SOURCES["_read_from_shipped_tarball"] = [{"file": "repro/rq2-headline-inputs.tar.gz", "sha256": sha(tarball),
                                              "members": "rq12_transitions_s0..s2/transitions.jsonl (items), "
                                                         "rq2_score/shard_*/scoring.jsonl (RQ2 scores, audit part)"}]
    old = json.loads((OUT / "SOURCES.json").read_text()) if (OUT / "SOURCES.json").exists() else {}
    old.update(SOURCES)
    (OUT / "SOURCES.json").write_text(json.dumps(old, indent=1, sort_keys=True) + "\n")
