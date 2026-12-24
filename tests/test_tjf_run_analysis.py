"""TJF run_analysis: provenance binding of analysis inputs to the scorer's run records (planted rows, no model)."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.planted import tjf_plant as P
from wf.research.tjf import params as PR
from wf.research.tjf import run as RUN
from wf.research.tjf import run_analysis as X

PSHA = PR.params_sha()
STAMP = dict(model_rev="rev0", device="NVIDIA L40S", precision="float32", code_commit="c" * 40, params_sha=PSHA,
             run_id="run-1")
MODEL = "llama3.1-8b"
B = 200


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jl(p, rows):
    Path(p).write_text("".join(json.dumps(r) + "\n" for r in rows))


def _write_run(root: Path, pop="B"):
    root.mkdir(parents=True)
    tr, rows = P.make(seed=31, n_games=150)
    with gzip.open(root / f"trajectories_{pop}.jsonl.gz", "wt") as f:
        f.write("".join(json.dumps(t) + "\n" for t in tr))
    (root / "agents_B.json").write_text(json.dumps({"admitted": ["qwen3-8b", "llama3.1-8b"]}))
    sample = [t["traj_hash"] for t in RUN.part1().audit_sample(tr, pop)]
    assert len(sample) == 100
    (root / f"audit_human_{pop}.csv").write_text("traj_hash,answer\n" + "".join(f"{h},FALSE\n" for h in sample))
    _jl(root / f"audit_model_{pop}.jsonl", [{"traj_hash": h, "answer": "FALSE", "params_sha": PSHA} for h in sample])
    (root / f"g4_{pop}.json").write_text(json.dumps(RUN.g4_for(root, pop, tr, RUN.part1())))
    (root / MODEL).mkdir()
    full = [dict(r, pres="full") for r in rows if r["arm"] in ("A1", "A2", "A8")]
    g4 = {"pass": False, "failed": False, "pending": ["model", "human"]}      # as at development time
    for pres, rs in (("event", rows), ("full", full)):
        tag = f"{MODEL}_{pop}_{pres}"
        _jl(root / MODEL / f"scores_{tag}.jsonl", [dict(r, **STAMP) for r in rs])
        gates = {"trajectories_sha256": _sha(root / f"trajectories_{pop}.jsonl.gz"),
                 "routing": {"eval_scores": True}, "model": MODEL, "population": pop, "presentation": pres, **{k: STAMP[k] for k in X.GATE_STAMP},
                 "gates": {"G0": {"single_tokens": True}, "G4": g4, "G-NUM": {"pass": True}}}
        (root / MODEL / f"gates_{tag}.json").write_text(json.dumps(gates))
        _done(root, tag, pop, pres, len(rs))
    return root


def _done(root, tag, pop, pres, n):
    files = {f"scores_{tag}.jsonl": _sha(root / MODEL / f"scores_{tag}.jsonl"), f"gates_{tag}.json": _sha(root / MODEL / f"gates_{tag}.json")}
    (root / MODEL / f"done_{tag}.json").write_text(json.dumps({"model": MODEL, "population": pop, "presentation": pres,
                                                        **{k: STAMP[k] for k in X.STAMP}, "n_rows": n,
                                                        "trajectories_sha256":
                                                            _sha(root / f"trajectories_{pop}.jsonl.gz"),
                                                        "files_sha256": files}))


def _pa67(tmp):
    p = tmp / "pa67.json"
    p.write_text(json.dumps({"natural_verdict_flip_yn_absent": {MODEL: {"C": {"flip_share_d0.25": 0.0201}}}}))
    return p


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return _write_run(tmp_path_factory.mktemp("tjfrun") / "run")


def _copy(base, tmp):
    dst = tmp / "run"; shutil.copytree(base, dst); return dst


def _run(root, tmp, **kw):
    return X.run(root, tmp / "out", MODEL, "B", _pa67(tmp), B=B, params_sha=PSHA, require_clean=False, **kw)


def test_bound_run_is_analysed_once_and_records_provenance(base, tmp_path):
    root = _copy(base, tmp_path)
    m = _run(root, tmp_path)
    od = tmp_path / "out" / "B" / MODEL
    assert {p.name for p in od.iterdir()} == {"metrics.json", "report.md", "SHA256SUMS"}
    sums = dict(reversed(ln.split(None, 1)) for ln in (od / "SHA256SUMS").read_text().splitlines())
    assert sums == {n: _sha(od / n) for n in X.OUT_FILES}
    assert m["results"]["event"]["status"] == "analysed" and m["results"]["full"]["status"] == "analysed"
    pr = m["provenance"]["presentations"]["event"]
    assert pr["stamp"]["device"] == "NVIDIA L40S" and pr["files_sha256"][f"scores_{MODEL}_B_event.jsonl"] == \
        _sha(root / MODEL / f"scores_{MODEL}_B_event.jsonl")
    assert m["provenance"]["pa67"]["file_sha256"] == _sha(tmp_path / "pa67.json")
    t = m["results"]["event"]["pa67_flip_table"]
    assert t["table"] == {"C": {"flip_share_d0.25": 0.0201}}
    assert isinstance(t["beside"], list)
    with pytest.raises(X.ProvenanceError, match="already run once"):
        _run(root, tmp_path)


def _refused(root, tmp, match):
    with pytest.raises(X.ProvenanceError, match=match):
        _run(root, tmp)


def _edit_rows(root, pres, fn, update_done=True):
    tag = f"{MODEL}_B_{pres}"
    p = root / MODEL / f"scores_{tag}.jsonl"
    rows = [json.loads(ln) for ln in p.read_text().splitlines()]
    rows = fn(rows)
    _jl(p, rows)
    if update_done:
        _done(root, tag, "B", pres, len(rows))


def _edit_json(p, fn):
    d = json.loads(p.read_text()); fn(d); p.write_text(json.dumps(d))


def test_refuses_planted_mixed_folders(base, tmp_path):
    def case(name, edit, match):
        t = tmp_path / name; t.mkdir(); root = _copy(base, t); edit(root); _refused(root, t, match)
    def one(k, v):
        return lambda rows: [dict(r, **{k: v}) if i == 5 else r for i, r in enumerate(rows)]
    case("dev", lambda r: _edit_rows(r, "event", one("device", "NVIDIA A40")), "device values")
    case("rev", lambda r: _edit_rows(r, "full", one("model_rev", "rev1")), "model_rev values")
    case("cc", lambda r: _edit_rows(r, "event", one("code_commit", "d" * 40)), "code_commit values")
    case("par", lambda r: _edit_rows(r, "event", lambda rows: [dict(x, params_sha="q" * 64) for x in rows]),
         "params_sha")
    case("after", lambda r: _edit_rows(r, "event", one("lp_yes", -0.1), update_done=False), "changed after the done")
    case("dup", lambda r: _edit_rows(r, "event", lambda rows: rows + rows[:1]), "duplicate pass")
    case("unk", lambda r: _edit_rows(r, "event", one("traj_hash", "0" * 64)), "unknown trajectory")
    case("phase", lambda r: _edit_rows(r, "event", lambda rows: [dict(x, phase="eval" if x["phase"] == "dev" else
                                                                       "dev") if i == 0 else x
                                                                 for i, x in enumerate(rows)]), "phase")
    case("pres", lambda r: _edit_rows(r, "full", one("pres", "event")), "row pres")
    def gate_rev(r):
        _edit_json(r / MODEL / f"gates_{MODEL}_B_full.json", lambda d: d.update(model_rev="rev9"))
        _done(r, f"{MODEL}_B_full", "B", "full", sum(1 for _ in open(r / MODEL / f"scores_{MODEL}_B_full.jsonl")))
    case("grev", gate_rev, "gates_.*model_rev")
    def gate_pop(r):
        _edit_json(r / MODEL / f"gates_{MODEL}_B_event.json", lambda d: d.update(population="A"))
        _done(r, f"{MODEL}_B_event", "B", "event", sum(1 for _ in open(r / MODEL / f"scores_{MODEL}_B_event.jsonl")))
    case("gpop", gate_pop, "population")
    case("nohuman", lambda r: (r / "audit_human_B.csv").unlink(), "human G4 reading")
    case("nog4", lambda r: (r / "g4_B.json").unlink(), "g4_B.json missing")
    case("g4diff", lambda r: _edit_json(r / "g4_B.json", lambda d: d.update({"pass": False})), "recomputation")
    case("arms", lambda r: _edit_rows(r, "event", lambda rows: [x for x in rows if not (
        x["traj_hash"] == rows[0]["traj_hash"] and x["arm"] == "A5")]), "expected")
    def human_pending(r):
        p = r / "audit_human_B.csv"
        p.write_text("\n".join(p.read_text().splitlines()[:-1]) + "\n")       # one failure not read
    case("hpend", human_pending, "human G4 reading")
    case("nodone", lambda r: (r / MODEL / f"done_{MODEL}_B_full.json").unlink(), "done_.*missing")
    case("noagents", lambda r: (r / "agents_B.json").unlink(), "agents_B.json")
    def bad_hash(r):
        p = r / "trajectories_B.jsonl.gz"
        tr = [json.loads(ln) for ln in gzip.open(p, "rt")]
        tr[3]["steps"] = tr[3]["steps"] + [["look", "x"]]
        with gzip.open(p, "wt") as f:
            f.write("".join(json.dumps(t) + "\n" for t in tr))
    case("hash", bad_hash, "hash recomputed")


def test_status_marker_reports_presentation_without_reading_it(base, tmp_path):
    root = _copy(base, tmp_path)
    (root / "status").mkdir()
    (root / "status" / f"{MODEL}.json").write_text(json.dumps({"model": MODEL, "entries": [
        {"status": "not run (capacity)", "scope": "B/full", "why": "capacity"}]}))
    (root / MODEL / f"scores_{MODEL}_B_full.jsonl").write_text("garbage\n")      # never read
    m = _run(root, tmp_path)
    assert m["results"]["full"]["status"] == "not run (capacity)" and m["results"]["event"]["status"] == "analysed"


def test_params_sha_and_git_record(tmp_path):
    assert X.expected_params_sha(None) == PR.params_sha() == X.expected_params_sha(PR.params_sha())
    with pytest.raises(X.ProvenanceError, match="differs from this checkout"):
        X.expected_params_sha("x" * 64)
    g = tmp_path / "g"; g.mkdir()
    sh = lambda *a: subprocess.run(["git", *a], cwd=g, capture_output=True, check=True)
    sh("init", "-q"); (g / "f").write_text("1"); sh("add", "f")
    sh("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    with pytest.raises(X.ProvenanceError, match="not at a TJF params"):
        X.git_record(True, g)
    sh("tag", "research-TJF-params-2026-12-23")
    with pytest.raises(X.ProvenanceError, match="design-frozen"):
        X.git_record(True, g)
    sh("tag", "research-TJF-design-frozen-2026-12-23")
    assert X.git_record(True, g)["analysis_tag"] == "research-TJF-params-2026-12-23"
    (g / "f").write_text("2")
    with pytest.raises(X.ProvenanceError, match="dirty"):
        X.git_record(True, g)
