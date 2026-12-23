"""CSA analysis runner (wf.research.csa.run_analysis): provenance binding across gates, dev and confirmatory files,
refusals on planted mixed folders, status-marker models, one run only, JSON round trip (CPU only, mock scorer)."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from wf.research.csa import analysis as A
from wf.research.csa import mock as M
from wf.research.csa import params as PR
from wf.research.csa import run_analysis as RA
from wf.research.csa import score as SC

MODEL = "qwen3-8b"
ADD = "FIXTURE\n- `CARD_80GB`: `{card}`\n- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b`\n"


@pytest.fixture(scope="module")
def run_a(tmp_path_factory):
    """One complete mock run (smoke, then main with a clean stop and a resume) of qwen3-8b."""
    mp = pytest.MonkeyPatch()
    mp.setenv(PR.TEST_ENV, "1")
    d = tmp_path_factory.mktemp("csa_ra")
    p = d / "CSA_parameters.md"
    p.write_text(ADD.format(card="H100"))
    params = PR.load(p)
    root = d / "A" / "scores"
    out = root / MODEL
    SC.reset_stop()
    assert SC.run(M.MockBackend(), MODEL, out, params, "smoke", {"revision": "x"}) == 0
    assert SC.run(M.MockBackend(stop_after=300), MODEL, out, params, "main", {"revision": "x"}) == SC.EXIT_STOPPED
    SC.reset_stop()
    assert SC.run(M.MockBackend(), MODEL, out, params, "main", {"revision": "x"}) == 0
    yield {"dir": d, "params": p, "root": root}
    mp.undo()


@pytest.fixture()
def env(monkeypatch):
    monkeypatch.setenv(PR.TEST_ENV, "1")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _copy(run_a, tmp_path, name="X") -> Path:
    root = tmp_path / name / "scores"
    shutil.copytree(run_a["root"] / MODEL, root / MODEL)
    return root


def _rewrite_jsonl(p: Path, **kv) -> None:
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    p.write_text("".join(json.dumps({**r, **kv}, sort_keys=True) + "\n" for r in rows))


def _rehash_done(d: Path) -> None:
    dp = d / "DONE.json"
    rec = json.loads(dp.read_text())
    rec["files"] = {n: _sha(d / n) for n in rec["files"]}
    dp.write_text(json.dumps(rec))


def _second_run(run_a, tmp_path, new_id="CSA-main-qwen3-8b-bbbbbbbbbbbb") -> Path:
    """A self-consistent second run of the same model (same mock scores, another run id), as a deviation rerun in a
    new folder would be: every record, DONE file, gates file and run_meta carry the new id, and every hash matches."""
    root = _copy(run_a, tmp_path, "B")
    m = root / MODEL
    for part in ("dev", "conf"):
        for n in ("scores.jsonl", "g3.jsonl"):
            if (m / part / n).exists():
                _rewrite_jsonl(m / part / n, run_id=new_id)
    dd = m / "dev"
    _rehash_done(dd)
    j = json.loads((dd / "DONE.json").read_text()); j["run_id"] = new_id; (dd / "DONE.json").write_text(json.dumps(j))
    g = json.loads((m / "gates.json").read_text())
    g.update(run_id=new_id, dev_scores_sha256=_sha(dd / "scores.jsonl"), dev_g3_sha256=_sha(dd / "g3.jsonl"))
    (m / "gates.json").write_text(json.dumps(g))
    cd = m / "conf"
    _rehash_done(cd)
    j = json.loads((cd / "DONE.json").read_text())
    j.update(run_id=new_id, gates_sha256=_sha(m / "gates.json"))
    (cd / "DONE.json").write_text(json.dumps(j))
    rm = json.loads((m / "run_meta.json").read_text()); rm["run_id"] = new_id
    (m / "run_meta.json").write_text(json.dumps(rm))
    return root


def _nan_eq(a, b, path=""):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a: _nan_eq(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)): _nan_eq(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    elif isinstance(a, float):                        # relative tolerance (review round 1, finding 2)
        assert type(b) is float and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), (path, a, b)
    else:
        assert type(a) is type(b) and a == b, (path, a, b)


def _cli(root, params, out, *models):
    argv = ["--root", str(root), "--params", str(params), "--out", str(out), "--allow-dirty"]
    if models:
        argv += ["--models", *models]
    return RA.main(argv)


def test_cli_end_to_end_metrics_report_sums_and_round_trip(run_a, tmp_path, env):
    out = tmp_path / "CSA_analysis"
    assert _cli(run_a["root"], run_a["params"], out, MODEL) == 0
    met = json.loads((out / "metrics.json").read_text())
    # equals the analysis applied directly to the same files, after the JSON conversion, NaN-aware and type-exact
    m = run_a["root"] / MODEL
    direct = A.analyze_model(SC.read_jsonl(m / "conf" / "scores.jsonl"), json.loads((m / "gates.json").read_text()),
                             SC.read_jsonl(m / "dev" / "scores.jsonl"))
    _nan_eq(met["models"][MODEL], json.loads(RA.dumps(direct)))
    assert met["models"][MODEL]["status"] == "assessable" and met["models_requested"] == [MODEL]
    pv = met["provenance"][MODEL]
    assert pv["gates_sha256"] == _sha(m / "gates.json") and pv["conf_scores_sha256"] == _sha(m / "conf/scores.jsonl")
    assert pv["run_id"] == json.loads((m / "run_meta.json").read_text())["run_id"]
    assert set(met["module_sha256"]) == set(RA.MODULES) and met["threads"]["OMP_NUM_THREADS"] == "1"
    # SHA256SUMS covers the outputs and verifies
    sums = dict(reversed(ln.split("  ")) for ln in (out / "SHA256SUMS").read_text().splitlines())
    assert set(sums) == set(RA.OUT_FILES) and all(_sha(out / n) == h for n, h in sums.items())
    assert MODEL in (out / "report.md").read_text()
    # a second run into the same folder is refused, nothing overwritten
    before = _sha(out / "metrics.json")
    assert _cli(run_a["root"], run_a["params"], out, MODEL) == RA.EXIT_REFUSED
    assert _sha(out / "metrics.json") == before


def test_json_round_trip_numpy_types():
    x = {"b": np.bool_(True), "f": np.float64(0.25), "i": np.int64(3), "t": (1.0, np.float32(2.0)),
         "a": np.array([1.5, np.nan]), "n": None, "s": "x", "nan": float("nan")}
    with pytest.raises(TypeError):
        json.dumps(x)                                   # the failure mode the runner guards against
    back = json.loads(RA.dumps(x))
    _nan_eq(back, {"b": True, "f": 0.25, "i": 3, "t": [1.0, 2.0], "a": [1.5, float("nan")], "n": None, "s": "x",
                   "nan": float("nan")})
    with pytest.raises(TypeError):
        RA.to_jsonable({("a", 1): 1})
    with pytest.raises(TypeError):
        RA.to_jsonable({"x": object()})


def test_second_run_alone_is_accepted(run_a, tmp_path, env):
    root = _second_run(run_a, tmp_path)
    assert _cli(root, run_a["params"], tmp_path / "out", MODEL) == 0


@pytest.mark.parametrize("mix", ["gates_from_A", "dev_from_A", "conf_from_A", "run_meta_from_A"])
def test_mixed_runs_refused(run_a, tmp_path, env, mix, capsys):
    """Files of run A planted into the folder of run B (same model, same scores, another run id)."""
    root = _second_run(run_a, tmp_path)
    a, b = run_a["root"] / MODEL, root / MODEL
    if mix == "gates_from_A":
        shutil.copy(a / "gates.json", b / "gates.json")
        j = json.loads((b / "conf/DONE.json").read_text())     # conf DONE re-pointed at it: only the run id differs
        j["gates_sha256"] = _sha(b / "gates.json"); (b / "conf/DONE.json").write_text(json.dumps(j))
    elif mix == "dev_from_A":
        shutil.rmtree(b / "dev"); shutil.copytree(a / "dev", b / "dev")
    elif mix == "conf_from_A":
        shutil.rmtree(b / "conf"); shutil.copytree(a / "conf", b / "conf")
    else:
        shutil.copy(a / "run_meta.json", b / "run_meta.json")
    out = tmp_path / "out"
    assert _cli(root, run_a["params"], out, MODEL) == RA.EXIT_REFUSED
    assert "REFUSED" in capsys.readouterr().out and not out.exists()


@pytest.mark.parametrize("plant", ["row_run_id", "row_device", "row_model", "byte_changed", "gates_dev_sha",
                                   "params", "no_gates"])
def test_planted_inconsistencies_refused(run_a, tmp_path, env, plant):
    root = _copy(run_a, tmp_path)
    m = root / MODEL
    params = run_a["params"]
    if plant in ("row_run_id", "row_device", "row_model"):
        p = m / "conf" / "scores.jsonl"
        lines = p.read_text().splitlines()
        r = json.loads(lines[7])
        r[{"row_run_id": "run_id", "row_device": "device", "row_model": "model"}[plant]] = "OTHER"
        lines[7] = json.dumps(r, sort_keys=True)
        p.write_text("\n".join(lines) + "\n")
        _rehash_done(m / "conf")                        # DONE re-hashed: only the record field differs
    elif plant == "byte_changed":
        p = m / "dev" / "scores.jsonl"
        p.write_text(p.read_text().replace('"l": ', '"l":  ', 1))
    elif plant == "gates_dev_sha":
        g = json.loads((m / "gates.json").read_text()); g["dev_scores_sha256"] = "0" * 64
        (m / "gates.json").write_text(json.dumps(g))
        j = json.loads((m / "conf/DONE.json").read_text()); j["gates_sha256"] = _sha(m / "gates.json")
        (m / "conf/DONE.json").write_text(json.dumps(j))
    elif plant == "params":
        params = tmp_path / "other_params.md"
        params.write_text(ADD.format(card="H100") + "\n<!-- another addendum -->\n")
    else:
        (m / "gates.json").unlink()
    assert _cli(root, params, tmp_path / "out", MODEL) == RA.EXIT_REFUSED
    assert not (tmp_path / "out").exists()


def test_status_markers_reported_and_incomplete_refused(run_a, tmp_path, env):
    root = _copy(run_a, tmp_path)
    p = run_a["params"]                                # the run's own addendum (another one is refused)
    # gemma and qwen3.5-9b have no files and no marker: incomplete -> the whole analysis is refused
    assert _cli(root, p, tmp_path / "o1") == RA.EXIT_REFUSED and not (tmp_path / "o1").exists()
    PR.mark_not_run(root, "gemma4-31b-it", "access", PR.load(p), {"text": "fixture"})
    assert _cli(root, p, tmp_path / "o1") == RA.EXIT_REFUSED and not (tmp_path / "o1").exists()
    PR.mark_refused(root, "qwen3.5-9b", "tokenization", {"stage": "smoke"}, PR.load(p))
    assert _cli(root, p, tmp_path / "o2") == 0
    met = json.loads((tmp_path / "o2" / "metrics.json").read_text())
    st = {k: v["status"] for k, v in met["models"].items()}
    assert st == {"gemma4-31b-it": "not run (access)", "qwen3-8b": "assessable",
                  "qwen3.5-9b": "not assessable (refused: tokenization)"}
    assert met["provenance"]["gemma4-31b-it"] == {"status": "not run (access)"}
    # an incomplete model (dev scored, conf not finished) refuses
    root2 = _copy(run_a, tmp_path, "Y")
    (root2 / MODEL / "conf" / "DONE.json").unlink()
    assert _cli(root2, run_a["params"], tmp_path / "o3", MODEL) == RA.EXIT_REFUSED


def test_dirty_flag_needs_test_env(monkeypatch, run_a, tmp_path):
    monkeypatch.delenv(PR.TEST_ENV, raising=False)
    with pytest.raises(SystemExit, match="tests only"):
        _cli(run_a["root"], run_a["params"], tmp_path / "o", MODEL)
