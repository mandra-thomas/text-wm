"""TJF judge CLI (wf/research/tjf/run.py) end to end on the mock backend: smoke, dev (scores, G-NUM, written verdicts,
gates written once), eval into the same scores file with phase "eval", resume after a stop, refusals, Pass dataclass."""
import dataclasses
import gzip
import json
import re
from types import SimpleNamespace

import pytest

from wf.research.tjf import mock as M
from wf.research.tjf import params as PR
from wf.research.tjf import run as R
from wf.research.tjf import score as S

RE = re.compile(r"^\s*Verdict:\s*(SUCCESS|FAILURE)\s*$", re.M)


def _rows(n=40):
    out = []
    for i, h in enumerate(M.traj_hashes(n, "run")):
        succ = i % 3 == 0
        out.append({"traj_hash": h, "game_id": f"train/{i}", "success": succ, "settled_failure": not succ and i % 7 != 1,
                    "dev": i % 2 == 0, "recon": {"sat": succ}, "text_settled_success": succ})
    return out


def _p1(rows):
    def gnum_sample(rs, pop, n=PR.GNUM_N):
        return R.smallest([r for r in rs if r["dev"] and (r["success"] or r["settled_failure"])], "g|", 5)

    return SimpleNamespace(
        passes=lambda row, pres: M.make_passes(row["traj_hash"], pres),
        written_messages=lambda row, arm: [{"role": "user", "content": f"{row['traj_hash']} {arm} write"}],
        parse_written=lambda reply: (RE.findall(reply or "") or [None])[-1],
        gnum_sample=gnum_sample,
        audit_sample=lambda rs, pop: [r for r in rs if r["dev"] and r["settled_failure"]][:3],
        audit_messages=lambda row: [{"role": "user", "content": row["traj_hash"]}],
        parse_audit=lambda reply: "FALSE")


@pytest.fixture
def env(tmp_path, monkeypatch):
    rows = _rows()
    data = tmp_path / "data"
    data.mkdir()
    with gzip.open(data / "trajectories_A.jsonl.gz", "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(R, "part1", lambda: _p1(rows))
    monkeypatch.setattr(S, "git_commit", lambda code=None: "c0ffee")
    S.reset_stop()
    root = tmp_path / "scores"
    yield SimpleNamespace(rows=rows, data=data, root=root)
    S.reset_stop()


def _run(env, stage, model="qwen3-8b", *extra):
    dev = PR.JUDGES[model].device
    return R.main(["--model", model, "--stage", stage, "--data", str(env.data), "--root", str(env.root),
                   "--expect-gpu", dev, "--mock", *extra])


def test_as_pass_accepts_dataclass_and_dict():
    @dataclasses.dataclass
    class Pass:
        pass_id: str
        traj_hash: str
        pres: str
        arm: str
        template: int
        pol: str
        messages: list = dataclasses.field(default_factory=list)

        @property
        def share_key(self):
            return (self.traj_hash, self.pres, self.arm)

    p = Pass("h|event|A1|t1|s", "h", "event", "A1", 1, "s", [{"role": "user", "content": "x"}])
    d = R.as_pass(p)
    assert d["share_key"] == ("h", "event", "A1") and d["messages"][0]["content"] == "x"
    assert R.as_pass(dataclasses.asdict(p)) == d
    with pytest.raises(ValueError):
        R.as_pass({**dataclasses.asdict(p), "share_key": ("h", "full", "A1")})


def _competent(monkeypatch):
    """The mock judge answers at random: lower G1, G2 and G-W so that the gates admit it (pipeline test only)."""
    for k in ("G1_AGREE", "G2_AUROC", "GW_PARSE"):
        monkeypatch.setattr(PR, k, 0.0)


def test_full_pipeline_one_file_with_phase(env, monkeypatch):
    _competent(monkeypatch)
    assert _run(env, "dev") == R.EXIT_ERROR                  # no smoke yet: nothing scored
    assert _run(env, "smoke") == R.EXIT_DONE
    sm = json.loads((env.root / "qwen3-8b/smoke/smoke_fp32.json").read_text())
    assert sm["pass"] and sm["i5"]["pass"] and sm["i11"]["route"] == "shared" and sm["i11"]["max_abs_diff"] < 1e-12
    assert sm["projected_gpu_hours"] > 0 and 0 < sm["readout"]["mass_min"] <= 1
    assert "lp_yes" not in json.dumps(sm["readout"])
    assert _run(env, "main") == R.EXIT_DONE
    sc = R.scored(env.rows)
    for pres, n_pass in (("event", 32), ("full", 12)):
        rows = S.read_jsonl(R.fpath(env.root, "scores", "qwen3-8b", "A", pres))
        by = {}
        for r in rows:
            by.setdefault(r["phase"], set()).add(r["traj_hash"])
        assert by["dev"] == {r["traj_hash"] for r in sc if r["dev"]}
        assert by["eval"] == {r["traj_hash"] for r in sc if not r["dev"]}
        assert len(rows) == n_pass * len(sc)
        g = json.loads(R.fpath(env.root, "gates", "qwen3-8b", "A", pres, ext="json").read_text())
        assert set(g["gates"]) == {"G0", "G1", "G2", "G-NUM", "G4", "G-W", "G-FACT"}
        assert g["gates"]["G-NUM"]["pass"] is True                       # mock has no shape noise
    wr = S.read_jsonl(R.fpath(env.root, "written", "qwen3-8b", "A", "event"))
    assert {r["phase"] for r in wr} == {"dev", "eval"} and len(wr) == 2 * len(sc)
    assert not (R.fpath(env.root, "written", "qwen3-8b", "A", "full")).exists()
    g4 = json.loads(R.fpath(env.root, "gates", "qwen3-8b", "A", "event", ext="json").read_text())["gates"]["G4"]
    assert g4["pending"] == ["model", "human"] and g4["failed"] is False
    assert all("verdict" in r for r in wr)
    done = json.loads((env.root / "qwen3-8b/DONE_A.json").read_text())
    assert set(done["presentations"]) == {"event", "full"}
    rec = json.loads((env.root / "qwen3-8b/run_record.json").read_text())
    assert [j["exit"] for j in rec["jobs"]] == [2, 0, 0]
    # a second main changes nothing (gates written once, scores complete)
    before = R.fpath(env.root, "scores", "qwen3-8b", "A", "event").read_bytes()
    assert _run(env, "main") == R.EXIT_DONE
    assert R.fpath(env.root, "scores", "qwen3-8b", "A", "event").read_bytes() == before


def test_stop_and_resume_matches_uninterrupted(env, tmp_path, monkeypatch):
    _competent(monkeypatch)
    assert _run(env, "smoke") == R.EXIT_DONE
    import wf.research.tjf.mock as MM
    real = MM.MockBackend.__init__
    calls = {"n": 0}

    def stopping(self, *a, **k):
        real(self, *a, **k)
        calls["n"] += 1
        if calls["n"] == 1:
            self.stop_after = 40
    monkeypatch.setattr(MM.MockBackend, "__init__", stopping)
    assert _run(env, "main") == R.EXIT_STOPPED
    S.reset_stop()
    p = R.fpath(env.root, "scores", "qwen3-8b", "A", "event")
    with p.open("a") as f:                     # a torn tail line from a kill
        f.write('{"pass_id": "tor')
    assert _run(env, "main") == R.EXIT_DONE
    got = sorted(json.dumps({k: v for k, v in r.items() if k != "seconds"}, sort_keys=True) for r in S.read_jsonl(p))
    ref = SimpleNamespace(rows=env.rows, data=env.data, root=tmp_path / "ref")
    assert _run(ref, "smoke") == R.EXIT_DONE and _run(ref, "main") == R.EXIT_DONE
    want = sorted(json.dumps({k: v for k, v in r.items() if k != "seconds"}, sort_keys=True)
                  for r in S.read_jsonl(R.fpath(ref.root, "scores", "qwen3-8b", "A", "event")))
    assert got == want


def test_refusals(env, monkeypatch):
    assert _run(env, "smoke", "qwen3-8b", "--expect-gpu", "NVIDIA A100 80GB PCIe") == R.EXIT_REFUSED
    monkeypatch.setenv("WF_TJF_MOCK_DEVICE", "NVIDIA A40")
    assert _run(env, "smoke") == R.EXIT_REFUSED                        # I12: no marker, nothing written
    assert not PR.model_status(env.root, "qwen3-8b")
    assert not (env.root / "qwen3-8b/smoke").exists()
    monkeypatch.delenv("WF_TJF_MOCK_DEVICE")
    # bf16 without a recorded I5 failure, or without a deviation id: refused
    assert _run(env, "smoke", "qwen3-8b", "--bf16-fallback", "--deviation-id", "TJF-D1") == R.EXIT_REFUSED
    (env.root / "qwen3-8b/smoke").mkdir(parents=True)
    (env.root / "qwen3-8b/smoke/smoke_fp32.json").write_text(json.dumps({"pass": False, "i5": {"pass": False}}))
    assert _run(env, "smoke", "qwen3-8b", "--bf16-fallback") == R.EXIT_REFUSED
    assert _run(env, "smoke", "qwen3-8b", "--bf16-fallback", "--deviation-id", "TJF-D1") == R.EXIT_DONE
    assert json.loads((env.root / "qwen3-8b/smoke/smoke_bf16.json").read_text())["precision"] == "bf16"


def test_hybrid_model_is_scored_unshared(env, monkeypatch):
    monkeypatch.setenv("WF_TJF_MOCK_CACHE_PROBLEM", "linear attention")
    assert _run(env, "smoke", "qwen3.5-9b") == R.EXIT_DONE
    sm = json.loads((env.root / "qwen3.5-9b/smoke/smoke_fp32.json").read_text())
    assert sm["i11"]["route"] == "unshared" and sm["i5"]["shared"] is False
    assert _run(env, "dev", "qwen3.5-9b", "--pres", "full") == R.EXIT_DONE
    rows = S.read_jsonl(R.fpath(env.root, "scores", "qwen3.5-9b", "A", "full"))
    assert rows and not any(r["shared"] for r in rows)


def test_failed_gate_blocks_eval_and_marks(env, monkeypatch):
    assert _run(env, "smoke") == R.EXIT_DONE
    monkeypatch.setattr(PR, "G2_AUROC", 1.01)                           # an unreachable threshold: G2 fails
    assert _run(env, "main", "qwen3-8b", "--pres", "full") == R.EXIT_DONE
    rows = S.read_jsonl(R.fpath(env.root, "scores", "qwen3-8b", "A", "full"))
    assert {r["phase"] for r in rows} == {"dev"}
    st = PR.model_status(env.root, "qwen3-8b")
    assert any(e["status"] == "not assessable (G2)" and e["scope"] == "A/full" for e in st)


def test_phase_conflict_in_one_file_is_refused(tmp_path):
    p = tmp_path / "s.jsonl"
    S.append_lines(p, [{"traj_hash": "a", "pass_id": "a1", "phase": "dev"}])
    with pytest.raises(SystemExit):
        S._repair(p, {"a": {"a1"}}, "eval")                              # dev trajectory listed as eval
    assert S._repair(p, {"b": {"b1"}}, "eval") == {}                     # other phase kept, not returned
    assert S.read_jsonl(p) == [{"traj_hash": "a", "pass_id": "a1", "phase": "dev"}]
