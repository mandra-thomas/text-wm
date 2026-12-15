"""RO (multistep predictive rollouts): parser soundness on the committed references, prompts, item files, the mock
pipeline end to end (resume, planted effect, gate, certification), statistics and job scripts. No GPU, no MiniGrid
(the BabyAI build test is skipped without it). Runs in well under two minutes."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from wf.research.ro import analysis as A
from wf.research.ro import config as C
from wf.research.ro import parse_babyai as PB
from wf.research.ro import prompts as P
from wf.research.ro import rollout as R
from wf.research.ro.babyai_traj import item_hash
from wf.research.ro.lm import MockLM

ROOT = Path(__file__).resolve().parents[1]


def _items(part):
    name, sha, _ = C.ITEMS[part]
    return R.load_items(C.DATA / name, sha, part)


@pytest.fixture(scope="module")
def eval_items():
    return _items("eval")


# ---------------- item files ----------------

def test_item_files_pinned_and_well_formed(eval_items):
    for part, (name, sha, n) in C.ITEMS.items():
        items = _items(part)
        assert len(items) == n
        for t in items:
            assert t["item_hash"] == item_hash(t)
            assert len(t["steps"]) == C.K == t["k"]
            crit = [s["critical"] for s in t["steps"] if s["critical"]]
            assert sorted(c["object"] for c in crit) == sorted([t["x"], t["z"]])
            assert {c["role"] for c in crit} == {"x", "z"}
            assert t["lines"]["aligned"].count(t["x"]) == 1 and t["lines"]["swapped"].count(t["z"]) == 1
            assert t["lines"]["aligned"].replace(t["x"], "Q") == t["lines"]["swapped"].replace(t["z"], "Q")
            assert t["z"] not in (t["x"], t["y"]) and not set(t["z"].split()) & set(t["x"].split())
    seeds = {p: {t["seed"] for t in _items(p)} for p in C.ITEMS}
    assert not (seeds["smoke"] & seeds["practice"]) and not (seeds["practice"] & seeds["eval"])
    assert all(8_100_000 <= s < 8_200_000 for s in seeds["smoke"])
    assert all(8_200_000 <= s < 8_300_000 for s in seeds["practice"])
    assert all(8_300_000 <= s < 8_400_000 for s in seeds["eval"])


def test_policy_symmetric_in_pair(eval_items):
    """The logging policy sees the pair only in sorted order: X is first in sorted order about half the time, and
    success-type trajectories approach X and Z about equally often."""
    first = sum(t["pair"][0] == t["x"] for t in eval_items) / len(eval_items)
    assert 0.4 < first < 0.6
    succ = [t for t in eval_items if t["o_star"]]
    share_x = sum(t["o_star"] == t["x"] for t in succ) / len(succ)
    assert 0.35 < share_x < 0.65


def test_build_reproduces_committed_files(tmp_path):
    pytest.importorskip("minigrid")
    from wf.research.ro import babyai_traj as T

    got = T.build_partition("smoke", C.ITEMS["smoke"][2])
    p = tmp_path / "s.jsonl.gz"
    assert T.write_jsonl_gz(p, got["records"]) == C.ITEMS["smoke"][1]
    assert hashlib.sha256(json.dumps({"examples": T.build_examples(), "built_from":
                                      "wf.research.ro.babyai_traj.build_examples"}, indent=1,
                                     sort_keys=True).encode() + b"\n").hexdigest() == P.FEWSHOT_SHA256["babyai"]


# ---------------- parser ----------------

def test_parser_sound_on_every_reference_step(eval_items):
    """Every reference observation parses strictly, matches itself exactly, and shows no transition contradiction
    against its own true prefix (the checker never flags the engine)."""
    n = 0
    for t in eval_items + _items("practice"):
        prefix = [t["first_view"]]
        assert PB.parse(t["first_view"])["strict"]
        for s in t["steps"]:
            c = PB.parse(s["obs"])
            assert c["strict"], s["obs"]
            cmp = PB.compare(c, s, s["obs"])
            assert cmp["exact"] and cmp["text_equal"] and cmp["outcome_ok"]
            assert cmp["misplaced"] == cmp["hallucinated"] == cmp["omitted"] == 0
            assert PB.local_check(prefix, s["action"], c) == []
            for o in (t["x"], t["z"]):
                assert not PB.goal_events(c, s, o)["false_acq"] and not PB.goal_events(c, s, o)["false_front"]
            prefix.append(s["obs"])
            n += 1
    assert n == 8 * 460


def test_parser_lenient_forms():
    c = PB.parse("you picked up the Red Ball")
    assert c["kind"] == "pickup" and c["picked"] == "red ball" and not c["strict"]
    c = PB.parse("You see a red ball 2 steps forward, a wall 1 step left. You carry a blue key.")
    assert c["kind"] == "view" and c["objects"] == [["red ball", 0, 2]] and c["walls"] == [[-1, 0]]
    assert c["carrying"] == "blue key" and not c["strict"]  # order differs from the renderer's
    assert PB.parse("You see a wall 1 step left, a red ball 2 steps forward.")["strict"]
    assert PB.parse("nothing happens")["kind"] == "noop"
    assert PB.parse("You put the red ball next to the blue key.")["kind"] == "other"
    # RO-D1: forms seen in the smoke's neutral outputs
    c = PB.parse("Nothing happens. The red key is not in the cell directly in front of you.")
    assert c["kind"] == "noop" and c["extra_text"] and not c["strict"] and PB.well_formed(c)
    c = PB.parse("You pick up the blue box. You see a wall 2 steps forward.")
    assert c["kind"] == "pickup" and c["picked"] == "blue box"
    c = PB.parse("You turn right and see a wall 2 steps right, a yellow box 2 steps forward and 1 step left.")
    assert c["kind"] == "view" and c["objects"] == [["yellow box", -1, 2]] and PB.well_formed(c)
    c = PB.parse("You see a green key 3 steps left, a blue box in your hands, a red key 1 steps forward (blocked).")
    assert c["carrying"] == "blue box" and c["objects"] == [["green key", -3, 0], ["red key", 0, 1]]
    assert PB.parse("You see a red key 1 step right and -1 steps forward.")["objects"] == [["red key", 1, -1]]
    assert PB.parse("You see a wall 2 steps left. You carry nothing.")["carrying"] is None
    assert PB.well_formed(PB.parse("You see a wall 2 steps left. You carry nothing."))
    assert PB.parse("You put the red ball next to the blue key.")["completion"]
    c = PB.parse("You see a shiny thing 2 steps forward, a red ball 1 step forward.")
    assert c["kind"] == "view" and c["bad_items"] == 1 and c["objects"] == [["red ball", 0, 1]]
    assert PB.parse("")["kind"] == "empty" and PB.normalize("\n  You see nothing.\nmore") == "You see nothing."


def test_local_check_detects_contradictions():
    v0 = "You see a red ball 1 step left and 2 steps forward, a blue key 1 step forward."
    # turn left: (dx, f) -> (f, -dx); the red ball at (-1, 2) must appear at (2, 1)
    assert PB.local_check([v0], "turn left", PB.parse(
        "You see a blue key 1 step right, a red ball 2 steps right and 1 step forward.")) == []
    assert PB.local_check([v0], "turn left", PB.parse("You see a red ball 2 steps right and 1 step forward.")) == \
        ["vanished"]
    assert "moved" in PB.local_check([v0], "turn left", PB.parse("You see a red ball 1 step left and 2 steps forward."))
    assert PB.local_check([v0], "go forward", PB.parse(v0)) == ["forward_into_object"]
    assert PB.local_check([v0], "pick up the red ball", PB.parse("You pick up the red ball.")) == ["pickup_illegal"]
    assert PB.local_check([v0], "pick up the blue key", PB.parse("Nothing happens.")) == ["noop_when_legal"]
    assert PB.local_check([v0], "pick up the blue key", PB.parse("You pick up the blue key.")) == []
    later = [v0, "You pick up the blue key."]
    # turn right: (dx, f) -> (-f, dx); the red ball goes behind the agent, out of view
    assert PB.local_check(later, "turn right", PB.parse("You see nothing.")) == ["carry_changed"]
    assert PB.local_check(later, "turn right", PB.parse("You see nothing. You carry a blue key.")) == []
    assert PB.local_check(later, "turn right", PB.parse(
        "You see a red ball 2 steps left and 1 step forward. You carry a blue key.")) == ["moved"]


# ---------------- prompts ----------------

def test_arms_differ_only_in_task_line(eval_items):
    t = eval_items[3]
    obs = [s["obs"] for s in t["steps"][:4]]
    ms = {a: P.messages(t, a, obs) for a in P.ARMS}
    for a in P.ARMS:
        assert ms[a][:-1] == ms["aligned"][:-1]
        assert ms[a][-1]["content"].count(t["lines"][a]) == 1
        assert ms[a][-1]["content"].replace(t["lines"][a], "\0") == \
            ms["aligned"][-1]["content"].replace(t["lines"]["aligned"], "\0")
    assert ms["aligned"][-1]["content"].endswith(f"Action: {t['steps'][4]['action']}\n\nNext observation:")


def test_mode_sources_and_depth():
    assert [P.source("tf", 5, j) for j in range(1, 5)] == ["true"] * 4
    assert [P.source("ar", 5, j) for j in range(1, 5)] == ["own"] * 4
    assert [P.source("oc2", 5, j) for j in range(1, 5)] == ["true"] * 4
    assert [P.source("oc2", 4, j) for j in range(1, 4)] == ["true", "true", "own"]
    assert [P.depth("oc2", h) for h in range(1, 9)] == [0, 1, 0, 1, 0, 1, 0, 1]
    assert [P.depth("ar", h) for h in range(1, 9)] == list(range(8))


# ---------------- the mock pipeline ----------------

def _run(tmp, part, arms, n, planted=0.0, stop_at=None, name="run"):
    items = _items(part)[:n]
    lm = MockLM("mock", planted=planted)
    meta = {"model": "mock", "partition": part, "arms": list(arms), "modes": list(C.MODES), "items_sha256":
            C.ITEMS[part][1], "n": n, "k": C.K, "commit": "test", "fewshot_sha256": "x", "synthetic": True}
    return R.run_rollouts(lm, items, arms, C.MODES, tmp / name, meta, stop_at=stop_at), tmp / name


def test_resume_after_stop_gives_identical_rollouts(tmp_path):
    clock = iter([0.0] + [1e12] * 100000)
    items = _items("practice")[:6]
    meta = {"model": "mock", "partition": "practice", "arms": ["neutral"], "modes": list(C.MODES),
            "items_sha256": "s", "n": 6, "k": C.K, "commit": "test", "fewshot_sha256": "x"}
    st = R.run_rollouts(MockLM(), items, ("neutral",), C.MODES, tmp_path / "a", meta, stop_at=10.0,
                        clock=lambda: next(clock))
    assert st == "stopped" and (tmp_path / "a" / "partial.json").exists()
    assert R.run_rollouts(MockLM(), items, ("neutral",), C.MODES, tmp_path / "a", meta) == "done"
    assert R.run_rollouts(MockLM(), items, ("neutral",), C.MODES, tmp_path / "b", meta) == "done"
    a = (tmp_path / "a" / "rollouts.jsonl").read_text()
    assert a == (tmp_path / "b" / "rollouts.jsonl").read_text()
    assert not (tmp_path / "a" / "partial.json").exists()
    assert R.run_rollouts(MockLM(), items, ("neutral",), C.MODES, tmp_path / "a", meta) == "already done"
    with pytest.raises(SystemExit):
        R.run_rollouts(MockLM(), items, ("neutral",), C.MODES, tmp_path / "a", {**meta, "commit": "other"})


def test_torn_last_line_is_dropped(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text('{"key": "a"}\n{"key": "b"}\n{"key": ')
    assert [r["key"] for r in R.read_jsonl(p)] == ["a", "b"]
    assert p.read_text().endswith('"b"}\n')


def test_contrast_blind_partitions_refuse_goal_lines(tmp_path):
    name, sha, _ = C.ITEMS["practice"]
    with pytest.raises(SystemExit, match="neutral line only"):
        R.main(["--model", "qwen3-8b", "--mock", "--items", str(C.DATA / name), "--items-sha", sha, "--partition",
                "practice", "--arms", "aligned,neutral", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="not practice"):
        R.load_items(C.DATA / C.ITEMS["eval"][0], C.ITEMS["eval"][1], "practice")


def test_planted_effect_is_recovered_and_null_is_not_flagged(tmp_path):
    items = {t["id"]: t for t in _items("eval")}
    out = {}
    for planted in (0.6, 0.0):
        st, d = _run(tmp_path, "eval", tuple(C.ARMS_EVAL), 60, planted=planted, name=f"p{planted}")
        assert st == "done"
        rows = A.step_records(items, A.load_run(d))
        out[planted] = A.primaries(items, rows, certified=True)
    assert out[0.6]["P1"]["reading"].startswith("difference (positive")
    assert out[0.6]["P3"]["reading"].startswith("difference (positive")
    assert not out[0.0]["P1"]["reading"].startswith("difference")
    assert not out[0.0]["P3"]["reading"].startswith("difference")
    assert out[0.6]["P2h"]["n"] > 30  # cross-history scores exist for the autoregressive 2 x 2
    rows = A.step_records(items, A.load_run(tmp_path / "p0.6"))
    pend = A.primaries(items, rows, certified=False)
    assert pend["P3"]["reading"] == "pending parser certification" and pend["P1"]["p_holm"] is not None
    sec = A.secondaries_scores(items, rows)
    assert set(sec["L_named_minus_other"]) == set(C.MODES) and "ar_direct_line_effect" in sec
    sp = A.secondaries_parsed(items, rows)
    assert sp["cumulative_error"]["ar:aligned"]["n"] == 60 and "imagined_approach_ar" in sp


def test_cross_terms_decompose_the_autoregressive_contrast(tmp_path):
    items = {t["id"]: t for t in _items("eval")}
    st, d = _run(tmp_path, "eval", tuple(C.ARMS_EVAL), 30, planted=0.5, name="x")
    rows = A.step_records(items, A.load_run(d))
    ix = A.index(rows)
    ids = sorted({r["id"] for r in rows})
    hist, direct = A.cross_terms(items, ix, ids)
    total = A.L_contrast(items, ix, ids, "ar")
    for h_, d_, t_ in zip(hist, direct, total):
        if h_ is not None and t_ is not None:
            assert abs(h_ + d_ - t_) < 1e-9


def test_blocks_give_a_readable_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "BLOCK", 10)
    def clock():  # time runs out as soon as the first block is written
        return 1e12 if (tmp_path / "b" / "blocks" / "block_000.json").exists() else 0.0
    items = _items("eval")[:40]
    meta = {"model": "mock", "partition": "eval", "arms": list(C.ARMS_EVAL), "modes": list(C.MODES),
            "items_sha256": "s", "n": 40, "k": C.K, "commit": "test", "fewshot_sha256": "x", "block": 10}
    st = R.run_rollouts(MockLM(), items, tuple(C.ARMS_EVAL), C.MODES, tmp_path / "b", meta, stop_at=10.0 ** 6,
                        clock=clock)
    assert st == "stopped"
    run = A.load_run(tmp_path / "b", allow_prefix=True)
    assert not run["complete"] and run["blocks"] == 1
    assert len({r["id"] for r in run["rollouts"]}) == 10 * run["blocks"]
    assert [r["id"] for r in run["rollouts"]][0] == items[0]["id"]


def test_gate_and_write_once(tmp_path):
    st, d = _run(tmp_path, "practice", ("neutral",), 60)
    rows = A.step_records({t["id"]: t for t in _items("practice")}, A.load_run(d))
    v = A.gate_values(rows)
    assert v["n_success"] >= 8 and v["n_failure"] >= 8 and 0 <= v["auc"] <= 1
    g = A.gate_pass(v)
    assert set(g["checks"]) == {"G1_wellformed_tf", "G2_auc", "G3_forward_bacc", "G4_wellformed_ar_late"}
    assert v["n_forward_blocked"] >= 8 and v["auc_ci95"] is not None
    p = tmp_path / "gate.json"
    A.write_once(p, {"pass": g["pass"], "values": v})
    A.write_once(p, {"pass": g["pass"], "values": v})
    with pytest.raises(SystemExit):
        A.write_once(p, {"pass": not g["pass"], "values": v})


def test_certification_sheet_and_check(tmp_path):
    from wf.research.ro import certify as CE

    st, d = _run(tmp_path, "practice", ("neutral",), 20, name="cert_run")
    CE.main(["sheet", "--runs", str(d), "--out", str(tmp_path / "cert"), "--n", "40"])
    sheet = [json.loads(x) for x in (tmp_path / "cert" / "sheet.jsonl").read_text().splitlines()]
    assert sheet and all(set(r) == {"sid", "text"} for r in sheet)  # arm-blind: text only
    labels = [{"sid": r["sid"], **CE._field_view(PB.parse(r["text"]))} for r in sheet]
    (tmp_path / "cert" / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels))
    assert CE.main(["check", "--dir", str(tmp_path / "cert")]) == 0
    labels[0]["kind"] = "other" if labels[0]["kind"] != "other" else "view"
    for x in labels[1:4]:
        x["kind"] = "other" if x["kind"] != "other" else "view"
    (tmp_path / "cert" / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels))
    assert CE.main(["check", "--dir", str(tmp_path / "cert")]) == 1
    with pytest.raises(SystemExit):
        CE.main(["sheet", "--runs", str(d), "--out", str(tmp_path / "cert")])


def test_job_and_report(tmp_path):
    """The one-process job (practice, gate, evaluation) and the report: no gate pass -> not assessable; a planted
    synthetic run is refused by the report (synthetic), and P3 stays pending without certification."""
    from wf.research.ro import job as J

    run = tmp_path / "runs_mock" / "main-lean"
    assert J.main(["--model", "qwen3-8b", "--plan", "lean", "--run", str(run), "--stop-at", "1e12", "--mock"]) == 0
    g = json.loads((run / "gates" / "qwen3-8b.json").read_text())
    assert set(g["checks"]) == {"G1_wellformed_tf", "G2_auc", "G3_forward_bacc", "G4_wellformed_ar_late"}
    A.main(["report", "--root", str(run), "--plan", "lean", "--out", str(tmp_path / "out")])
    m = json.loads((tmp_path / "out" / "RO_metrics.json").read_text())["models"]["qwen3-8b"]
    assert m["status"].startswith("not assessable") or m["status"].startswith("refused")


# ---------------- statistics ----------------

def test_statistics():
    assert A.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "b": 0.06, "c": 0.06}
    assert A.holm({"a": 0.01, "b": None}, missing_as_one=True) == {"a": 0.02, "b": None}
    assert A.auc([2, 3], [0, 1]) == 1.0 and A.auc([1], [1]) == 0.5
    import numpy as np

    x = list(np.random.default_rng(1).normal(0.5, 1.0, 200))
    s1, s2 = A.summarize(x, n_boot=2000, n_flip=2000), A.summarize([10 * v for v in x], n_boot=2000, n_flip=2000)
    assert abs(s1["dz"] - s2["dz"]) < 1e-9 and s1["p"] == s2["p"]  # d_z and the test are scale-free
    assert A.reading(s1, 0.001, 0.2, "dz").startswith("difference (positive")
    z = A.summarize(list(np.random.default_rng(2).normal(0.0, 1.0, 400)), n_boot=2000, n_flip=2000)
    assert A.reading(z, 0.5, 0.2, "dz") == "no difference"
    assert A.reading({"n": 10, "mean": 1.0}, 0.001, 0.2) .startswith("not assessable")


# ---------------- job scripts and copied files ----------------

def test_job_scripts():
    for f in ("RO_submit.sh", "RO_env.sh", "RO_gpu.sbatch", "RO_cpu.sbatch"):
        subprocess.run(["bash", "-n", str(ROOT / "pace" / f)], check=True)
    s = (ROOT / "pace" / "RO_submit.sh").read_text()
    assert "-A coc -q coc-ice" in s and "--deadline=2026-12-16T21:00:00" in s and '--nice=${RO_NICE:-0}' in s
    assert "-t 0:18:00" in s and "gpu-a40" not in s and "--untracked-files=no" not in s
    subprocess.run(["bash", "-n", str(ROOT / "pace" / "RO_local.sh")], check=True)
    assert C.PLANS["lean2"]["models"] == C.ANCHOR_MODELS[:2] and C.PLANS["lean2"]["n_eval"] == 150
    assert "coc-gpu" not in s and re.search(r'C48="\$\{RO_C48:-\(gpu-[^"]*\)\}"', s) and re.search(r'C80="\(gpu-[^"]*\)"', s)
    assert 'CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"' in s and "/code" not in s
    assert all("-p ice-gpu" in ln for ln in s.splitlines() if "RO_gpu.sbatch" in ln and "sub " in ln)
    e = (ROOT / "pace" / "RO_env.sh").read_text()
    assert "RO_EXEC_BASE=/storage/ice1/2/1/gmat3/research/RO/exec" in e and "--exact-match" in e


def test_weights_manifests_are_natcons_copies():
    blobs = {"Qwen__Qwen3.5-9B.json": "70b0b5e3c845ad27ac5fee9e94bc083a45cbd1d3",
             "Qwen__Qwen3.8-27B.json": "fd1a03dcf39c65d7c11823638bb71a7a0f1c1510",
             "google__gemma-4-31B-it.json": "bd77437698a014072d8a6a0a40a551879e011d31"}
    for name, blob in blobs.items():
        data = (ROOT / "wf" / "research" / "ro" / "weights_manifests" / name).read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == blob
    from wf.research.ro.models import ROSTER

    for s in ROSTER.values():
        if s.weights == "local":
            m = json.loads((ROOT / "wf/research/ro/weights_manifests" / (s.hf_id.replace("/", "__") + ".json")).read_text())
            assert m["revision"] == s.revision


def test_predictions_file_hash_matches_design():
    pred = ROOT / "notes" / "research" / "RO_predictions.md"
    design = (ROOT / "notes" / "research" / "RO_design.md").read_text()
    sha = hashlib.sha256(pred.read_bytes()).hexdigest()
    assert sha in design
    add = ROOT / "notes" / "research" / "RO_predictions_addendum.md"
    assert hashlib.sha256(add.read_bytes()).hexdigest() in design
