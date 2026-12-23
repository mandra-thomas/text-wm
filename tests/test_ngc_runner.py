"""NGC4666 runner (design EXP2, sections 6 and 7): job contents, game order, per-item checkpoint and resume, G0 at
job start, fingerprint on every row, budget cap and the one-time overrun stop. A fake scorer makes these fast; one
test runs a tiny random Llama end to end (torch environment only)."""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import pytest

from wf.research.ngc import builder as B
from wf.research.ngc import runner as R
from wf.research.ngc.params import (ALL_CONDITIONS, BRACKET, CORE, MODELS, NEEDS_CONTROL, REQUIRED_FINGERPRINT,
                                    SmokeRecord, load_params)

FIXTURE = Path(__file__).parent / "data" / "ngc_fixture_items.jsonl"


def fixture():
    rows = [json.loads(x) for x in FIXTURE.read_text().splitlines()]
    return [t for t in rows if t["_set"] == "failure"], [t for t in rows if t["_set"] == "success"]


def params_file(tmp_path, B_h=100.0, M4="excluded", g5="offered", name="A1.json"):
    """Addendum A1 (B only since revision 4) with the note's fixed values; M4 and g5 are set through the FROZEN_*
    constants (M4 = "included" reproduces the revision 3 ladder, unreachable in the frozen code)."""
    p = tmp_path / name
    p.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": B_h}))
    with frozen(g5, m4=M4):
        return load_params(p)


@contextlib.contextmanager
def frozen(g5="offered", bounds=(-0.25, 0.25, 0.75, 1.25), level=1 - 0.05 / 3, m4="excluded"):
    """The values fixed in the note (constants in params.py): section 12 items 2-3 and, since revision 4, M4."""
    from wf.research.ngc import params as P

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P, "FROZEN_G5_CACHED_ROUTINE", g5)
        mp.setattr(P, "FROZEN_ZONE_BOUNDS", bounds)
        mp.setattr(P, "FROZEN_DECISION_LEVEL", level)
        mp.setattr(P, "FROZEN_M4", m4)
        yield


def test_params_section12_frozen_in_code(tmp_path, monkeypatch):
    """M3 and revision 4: A1 holds B only; section 12 items 2-3 and M4 come from params.FROZEN_*, refused while
    unset. The unset cases set the constants to None themselves."""
    from wf.research.ngc import params as P

    p = tmp_path / "A1.json"
    p.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 50}))
    with monkeypatch.context() as mp:
        for k in ("FROZEN_G5_CACHED_ROUTINE", "FROZEN_ZONE_BOUNDS", "FROZEN_DECISION_LEVEL"):
            mp.setattr(P, k, None)
        with pytest.raises(SystemExit, match="section 12 items 2 and 3"):
            load_params(p)
    with monkeypatch.context() as mp:
        mp.setattr(P, "FROZEN_M4", None)
        with pytest.raises(SystemExit, match="M4 is not fixed"):
            load_params(p)
    with frozen("plain_only"):
        prm = load_params(p)
    assert prm.g5_cached_routine == "plain_only" and prm.zone_bounds == (-0.25, 0.25, 0.75, 1.25)
    assert set(prm.decision_level) == {"qwen3.5-9b", "qwen3-8b", "llama3.1-8b"}
    assert set(prm.decision_level.values()) == {1 - 0.05 / 3}
    for k, v in (("g5_cached_routine", "offered"), ("zone_bounds", [-0.25, 0.25, 0.75, 1.25]),
                 ("decision_level", 0.99), ("M4", "excluded"), ("M4", "included")):
        q = tmp_path / f"A1_{k}.json"
        q.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 50, k: v}))
        with frozen(), pytest.raises(ValueError, match="frozen note"):
            load_params(q)
    for kw in ({"g5": "cached"}, {"bounds": (-0.25, 0.25, 0.25, 1.25)}, {"bounds": [-0.25, 0.25, 0.75, 1.25]},
               {"level": 1.0}, {"level": {"qwen3-8b": 0.98}}):
        with frozen(**kw), pytest.raises(ValueError):
            load_params(p)


class FakeScorer:
    """Deterministic scores from a hash of (item prompt, routine); no model."""

    def __init__(self, model="qwen3-8b", fail_after=None, forbidden=None, clock=None, fp_extra=None):
        spec = MODELS[model]
        if forbidden is not None:
            from dataclasses import replace

            spec = replace(spec, forbidden_in_prompt=forbidden)
        self.spec, self.calls, self.fail_after, self.clock, self.fp_extra = spec, 0, fail_after, clock, fp_extra or {}

    def answer_ids(self):
        return 1, 2

    def candidate_ids(self, a, b):
        return [3], [4]

    def render_text(self, m):
        return json.dumps(m)

    def fingerprint(self, routine):
        return {"commit": "c", "gpu_name": "NVIDIA L40S", "cuda_driver": "1", "torch_build": "t", "dtype": "bfloat16",
                "transformers_version": "5.23.0", "model_revision": self.spec.revision,
                "tokenizer_template_sha256": "h", "host": "n1", "cached_routine": routine == "cached",
                **self.fp_extra}

    def score_item(self, prompts, o_plus, o_minus, routine):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("simulated wall-time kill")
        if self.clock:
            self.clock.tick()
        out = {}
        for (c, r), m in prompts.items():
            x = int(hashlib.sha256(json.dumps(m).encode()).hexdigest()[:8], 16) / 2**32 * 8 - 4
            if r == "cand":
                out[(c, r)] = {"L": x, "logp_plus": x - 1, "logp_minus": -1, "L_first": x, "first_mass": 0.9,
                               "n_sequences": 2}
            else:
                out[(c, r)] = {"L": x, "logp_yes": -0.5, "logp_no": -0.5 - x, "mass": 0.8, "n_sequences": 1}
        n = sum(v["n_sequences"] for v in out.values())
        for v in out.values():
            v.update(item_seconds=0.1 * n, item_sequences=n, routine=routine)
        return out


class Clock:
    def __init__(self, step=1.0):
        self.t, self.step = 1_000_000.0, step

    def tick(self):
        self.t += self.step

    def __call__(self):
        return self.t


def a2_for(params, tier=1, pace=0.5, g5=None):
    return SmokeRecord(tier, {m: pace for m in params.candidate_models()}, g5 or {}, 1.0, True, "test")


def finish_core(out, params, a2, status="complete", skip=()):
    """Mark every core step of the tier terminal (review m3: a bracket job is refused until they all are)."""
    for m in params.ladder()[a2.tier][0]:
        if m not in skip:
            R.write_status(out, "core", m, status)


@pytest.fixture
def small_smoke(monkeypatch):
    monkeypatch.setattr(R, "SMOKE_ITEMS", 10)
    monkeypatch.setattr(R, "SMOKE_SUCCESSES", 2)
    monkeypatch.setattr(R, "SMOKE_G5_ITEMS", 3)


def test_allocation_largest_remainder_with_minimum_one():
    counts = {"step0|take": 90, "step0|move": 40, "step0|clean": 20, "step0|cool": 10, "step0|heat": 5,
              "later|take": 741, "later|move": 412, "later|clean": 125, "later|cool": 86, "later|heat": 65}
    a = R.allocate(counts, 50)
    assert sum(a.values()) == 50 and min(a.values()) >= 1 and set(a) == set(counts)
    assert a == R.allocate(dict(reversed(list(counts.items()))), 50)
    assert a["later|take"] > a["later|move"] > a["later|clean"]
    with pytest.raises(ValueError):
        R.allocate(counts, 5)


def test_smoke_selection_deterministic_and_stratified(small_smoke):
    fails, succ = fixture()
    s1, s2 = R.smoke_selection(fails, succ), R.smoke_selection(list(reversed(fails)), list(reversed(succ)))
    assert [t["id"] for t in s1["items"]] == [t["id"] for t in s2["items"]]
    assert len(s1["items"]) == 10 and len(s1["successes"]) == 2 and len(s1["g5"]) == 3
    assert {R.smoke_cell(t) for t in s1["items"]} == {R.smoke_cell(t) for t in fails}  # every cell present
    assert {t["id"] for t in s1["g5"]} <= {t["id"] for t in s1["items"]}


def test_core_job_scores_all_items_game_by_game_with_fingerprint(tmp_path):
    params = params_file(tmp_path)
    fails, succ = fixture()
    res = R.run_job("core", "qwen3-8b", params, tmp_path / "out", a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ)
    assert res["status"] == "complete"
    rows = R.read_rows(tmp_path / "out" / "core_qwen3-8b" / "scores.jsonl")
    games = [r["game_id"] for r in rows if r["set"] == "failure"]
    assert games == sorted(games)  # game by game
    for t in fails:
        want = {(c, r) for c in CORE for r in ("cand", "yn")
                if c not in NEEDS_CONTROL or B.control_object(t) is not None}
        got = [(r["cond"], r["readout"]) for r in rows if r["id"] == t["id"]]
        assert sorted(got) == sorted(want)
    assert {(r["cond"], r["readout"]) for r in rows if r["set"] == "success"} == {("neutral", "cand"),
                                                                                    ("neutral", "yn")}
    assert all(set(REQUIRED_FINGERPRINT) <= set(r["fingerprint"]) for r in rows)
    assert all(r["routine"] == "plain" and r["fingerprint"]["cached_routine"] is False for r in rows)
    t = fails[0]
    r0 = next(r for r in rows if r["id"] == t["id"] and r["cond"] == "swapped_both" and r["readout"] == "yn")
    assert r0["prompt_sha256"] == R.messages_sha256(B.messages(t, "swapped_both", "yn", B.control_object(t)))
    assert r0["item_hash"] == R.item_hash(t)


def test_resume_after_kill_and_torn_line_gives_identical_rows(tmp_path):
    params = params_file(tmp_path)
    fails, succ = fixture()
    ref = R.run_job("core", "qwen3-8b", params, tmp_path / "ref", a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ)
    with pytest.raises(KeyboardInterrupt):
        R.run_job("core", "qwen3-8b", params, tmp_path / "out", a2=a2_for(params),
                  scorer_factory=lambda: FakeScorer(fail_after=7), failures=fails, successes=succ)
    path = tmp_path / "out" / "core_qwen3-8b" / "scores.jsonl"
    with open(path, "a") as fh:
        fh.write('{"unit": "torn')  # a write cut mid-line
    res = R.run_job("core", "qwen3-8b", params, tmp_path / "out", a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ)
    assert res["status"] == "complete" and res["new_units"] == ref["units"] - 7
    key = lambda r: (r["id"], r["set"], r["cond"], r["readout"])  # noqa: E731
    a = {key(r): r["L"] for r in R.read_rows(tmp_path / "ref" / "core_qwen3-8b" / "scores.jsonl")}
    rows = R.read_rows(path)
    assert len(rows) == len(a) and {key(r): r["L"] for r in rows} == a


def test_g0_problem_stops_before_any_score(tmp_path):
    params = params_file(tmp_path)
    fails, succ = fixture()
    sc = FakeScorer(forbidden=("Your task is to:",))
    res = R.run_job("core", "qwen3-8b", params, tmp_path / "out", a2=a2_for(params), scorer_factory=lambda: sc,
                    failures=fails, successes=succ)
    assert res["status"] == "g0_failed" and res["exit"] == R.EXIT_G0 and sc.calls == 0
    assert not (tmp_path / "out" / "core_qwen3-8b" / "scores.jsonl").exists()


def test_budget_cap_stops_and_refuses_restart(tmp_path):
    params = params_file(tmp_path, B_h=0.01)  # 36 s
    fails, succ = fixture()
    clock = Clock(step=10.0)
    res = R.run_job("core", "qwen3-8b", params, tmp_path / "out", a2=a2_for(params),
                    scorer_factory=lambda: FakeScorer(clock=clock), failures=fails, successes=succ, clock=clock)
    assert res["status"] == "budget_cap"
    n = len({r["unit"] for r in R.read_rows(tmp_path / "out" / "core_qwen3-8b" / "scores.jsonl")})
    assert 0 < n < len(fails) + len(succ)
    # the chain would mark the other core steps "not run (budget)"; a bracket job is then refused at the cap
    finish_core(tmp_path / "out", params, a2_for(params, tier=3), "not_run_budget", skip=("qwen3-8b",))
    res2 = R.run_job("bracket", "qwen3-8b", params, tmp_path / "out", a2=a2_for(params, tier=3),
                     scorer_factory=FakeScorer, failures=fails, clock=clock)
    assert res2["status"] == "budget_cap"


def test_overrun_stops_once_then_resumes(tmp_path):
    params = params_file(tmp_path)
    fails, succ = fixture()
    clock = Clock(step=3600.0)  # every item takes an hour; projection with pace 1e-6 is about 0.25 h
    a2 = a2_for(params, pace=1e-6)
    f = lambda: FakeScorer(clock=clock)  # noqa: E731
    r1 = R.run_job("core", "qwen3-8b", params, tmp_path / "out", a2=a2, scorer_factory=f, failures=fails,
                   successes=succ, clock=clock)
    assert r1["status"] == "overrun_stop" and r1["exit"] == R.EXIT_OVERRUN
    r2 = R.run_job("core", "qwen3-8b", params, tmp_path / "out", a2=a2, scorer_factory=f, failures=fails,
                   successes=succ, clock=clock)
    assert r2["status"] == "complete"


def test_tier_scope_is_enforced(tmp_path):
    params = params_file(tmp_path, M4="excluded")
    fails, succ = fixture()
    with pytest.raises(SystemExit):
        R.run_job("bracket", "qwen3-8b", params, tmp_path / "o", a2=a2_for(params, tier=1), failures=fails)
    with pytest.raises(SystemExit):
        R.run_job("smoke", "ministral3-8b-it", params, tmp_path / "o", failures=fails, successes=succ)
    with pytest.raises(SystemExit):
        R.run_job("core", "qwen3-8b", params, tmp_path / "o", a2=None, failures=fails)
    with pytest.raises(SystemExit):
        R.main(["--job", "core", "--model", "qwen3-8b", "--out", str(tmp_path / "o"), "--params", ""])


def test_bracket_job_contents(tmp_path):
    params = params_file(tmp_path)
    fails, _ = fixture()
    finish_core(tmp_path / "o", params, a2_for(params, tier=3))
    R.run_job("bracket", "llama3.1-8b", params, tmp_path / "o", a2=a2_for(params, tier=3),
              scorer_factory=lambda: FakeScorer("llama3.1-8b"), failures=fails)
    rows = R.read_rows(tmp_path / "o" / "bracket_llama3.1-8b" / "scores.jsonl")
    assert {r["cond"] for r in rows} == set(BRACKET) and len(rows) == len(fails) * 6


def test_smoke_scores_all_conditions_and_g5_items_with_both_routines(tmp_path, small_smoke):
    params = params_file(tmp_path)
    fails, succ = fixture()
    R.run_job("smoke", "qwen3-8b", params, tmp_path / "o", scorer_factory=FakeScorer, failures=fails, successes=succ)
    rows = R.read_rows(tmp_path / "o" / "smoke_qwen3-8b" / "scores.jsonl")
    plain = [r for r in rows if r["routine"] == "plain" and r["set"] == "failure"]
    cached = [r for r in rows if r["routine"] == "cached"]
    assert len({r["id"] for r in plain}) == 10 and len({r["id"] for r in cached}) == 3
    assert {r["cond"] for r in plain} == set(ALL_CONDITIONS)
    assert all(r["fingerprint"]["cached_routine"] for r in cached)
    params2 = params_file(tmp_path, g5="plain_only", name="A1b.json")
    R.run_job("smoke", "qwen3-8b", params2, tmp_path / "o2", scorer_factory=FakeScorer, failures=fails,
              successes=succ)
    assert all(r["routine"] == "plain" for r in R.read_rows(tmp_path / "o2" / "smoke_qwen3-8b" / "scores.jsonl"))


def test_pace_statistic():
    rows = [{"unit": f"u{i}", "routine": "plain", "t_done": 100.0 + 10 * i, "item_sequences": 5,
             "item_seconds": s} for i, s in enumerate([50.0, 9.0, 10.0, 11.0])]
    p = R.pace(rows, "plain")
    assert p["mean_s"] == pytest.approx(30 / 15) and p["median_unit_s"] == pytest.approx(2.0)
    assert R.pace(rows, "cached") is None


def test_tiny_llama_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")  # noqa: F841
    pytest.importorskip("transformers")
    from tests.test_ngc_scorer import TOKENIZERS, _tiny, _tok
    from wf.research.ngc.params import ModelSpec
    from wf.research.ngc.scorer import NGCScorer

    tok = _tok("llama")
    spec = ModelSpec("qwen3-8b", TOKENIZERS["llama"], "test-revision", {"date_string": "26 Jul 2024"})
    sc = NGCScorer(spec, dtype="float32", load=False, model=_tiny("llama", len(tok)), tokenizer=tok, commit="test")
    params = params_file(tmp_path)
    fails, succ = fixture()
    finish_core(tmp_path / "o", params, a2_for(params, tier=3))
    res = R.run_job("bracket", "qwen3-8b", params, tmp_path / "o", a2=a2_for(params, tier=3),
                    scorer_factory=lambda: sc, failures=fails[:2])
    assert res["status"] == "complete"
    rows = R.read_rows(tmp_path / "o" / "bracket_qwen3-8b" / "scores.jsonl")
    assert len(rows) == 2 * 3 * 2 and all(r["fingerprint"]["commit"] == "test" for r in rows)


# ---------------- order, lock, clean time stop, session hours, rescore (review M1, M2, m1, m3) ----------------

def test_bracket_refused_until_every_core_step_is_terminal(tmp_path):
    params = params_file(tmp_path)
    fails, _ = fixture()
    a2 = a2_for(params, tier=3)
    out = tmp_path / "o"
    finish_core(out, params, a2, skip=("llama3.1-8b",))
    with pytest.raises(SystemExit, match="core jobs not finished"):
        R.run_job("bracket", "qwen3-8b", params, out, a2=a2, scorer_factory=FakeScorer, failures=fails)
    R.write_status(out, "core", "llama3.1-8b", "time_stop")
    with pytest.raises(SystemExit, match="core jobs not finished"):
        R.run_job("bracket", "qwen3-8b", params, out, a2=a2, scorer_factory=FakeScorer, failures=fails)
    R.write_status(out, "core", "llama3.1-8b", "not_run_budget")
    assert R.run_job("bracket", "qwen3-8b", params, out, a2=a2, scorer_factory=FakeScorer,
                     failures=fails)["status"] == "complete"


def test_live_lock_refuses_stale_lock_is_taken_over_and_lock_is_released(tmp_path):
    params = params_file(tmp_path)
    fails, succ = fixture()
    out = tmp_path / "o"
    out.mkdir()
    clock = Clock(step=1.0)
    (out / R.LOCK).write_text(json.dumps({"session": "other", "t_heartbeat": clock() - 60}))
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ, clock=clock)
    assert res == {"status": "lock_refused", "exit": R.EXIT_LOCK}
    assert not (out / "core_qwen3-8b" / R.ROWS).exists()
    assert json.loads((out / R.LOCK).read_text())["session"] == "other"  # the other job's lock is untouched
    (out / R.LOCK).write_text(json.dumps({"session": "other", "t_heartbeat": clock() - R.LOCK_STALE_S - 1}))
    seen = []

    class Watch(FakeScorer):
        def score_item(self, *a, **k):
            seen.append(json.loads((out / R.LOCK).read_text()))
            return super().score_item(*a, **k)

    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=Watch, failures=fails,
                    successes=succ, clock=clock)
    assert res["status"] == "complete"
    assert seen and seen[0]["took_over_stale_lock"]["session"] == "other" and seen[0]["job"] == "core"
    assert not (out / R.LOCK).exists()  # released in `finally`
    with pytest.raises(KeyboardInterrupt):  # a crash also releases it
        R.run_job("core", "llama3.1-8b", params, out, a2=a2_for(params),
                  scorer_factory=lambda: FakeScorer("llama3.1-8b", fail_after=1), failures=fails, successes=succ,
                  clock=clock)
    assert not (out / R.LOCK).exists()


def test_clean_time_stop_before_the_deadline_then_resume(tmp_path):
    params = params_file(tmp_path)
    fails, succ = fixture()
    out = tmp_path / "o"
    clock = Clock(step=60.0)  # one minute per item
    t0 = clock()
    env = {"NGC_T0": str(t0), "NGC_TIME_MIN": "30"}  # 30 min wall: stop by 30 - min(10, 3) = 27 min
    t0e, deadline = R.deadline_from_env(env)
    assert t0e == t0 and deadline == t0 + 27 * 60
    assert R.deadline_from_env({"NGC_T0": str(t0)}) == (t0, None)
    f = lambda: FakeScorer(clock=clock)  # noqa: E731
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=f, failures=fails,
                    successes=succ, clock=clock, t0=t0, deadline=deadline)
    assert res == {"status": "time_stop", "exit": R.EXIT_TIME}
    n1 = len({r["unit"] for r in R.read_rows(out / "core_qwen3-8b" / R.ROWS)})
    assert 0 < n1 < len(fails) + len(succ) and R.step_state(out, "core", "qwen3-8b") == "time_stop"
    ev = R.read_rows(out / "core_qwen3-8b" / R.LOG)
    assert ev[0]["event"] == "start" and ev[0]["t"] == t0 and ev[-1]["reason"] == "time"
    # session hours = NGC_T0 to the last event (the stop), here 27 minutes or a little more
    h = R.session_hours(out / "core_qwen3-8b")[0]
    assert 27 / 60 <= h <= 29 / 60
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=f, failures=fails,
                    successes=succ, clock=clock, t0=clock(), deadline=None)
    assert res["status"] == "complete" and res["new_units"] == len(fails) + len(succ) - n1


def test_session_hours_count_a_session_that_died_before_its_first_row(tmp_path):
    d = tmp_path / "core_x"
    d.mkdir()
    R.log_event(d, t=1000.0, event="start", session="s1")
    R.log_event(d, t=1000.0 + 900, event="loaded", session="s1")  # died while loading: 15 min, no row
    R.log_event(d, t=5000.0, event="start", session="s2")
    with open(d / R.ROWS, "w") as fh:
        fh.write(json.dumps({"session": "s2", "t_done": 5000.0 + 1800}) + "\n")
    R.log_event(d, t=5000.0 + 2100, event="heartbeat", session="s2")  # killed after its last row
    assert R.session_hours(d)[0] == pytest.approx((900 + 2100) / 3600)


def test_rescore_dirs_and_refusals(tmp_path):
    params = params_file(tmp_path)
    fails, succ = fixture()
    a2 = a2_for(params, tier=3)
    out = tmp_path / "o"
    f = lambda: FakeScorer()  # noqa: E731
    kw = dict(a2=a2, scorer_factory=f, failures=fails, successes=succ)
    R.run_job("core", "qwen3-8b", params, out, **kw)
    with pytest.raises(SystemExit, match="main steps are not finished"):
        R.run_job("core", "qwen3-8b", params, out, rescore=True, **kw)
    finish_core(out, params, a2, skip=("qwen3-8b",))
    for m in params.ladder()[a2.tier][0]:
        R.write_status(out, "bracket", m, "complete")
    with pytest.raises(SystemExit, match="needs its record"):
        R.run_job("core", "qwen3-8b", params, out, rescore=True, **kw)
    R.rescore_record(out, "qwen3-8b").write_text(json.dumps({"deviation": "D-NGC-1"}))
    with pytest.raises(SystemExit, match="core_qwen3-8b_r1 is not finished"):
        R.run_job("bracket", "qwen3-8b", params, out, rescore=True, **kw)
    with pytest.raises(SystemExit, match="never rescored"):
        R.run_job("smoke", "qwen3-8b", params, out, rescore=True, **kw)
    before = (out / "core_qwen3-8b" / R.ROWS).read_bytes()
    res = R.run_job("core", "qwen3-8b", params, out, rescore=True, **kw)
    assert res["status"] == "complete" and res["new_units"] == len(fails) + len(succ)  # nothing skipped
    assert (out / "core_qwen3-8b" / R.ROWS).read_bytes() == before  # the first scoring is kept
    assert len(R.read_rows(out / "core_qwen3-8b_r1" / R.ROWS)) == len(R.read_rows(out / "core_qwen3-8b" / R.ROWS))
    res = R.run_job("bracket", "qwen3-8b", params, out, rescore=True, a2=a2, scorer_factory=f, failures=fails)
    assert res["status"] == "complete" and (out / "bracket_qwen3-8b_r1" / R.ROWS).exists()
    # the r1 hours count towards the study budget
    h = R.study_hours(out)
    R.log_event(out / "core_qwen3-8b_r1", t=0.0, event="start", session="z")
    R.log_event(out / "core_qwen3-8b_r1", t=3600.0, event="end", session="z")
    assert R.study_hours(out) == pytest.approx(h + 1.0)


def test_rescore_not_run_when_the_budget_does_not_cover_its_projection(tmp_path):
    params = params_file(tmp_path, B_h=0.5)  # tier 3 rescore projection: core + bracket, two loads -> > 0.5 h
    fails, succ = fixture()
    a2 = a2_for(params, tier=3)
    out = tmp_path / "o"
    finish_core(out, params, a2)
    for m in params.ladder()[a2.tier][0]:
        R.write_status(out, "bracket", m, "complete")
    R.rescore_record(out, "qwen3-8b").write_text(json.dumps({"deviation": "D-NGC-1"}))
    need = R.projection_hours("core", "qwen3-8b", params, a2) + R.projection_hours("bracket", "qwen3-8b", params, a2)
    assert need > 0.5
    res = R.run_job("core", "qwen3-8b", params, out, rescore=True, a2=a2, scorer_factory=FakeScorer, failures=fails,
                    successes=succ)
    assert res == {"status": "not_run_budget", "exit": R.EXIT_BUDGET}
    st = json.loads((out / "core_qwen3-8b_r1" / R.STATUS).read_text())
    assert st["status"] == "not_run_budget" and st["projection"] == pytest.approx(need)
    assert not (out / "core_qwen3-8b_r1" / R.ROWS).exists()


def test_a2_lacking_a_candidate_model_is_refused_clearly(tmp_path):
    """Review m4: a SystemExit naming the missing model, not a KeyError."""
    from wf.research.ngc.params import choose_tier, load_smoke_record

    with frozen("offered"):
        params = params_file(tmp_path)
        pace = {m: 0.5 for m in params.candidate_models()}
        tier = choose_tier(params, pace, 0.1)["tier"]
        full = {"study": "NGC4666", "tier": tier, "pace_s": pace, "smoke_gpu_hours": 0.1, "g0_pass": True,
                "g5_pass": {m: False for m in params.candidate_models()}, "smoke_budget_mode": "sacct"}
        p = tmp_path / "A2.json"
        p.write_text(json.dumps(full))
        assert load_smoke_record(p, params).tier == tier
        # review m1: smoke hours that are not sacct-accounted are refused
        for mode in ("fallback (sacct unavailable)", "logs (no scheduler)", None):
            p.write_text(json.dumps({**full, "smoke_budget_mode": mode}))
            with pytest.raises(SystemExit, match="smoke_budget_mode"):
                load_smoke_record(p, params)
        p.write_text(json.dumps({**full, "pace_s": {k: v for k, v in pace.items() if k != "llama3.1-8b"}}))
        with pytest.raises(SystemExit, match=r"pace_s lacks .*llama3\.1-8b"):
            load_smoke_record(p, params)
        p.write_text(json.dumps({**full, "g5_pass": {}}))
        with pytest.raises(SystemExit, match="g5_pass lacks"):
            load_smoke_record(p, params)
    with frozen("plain_only"):  # no cached routine offered: g5_pass is not needed
        params = params_file(tmp_path, g5="plain_only", name="A1b.json")
        p.write_text(json.dumps({**full, "g5_pass": {}, "tier": choose_tier(params, pace, 0.1)["tier"]}))
        assert load_smoke_record(p, params).g5_pass == {}


# ---------------- review C1: heartbeat during loading, ownership before every unit, stale-lock takeover ----------------

def test_heartbeat_thread_keeps_the_lock_live_during_a_slow_load(tmp_path, monkeypatch):
    """A model load longer than LOCK_STALE_S must not let a second job take the lock: the background thread refreshes
    the heartbeat while the scorer is being built."""
    import time as _time

    monkeypatch.setattr(R, "LOCK_THREAD_S", 0.02)
    params = params_file(tmp_path)
    fails, succ = fixture()
    out = tmp_path / "o"
    clock = Clock(step=1.0)
    checked = []

    def slow_load():
        clock.t += R.LOCK_STALE_S + 600  # the load takes 40 minutes of (fake) time
        deadline = _time.time() + 10
        while _time.time() < deadline:
            if json.loads((out / R.LOCK).read_text())["t_heartbeat"] == clock():
                break
            _time.sleep(0.01)
        why = R.acquire_lock(out, {"session": "second-job"}, clock())
        checked.append(why)
        assert R.lock_holder(out, clock())["job"] == "core"
        return FakeScorer()

    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=slow_load, failures=fails,
                    successes=succ, clock=clock)
    assert checked and checked[0] and checked[0].startswith("another NGC4666 job holds")
    assert res["status"] == "complete" and not (out / R.LOCK).exists()


def test_stale_lock_takeover_stops_the_first_job_before_its_next_unit(tmp_path, monkeypatch):
    """Job A stalls for longer than LOCK_STALE_S inside its first unit (no heartbeat), job B takes the stale lock over;
    A must notice before its next unit, stop with exit 6 without writing a status, and leave B's lock alone."""
    monkeypatch.setattr(R, "LOCK_THREAD_S", 3600.0)  # the thread never fires: A is "frozen"
    params = params_file(tmp_path)
    fails, succ = fixture()
    out = tmp_path / "o"
    clock = Clock(step=1.0)
    taken = []

    class Stalls(FakeScorer):
        def score_item(self, *a, **k):
            r = super().score_item(*a, **k)
            if self.calls == 1:
                clock.t += R.LOCK_STALE_S + 1
                taken.append(R.acquire_lock(out, {"session": "job-B", "job": "core"}, clock()))
            return r

    sc = []
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params),
                    scorer_factory=lambda: sc.append(Stalls()) or sc[-1], failures=fails, successes=succ, clock=clock)
    assert taken == [None]  # B took the stale lock over
    assert res == {"status": "lock_lost", "exit": R.EXIT_LOCK}
    assert sc[0].calls == 1  # A scored no unit after the takeover
    d = out / "core_qwen3-8b"
    rows = R.read_rows(d / R.ROWS)
    assert rows and len({r["unit"] for r in rows}) == 1
    assert not (d / R.STATUS).exists()  # no status written by the job that lost the lock
    lock = json.loads((out / R.LOCK).read_text())
    assert lock["session"] == "job-B" and lock["took_over_stale_lock"]["job"] == "core"  # B's lock survives A's exit
    assert [e.get("reason") for e in R.read_rows(d / R.LOG) if e.get("event") == "stop"] == ["lock_lost"]


def test_heartbeat_reports_ownership_and_never_overwrites_another_lock(tmp_path, monkeypatch):
    import time as _time

    out = tmp_path
    assert R.acquire_lock(out, {"session": "A"}, 100.0) is None
    assert R.heartbeat_lock(out, "A", 200.0) is True
    assert json.loads((out / R.LOCK).read_text())["t_heartbeat"] == 200.0
    assert R.heartbeat_lock(out, "B", 300.0) is False
    assert json.loads((out / R.LOCK).read_text())["t_heartbeat"] == 200.0
    # the thread stops refreshing (and flags the loss) once another session holds the lock
    monkeypatch.setattr(R, "LOCK_THREAD_S", 0.01)
    with R.LockKeeper(out, "A", lambda: 400.0) as k:
        (out / R.LOCK).write_text(json.dumps({"session": "B", "t_heartbeat": 350.0}))
        t_end = _time.time() + 5
        while not k.lost.is_set() and _time.time() < t_end:
            _time.sleep(0.01)
        assert k.lost.is_set() and not k.owns()
    assert json.loads((out / R.LOCK).read_text()) == {"session": "B", "t_heartbeat": 350.0}
    (out / R.LOCK).unlink()
    assert R.heartbeat_lock(out, "A", 500.0) is False and not (out / R.LOCK).exists()


# ---------------- deviation D1: a model whose cache cannot be cut back ----------------

class HybridFakeScorer(FakeScorer):
    """A FakeScorer whose model cannot run the cached routine (as Qwen3.5-9B's hybrid cache); scoring a cached unit
    would be a test failure."""

    def cached_routine_problem(self):
        return "cache layer 0 (LinearAttentionLayer) holds a recurrent state, which crop cannot roll back"

    def score_item(self, prompts, o_plus, o_minus, routine):
        assert routine == "plain", "a cached unit was scored on a model whose cache cannot be cut back"
        return super().score_item(prompts, o_plus, o_minus, routine)


def test_d1_smoke_skips_cached_units_when_the_cache_cannot_be_cut_back(tmp_path, small_smoke):
    from wf.research.ngc.gates import g5_cached

    params = params_file(tmp_path)
    fails, succ = fixture()
    res = R.run_job("smoke", "qwen3.5-9b", params, tmp_path / "o", scorer_factory=lambda: HybridFakeScorer("qwen3.5-9b"),
                    failures=fails, successes=succ)
    assert res["status"] == "complete"
    d = tmp_path / "o" / "smoke_qwen3.5-9b"
    rows = R.read_rows(d / "scores.jsonl")
    assert rows and all(r["routine"] == "plain" for r in rows)
    assert len({r["id"] for r in rows if r["set"] == "failure"}) == 10
    ev = [e for e in R.read_rows(d / "job_log.jsonl") if e.get("event") == "cached_routine_unavailable"]
    assert len(ev) == 1 and "recurrent state" in ev[0]["reason"]
    g = g5_cached(rows)
    assert g["pass"] is False and g["reason"].startswith("no cached rows")
    # the full run then uses plain passes: an A2 that records the G5 failure agrees with the rows on disk
    assert R.verify_g5(tmp_path / "o", "qwen3.5-9b", params, a2_for(params, g5={"qwen3.5-9b": False})) == "plain"
    with pytest.raises(SystemExit, match="G5 check refused"):
        R.verify_g5(tmp_path / "o", "qwen3.5-9b", params, a2_for(params, g5={"qwen3.5-9b": True}))


def test_d1_resume_after_the_crop_failure_scores_nothing_again(tmp_path, small_smoke):
    """The failed smoke wrote every plain unit, then stopped at the first cached unit. Resumed under D1, the job
    scores no unit twice and ends complete without cached rows."""
    params = params_file(tmp_path)
    fails, succ = fixture()

    class CrashesOnCached(FakeScorer):
        def score_item(self, prompts, o_plus, o_minus, routine):
            if routine == "cached":
                raise RuntimeError("`crop` was called, but the current layer does not track past states.")
            return super().score_item(prompts, o_plus, o_minus, routine)

    with pytest.raises(RuntimeError, match="crop"):
        R.run_job("smoke", "qwen3.5-9b", params, tmp_path / "o", scorer_factory=lambda: CrashesOnCached("qwen3.5-9b"),
                  failures=fails, successes=succ)
    d = tmp_path / "o" / "smoke_qwen3.5-9b"
    before = (d / "scores.jsonl").read_text()
    sc = HybridFakeScorer("qwen3.5-9b")
    res = R.run_job("smoke", "qwen3.5-9b", params, tmp_path / "o", scorer_factory=lambda: sc, failures=fails,
                    successes=succ)
    assert res["status"] == "complete" and res["new_units"] == 0 and sc.calls == 0
    assert (d / "scores.jsonl").read_text() == before


def test_d1_models_whose_cache_can_be_cut_back_keep_the_frozen_smoke_units(tmp_path, small_smoke):
    params = params_file(tmp_path)
    fails, succ = fixture()

    class Croppable(FakeScorer):
        def cached_routine_problem(self):
            return None

    for name, f in (("o_old", FakeScorer), ("o_new", Croppable)):
        R.run_job("smoke", "qwen3-8b", params, tmp_path / name, scorer_factory=f, failures=fails, successes=succ)
    keys = [[(r["unit"], r["cond"], r["readout"], r["L"]) for r in R.read_rows(tmp_path / n / "smoke_qwen3-8b" /
                                                                                 "scores.jsonl")]
            for n in ("o_old", "o_new")]
    assert keys[0] == keys[1] and any("|cached" in k[0] for k in keys[0])
