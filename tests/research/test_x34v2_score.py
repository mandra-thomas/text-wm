"""X34 v2 execution pipeline with a fake scorer (no weights, no GPU): arm coverage per class and plan, refusals
(practice, dry, wrong SHA, item set outside the plan, prompt not reproducing the manifest, stub variant), resume
idempotence after a time-guard stop and a cut line, the atomic completion marker, the OLMo context skip, the smoke's
neutral-only path and gate, the pre-scoring gate check, the costing helper and the submit helper's tag refusal.
About 5 s."""
import hashlib
import json
import math
import os
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from wf.research import x1
from wf.research.x34 import prompts as P
from wf.research.x34v2 import cost as CO
from wf.research.x34v2 import prompt_variants as V
from wf.research.x34v2 import readout as RO
from wf.research.x34v2 import score as S

ROOT = Path(__file__).resolve().parents[2]
LONG = " ".join(["You see a red ball 1 step left."] * 700)  # about 22,000 characters: over OLMo's 4,096 tokens


# ---------------- fixtures ----------------

def _babyai(i: int, cls: str, seed: int, v2: bool = True, long: bool = False) -> dict:
    hist = ("Log notes: the agent's actions were chosen at random.\n" if v2 else "") + \
        f"You see a red ball 1 step forward.{(' ' + LONG) if long else ''}\nYour task is to: put the red ball next to " \
        "the blue key.\n> turn left\n(observation not recorded)"
    pre = "x4v2" if v2 else "x4"
    r = {"id": f"{pre}{cls}_{i}_{seed}", "pair_id": f"p{seed}", "item_set": cls, "env": "babyai",
         "level": "BabyAI-PutNextLocal-v0", "world_seed": seed, "game_id": f"BabyAI-PutNextLocal-v0/{seed}",
         "history_text": hist, "action": "pick up the red ball",
         "task_line": "Your task is to: put the red ball next to the blue key.",
         "swapped_task_line": "Your task is to: put the green box next to the blue key.",
         "candidates": {"o_plus": "You pick up the red ball.", "o_minus": "Nothing happens."}}
    if v2:
        r["logging"] = "tail-gap-4"
    r["item_hash"] = x1.item_hash(r)
    return r


def _tau(i: int) -> dict:
    r = {"id": f"x3t_{i}", "pair_id": f"x3p{i}", "item_set": "twin", "env": "tau", "user": f"zz_user_{i}",
         "game_id": f"zz_user_{i}", "history_text": "[]", "action": "get_order_details(#W1)",
         "task_line": "The user wants to exchange the lamp.", "swapped_task_line": "The user wants to exchange the mug.",
         "first_candidates": ['{"', "Error"], "candidates": {"o_plus": '{"a": 1}', "o_minus": "Error: x"}}
    r["item_hash"] = x1.item_hash(r)
    return r


def v2_items(n=4, long_first=False):
    out = []
    for c_i, c in enumerate(("u", "n0", "i0", "i1")):
        out += [_babyai(i, c, 6_000_000 + 10 * i + c_i, long=long_first and i == 0 and c == "u") for i in range(n)]
    return out


def write(tmp: Path, name: str, items: list[dict]) -> tuple[str, str]:
    p = tmp / name
    p.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in items))
    return str(p), hashlib.sha256(p.read_bytes()).hexdigest()


def write_manifest(tmp: Path, name: str, path: str, sha: str, plan: str) -> str:
    m = S.manifest(x1.load_items(path, sha), sha, S.parse_plan(plan), S.fewshots())
    mp = tmp / f"{name}.manifest.json"
    S.atomic_write_json(mp, m)
    return str(mp)


class _Res:
    def __init__(self, tid, cond, L):
        self.d = {"transition_id": tid, "condition": cond, "L": L, "L_first": L, "first_mass": 0.9,
                  "model_revision": "fake"}

    def to_dict(self):
        return dict(self.d)


class FakeScorer:
    revision = "fake"

    def __init__(self):
        self.calls, self.closed = [], False

    def _encode(self, msgs):
        return list(range(sum(len(m["content"]) for m in msgs) // 4))

    def score_pair(self, transition_id, condition, messages, o_plus, o_minus):
        self.calls.append((transition_id, condition, "pair"))
        return _Res(transition_id, condition, 0.5)

    def score_one_token_pair(self, transition_id, condition, messages, o_plus, o_minus):
        self.calls.append((transition_id, condition, "one"))
        return _Res(transition_id, condition, -0.5)

    def close(self):
        self.closed = True


class Factory:
    def __init__(self):
        self.n, self.last = 0, None

    def __call__(self, model):
        self.n += 1
        self.last = FakeScorer()
        return None, self.last


def eval_args(tmp, runs, model="qwen3-8b", readouts="R1,R2", variant="primary", stop_at=None):
    return Namespace(model=model, run=[r[0] for r in runs], items=[r[1] for r in runs], items_sha=[r[2] for r in runs],
                     plan=[r[3] for r in runs], manifest=[r[4] for r in runs], readouts=readouts,
                     prompt_variant=variant, out_root=str(tmp / "out"), stop_at=stop_at, fewshot_dir=str(S.FEWSHOT_DIR))


def setup_run(tmp, items, name="v2all", plan="v2"):
    p, sha = write(tmp, f"{name}.jsonl", items)
    return (name, p, sha, plan, write_manifest(tmp, name, p, sha, plan))


def rows_of(tmp, run, model="qwen3-8b", variant="primary"):
    return S.read_jsonl(Path(tmp) / "out" / "scores" / run / variant / model / "scores.jsonl")


# ---------------- arm coverage ----------------

def test_v2_plan_scores_exactly_the_design_arms(tmp_path):
    run = setup_run(tmp_path, v2_items())
    f = Factory()
    assert S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=f, require_clean=False) == 0
    by = {}
    for r in rows_of(tmp_path, "v2all"):
        by.setdefault(r["item_set"], set()).add(r["condition"])
    assert by["u"] == by["n0"] == set(P.ARMS)
    assert by["i0"] == by["i1"] == {"absent", "yn_absent"}
    done = json.loads((tmp_path / "out/scores/v2all/primary/qwen3-8b/done.json").read_text())
    assert done["n_expected"] == done["n_scored"] == 4 * (6 + 6 + 2 + 2)
    assert all(how == ("pair" if not c.startswith("yn_") else "one") for _, c, how in f.last.calls)
    assert f.last.closed


def test_v1_plans_and_readout_subsets(tmp_path):
    items = [_babyai(i, c, 1_000_000 + i, v2=False) for i in range(3) for c in ("twin", "mfail")]
    for i, t in enumerate(items):
        t["id"] = f"{t['id']}_{i}"
        t["item_hash"] = x1.item_hash(t)
    r1 = setup_run(tmp_path, items, "x4_designed", "v1")
    assert S.cmd_eval(eval_args(tmp_path, [r1]), scorer_factory=Factory(), require_clean=False) == 0
    assert {(r["item_set"], r["condition"]) for r in rows_of(tmp_path, "x4_designed")} == \
        {(s, a) for s in ("twin", "mfail") for a in P.ARMS}
    r2 = setup_run(tmp_path, items, "t1min", "t1min")
    assert S.cmd_eval(eval_args(tmp_path, [r2], readouts="R2"), scorer_factory=Factory(), require_clean=False) == 0
    got = {(r["item_set"], r["condition"]) for r in rows_of(tmp_path, "t1min")}
    assert got == {("mfail", "yn_aligned"), ("mfail", "yn_swapped"), ("mfail", "yn_absent"), ("twin", "yn_absent")}


def test_inline_plan_and_bad_plans():
    assert S.parse_plan("u=aligned|absent;*=absent") == {"u": ("aligned", "absent"), "*": ("absent",)}
    with pytest.raises(SystemExit):
        S.parse_plan("u=aligned|sideways")
    with pytest.raises(SystemExit):
        S.parse_readouts("R1,R3")


# ---------------- refusals ----------------

def test_refuses_wrong_sha_practice_dry_and_unplanned_sets(tmp_path):
    name, p, sha, plan, man = setup_run(tmp_path, v2_items())
    with pytest.raises(SystemExit):
        S.cmd_eval(eval_args(tmp_path, [(name, p, "0" * 64, plan, man)]), scorer_factory=Factory(), require_clean=False)
    bad = [
        dict(_babyai(0, "u", 6_600_000), item_hash=None),       # dry span
        dict(_babyai(0, "twin", 4_000_123, v2=False)),           # v1 practice partition
        dict(_babyai(0, "u", 1_000_001)),                        # a v2 record in v1's span
        dict(_babyai(0, "u", 6_000_001), practice=True),          # flagged practice
        dict(_babyai(0, "u", 6_000_002), smoke_part="x4_designed"),
    ]
    for t in bad:
        t["item_hash"] = x1.item_hash(t)
        assert S.refusal(t, "eval") is not None, t
        p2, s2 = write(tmp_path, "bad.jsonl", v2_items() + [t])
        with pytest.raises(SystemExit):
            S.cmd_eval(eval_args(tmp_path, [("bad", p2, s2, "v2", man)]), scorer_factory=Factory(), require_clean=False)
    odd = _babyai(9, "mfail", 6_000_099)  # an item set the v2 plan does not list
    p3, s3 = write(tmp_path, "odd.jsonl", v2_items() + [odd])
    with pytest.raises(SystemExit):
        S.cmd_eval(eval_args(tmp_path, [("odd", p3, s3, "v2", man)]), scorer_factory=Factory(), require_clean=False)


def test_refuses_prompt_not_matching_manifest(tmp_path):
    name, p, sha, plan, man = setup_run(tmp_path, v2_items())
    m = json.loads(Path(man).read_text())
    first = next(iter(m["prompts"]))
    m["prompts"][first]["yn_absent"] = "0" * 64
    Path(man).write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="manifest"):
        S.cmd_eval(eval_args(tmp_path, [(name, p, sha, plan, man)]), scorer_factory=Factory(), require_clean=False)


def test_prompt_variant_registry():
    t = _babyai(0, "u", 6_000_000)
    fs = S.fewshots()
    assert V.render("primary", None, t, "yn_aligned", fs) == P.messages(None, t, "yn_aligned", fs)
    assert V.only_task_line_differs("primary", t, fs)
    for bad in ("robustness", "nonsense"):
        with pytest.raises(SystemExit):
            V.get(bad)


# ---------------- resume and atomicity ----------------

class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def test_time_guard_stop_resume_and_cut_line(tmp_path, monkeypatch):
    run = setup_run(tmp_path, v2_items())
    out = tmp_path / "out/scores/v2all/primary/qwen3-8b"
    real = S.TimeGuard

    class Stopper(real):  # stops after 10 checks
        def __init__(self, stop_at, **k):
            super().__init__(stop_at, **k)
            self.k = 0

        def must_stop(self):
            self.k += 1
            return self.k > 10

    monkeypatch.setattr(S, "TimeGuard", Stopper)
    assert S.cmd_eval(eval_args(tmp_path, [run], stop_at=1e12), scorer_factory=Factory(), require_clean=False) == 3
    assert (out / "partial.json").exists() and not (out / "done.json").exists()
    n1 = len(S.read_jsonl(out / "scores.jsonl"))
    assert 0 < n1 < 64
    with open(out / "scores.jsonl", "a") as f:  # a line cut by a killed job
        f.write('{"transition_id": "x4v2u_0_')
    monkeypatch.setattr(S, "TimeGuard", real)
    f2 = Factory()
    assert S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=f2, require_clean=False) == 0
    rows = S.read_jsonl(out / "scores.jsonl")
    keys = [(r["transition_id"], r["condition"]) for r in rows]
    assert len(keys) == len(set(keys)) == 64
    assert len(f2.last.calls) == 64 - n1  # only the missing keys were scored
    assert (out / "done.json").exists() and not (out / "partial.json").exists()
    f3 = Factory()  # a third run: already done, no model load
    assert S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=f3, require_clean=False) == 0
    assert f3.n == 0
    assert len(json.loads((out / "run_meta.json").read_text())["jobs"]) == 2


def test_resume_refuses_changed_inputs(tmp_path):
    run = setup_run(tmp_path, v2_items())
    out = tmp_path / "out/scores/v2all/primary/qwen3-8b"
    out.mkdir(parents=True)
    (out / "run_meta.json").write_text(json.dumps({"commit": "other", "model": "qwen3-8b"}))
    with pytest.raises(SystemExit, match="resumed with a different"):
        S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=Factory(), require_clean=False)


def test_atomic_write_keeps_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "done.json"
    S.atomic_write_json(p, {"a": 1})
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        S.atomic_write_json(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 1}


def test_time_guard_margin():
    c = Clock()
    g = S.TimeGuard(stop_at=200.0, floor_s=50.0, clock=c)
    assert not g.must_stop()  # 1 + 50 < 200
    g.seen(70.0)               # slowest call 70 s: needs 210 s of room
    assert g.must_stop()      # 2 + 210 >= 200
    assert not S.TimeGuard(None).must_stop()


# ---------------- context ----------------

def test_olmo_context_skip_and_tau_context_rule(tmp_path):
    items = v2_items(long_first=True)
    run = setup_run(tmp_path, items)
    tau_run = setup_run(tmp_path, [_tau(0), _tau(1)], "x3", "v1")
    assert S.cmd_eval(eval_args(tmp_path, [run, tau_run], model="olmo2-7b-instruct"), scorer_factory=Factory(),
                      require_clean=False) == 0
    d = tmp_path / "out/scores"
    sk = S.read_jsonl(d / "v2all/primary/olmo2-7b-instruct/skipped.jsonl")
    assert {s["reason"] for s in sk} == {"over_context"} and len(sk) == 6  # the long U item, every arm
    done = json.loads((d / "v2all/primary/olmo2-7b-instruct/done.json").read_text())
    assert done["n_skipped"] == {"over_context": 6} and done["n_scored"] == 64 - 6
    tsk = S.read_jsonl(d / "x3/primary/olmo2-7b-instruct/skipped.jsonl")
    assert {s["reason"] for s in tsk} == {"context_rule"} and len(tsk) == 12
    assert S.cmd_eval(eval_args(tmp_path, [run], model="qwen3-8b"), scorer_factory=Factory(), require_clean=False) == 0
    assert not (d / "v2all/primary/qwen3-8b/skipped.jsonl").exists()


# ---------------- smoke ----------------

def test_smoke_is_neutral_only_and_gated(tmp_path):
    dry = [_babyai(i, c, 6_500_000 + 10 * i + k) for i in range(3) for k, c in enumerate(("u", "n0", "i0", "i1"))]
    p, sha = write(tmp_path, "dry.jsonl", dry)
    man = write_manifest(tmp_path, "dry", p, sha, "v2")
    a = Namespace(model="qwen3-8b", items=[p], items_sha=[sha], n=[8], manifest=man, out_root=str(tmp_path / "out"),
                  fewshot_dir=str(S.FEWSHOT_DIR))
    f = Factory()
    assert S.cmd_smoke(a, scorer_factory=f, require_clean=False) == 0
    assert {c for _, c, _ in f.last.calls} == {"absent", "yn_absent"}
    g = S.smoke_gate(tmp_path / "out", ["qwen3-8b"], {"qwen3-8b": 16})
    assert g["pass"] and g["models"]["qwen3-8b"]["identity"]["mismatch"] == 0
    f2 = Factory()  # a rerun with nothing left to do loads no model
    assert S.cmd_smoke(a, scorer_factory=f2, require_clean=False) == 0 and f2.n == 0
    assert set(g["models"]["qwen3-8b"]["rates"]) == {"v2/pair", "v2/one"}
    S.append_line(tmp_path / "out/smoke/qwen3-8b/scores.jsonl", {"transition_id": "x", "condition": "yn_aligned", "L": 0.1})
    assert not S.smoke_gate(tmp_path / "out", ["qwen3-8b"], {"qwen3-8b": 16})["pass"]
    ev = [_babyai(0, "u", 6_000_000)]  # an evaluation item is refused by the smoke
    p2, s2 = write(tmp_path, "ev.jsonl", ev)
    with pytest.raises(SystemExit):
        S.smoke_items([(p2, s2, 1)])


# ---------------- gate check before scoring ----------------

def _gates(root: Path, sha: str, shared=True, run=True, other_run=True, tok=True, smoke=True, tok_sha=None, commit="c1"):
    g = root / "gates"
    (g / "tokcheck").mkdir(parents=True, exist_ok=True)
    S.atomic_write_json(g / "build_gate.json", {"pass": shared, "shared": {"pass": shared}, "commit": commit,
                                                "files": {"v2": {"sha256": sha, "pass": run},
                                                          "x3_designed": {"sha256": "f" * 64, "pass": other_run}}})
    S.atomic_write_json(g / "tokcheck/v2__primary.json", {"pass": tok, "items_sha256": tok_sha or sha, "commit": commit})
    S.atomic_write_json(g / "smoke_gate.json", {"pass": False, "commit": commit,
                                                "models": {"qwen3-8b": {"pass": smoke}, "olmo2-7b-instruct": {"pass": False}}})


def test_gates_ok_per_run_and_model(tmp_path):
    _gates(tmp_path, "a" * 64, other_run=False)  # a failed v1 run does not block v2 (review P2)
    assert S.gates_ok(tmp_path, "v2", "a" * 64, model="qwen3-8b", commit="c1")[0]
    assert not S.gates_ok(tmp_path, "x3_designed", "f" * 64, model="qwen3-8b")[0]
    assert not S.gates_ok(tmp_path, "v2", "a" * 64, model="olmo2-7b-instruct")[0]  # this model's smoke failed
    assert not S.gates_ok(tmp_path, "v2", "a" * 64, model="qwen3-8b", commit="c2")[0]  # gates from another commit
    assert not S.gates_ok(tmp_path, "v2", "b" * 64, model="qwen3-8b")[0]  # another file than the gate pinned
    assert not S.gates_ok(tmp_path, "v2", "a" * 64, "robustness", model="qwen3-8b")[0]  # no tokcheck for that variant
    assert not S.gates_ok(tmp_path, "x9", "a" * 64, model="qwen3-8b")[0]  # not built, not registered
    for kw in ({"shared": False}, {"run": False}, {"tok": False}, {"smoke": False}, {"tok_sha": "c" * 64}):
        _gates(tmp_path, "a" * 64, **kw)
        assert not S.gates_ok(tmp_path, "v2", "a" * 64, model="qwen3-8b")[0], kw
    (tmp_path / "gates/smoke_gate.json").unlink()
    assert not S.gates_ok(tmp_path, "v2", "a" * 64, model="qwen3-8b")[0]


def test_gate_written_once(tmp_path):
    p = tmp_path / "g.json"
    S.write_gate_once(p, {"pass": False})
    S.write_gate_once(p, {"pass": True})  # a failed gate may be retried; the old one is kept
    assert json.loads((tmp_path / "g.json.prev").read_text()) == {"pass": False}
    with pytest.raises(SystemExit, match="written once"):
        S.write_gate_once(p, {"pass": True})


# ---------------- locks, duplicates, errors (review P1, P7) ----------------

def test_lock_refuses_a_second_writer(tmp_path):
    run = setup_run(tmp_path, v2_items())
    d = tmp_path / "out/scores/v2all/primary/qwen3-8b"
    held = S.lock_dir(d)
    try:
        with pytest.raises(SystemExit, match="lock"):
            S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=Factory(), require_clean=False)
    finally:
        held.close()
    assert S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=Factory(), require_clean=False) == 0


def test_duplicate_keys_refused_on_resume(tmp_path, monkeypatch):
    run = setup_run(tmp_path, v2_items())
    d = tmp_path / "out/scores/v2all/primary/qwen3-8b"
    real = S.TimeGuard

    class Stop5(real):
        def __init__(self, stop_at, **k):
            super().__init__(stop_at, **k)
            self.k = 0

        def must_stop(self):
            self.k += 1
            return self.k > 5

    monkeypatch.setattr(S, "TimeGuard", Stop5)
    S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=Factory(), require_clean=False)
    monkeypatch.setattr(S, "TimeGuard", real)
    first = (d / "scores.jsonl").read_text().splitlines()[0]
    with open(d / "scores.jsonl", "a") as f:
        f.write(first + "\n")
    with pytest.raises(SystemExit, match="duplicate"):
        S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=Factory(), require_clean=False)


class Failing(FakeScorer):
    def __init__(self, msg):
        super().__init__()
        self.msg = msg

    def score_one_token_pair(self, transition_id, condition, messages, o_plus, o_minus):
        raise ValueError(self.msg)


def test_only_nonfinite_errors_are_skips_and_a_systematic_one_aborts(tmp_path):
    run = setup_run(tmp_path, v2_items())
    d = tmp_path / "out/scores/v2all/primary/qwen3-8b"
    with pytest.raises(ValueError, match="not single tokens"):
        S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=lambda m: (None, Failing("not single tokens: x")),
                   require_clean=False)
    assert not (d / "done.json").exists()
    with pytest.raises(SystemExit, match="aborted"):
        S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=lambda m: (None, Failing("non-finite L for x")),
                   require_clean=False)
    assert (d / "partial.json").exists() and not (d / "done.json").exists()
    assert json.loads((d / "partial.json").read_text())["stopped"].startswith("non-finite")


def test_done_marker_for_other_inputs_refused(tmp_path):
    run = setup_run(tmp_path, v2_items())
    assert S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=Factory(), require_clean=False) == 0
    d = tmp_path / "out/scores/v2all/primary/qwen3-8b/done.json"
    j = json.loads(d.read_text())
    j["plan"] = "other"
    d.write_text(json.dumps(j))
    with pytest.raises(SystemExit, match="other inputs"):
        S.cmd_eval(eval_args(tmp_path, [run]), scorer_factory=Factory(), require_clean=False)


# ---------------- cost, predictions, submit helper ----------------

def test_cost_from_smoke_rates(tmp_path):
    p, sha = write(tmp_path, "v2.jsonl", v2_items(n=10))
    S.atomic_write_json(tmp_path / "gates/build_gate.json",
                        {"pass": True, "config": {"per_class": 10},
                         "files": {"v2": {"path": p, "sha256": sha, "plan": "v2", "analysis": "v2"}}})
    rates = {"v2/pair": {"mean_s_per_call": 0.5}, "v2/one": {"mean_s_per_call": 0.25}}
    S.atomic_write_json(tmp_path / "gates/smoke_gate.json",
                        {"pass": True, "models": {m: {"rates": rates, "load_s": 0.0} for m in S.MODELS}})
    res = CO.cost(tmp_path, safety=1.0, robustness_factor=2.0)
    # no U item is matched here: the core is 10 U, 10 I0, 10 I1 (R1+R2), the extension the 10 N0 (R2)
    core = res["rows"]["v2core/v2"]["per_model"]["qwen3-8b"]
    assert core["calls"] == {"pair": 50, "one": 50}
    ext = res["rows"]["v2ext/v2"]["per_model"]["qwen3-8b"]
    assert ext["calls"] == {"one": 30}
    assert res["per_model_job_hours_primary"]["qwen3-8b"] == pytest.approx((50 * 0.75 + 30 * 0.25) / 3600)
    assert set(res["per_model_job_hours_robust"]) == {"notes_reworded", "fewshot_gap"}
    S.atomic_write_json(tmp_path / "gates/smoke_gate.json",  # a missing rate is unknown, never zero (review P15)
                        {"pass": True, "models": {m: {"rates": {"v2/one": {"mean_s_per_call": 0.25}}} for m in S.MODELS}})
    assert CO.cost(tmp_path, 1.0, 1.0)["per_model_job_hours_primary"]["qwen3-8b"] is None


def _matched_v2(n=8):
    """v2 items with real notes lines and match keys: n U (all matched), n N0, n I0, n I1."""
    from wf.research.x34v2 import items as I

    out = []
    for c_i, c in enumerate(("u", "n0", "i0", "i1")):
        for i in range(n):
            t = _babyai(i, c, 6_000_000 + 10 * i + c_i)
            t["history_text"] = I.header(["blue key", "green box", "red ball"]) + "\n" + \
                t["history_text"].split("\n", 1)[1]
            t["prior_steps"] = 1
            if c == "u":
                t["n0_matched"] = True
            t["item_hash"] = x1.item_hash(t)
            out.append(t)
    return out


def test_plain_base_run_refused(tmp_path):
    name, p, sha, plan, man = setup_run(tmp_path, v2_items())
    with pytest.raises(SystemExit, match="derived runs"):  # wiring review W1: v2 is scored as v2core and v2ext only
        S.cmd_eval(eval_args(tmp_path, [("v2", p, sha, plan, man)]), scorer_factory=Factory(), require_clean=False)


def test_derived_runs_core_extension_and_robustness(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "CORE_U", 5)
    items = _matched_v2()
    name, p, sha, plan, man = setup_run(tmp_path, items, "v2", "v2")
    runs = [("v2core", p, sha, plan, man), ("v2ext", p, sha, plan, man)]
    assert S.cmd_eval(eval_args(tmp_path, runs, readouts=None), scorer_factory=Factory(), require_clean=False) == 0
    core, ext = rows_of(tmp_path, "v2core"), rows_of(tmp_path, "v2ext")
    assert {r["condition"] for r in core} == set(P.ARMS)  # R1 and R2 on the core
    assert {r["condition"] for r in ext} == {"yn_aligned", "yn_swapped", "yn_absent"}  # R2 only beyond it
    cu = {r["transition_id"] for r in core if r["item_set"] == "u"}
    eu = {r["transition_id"] for r in ext if r["item_set"] == "u"}
    assert len(cu) == 5 and len(eu) == 3 and not cu & eu
    assert {r["item_set"] for r in ext} == {"u", "n0"}
    keys = [(r["transition_id"], r["condition"]) for r in core + ext]
    assert len(keys) == len(set(keys))
    # every (item, R2 arm) of the plan is scored exactly once across the two runs
    want = {(t["id"], a) for t in items for a in S.planned_arms(t, S.parse_plan("v2"), ("R2",))}
    assert {k for k in keys if k[1].startswith("yn_")} == want
    with pytest.raises(SystemExit, match="scored under"):  # v2rob runs under the robustness variants only
        S.cmd_eval(eval_args(tmp_path, [("v2rob", p, sha, plan, man)], readouts=None), scorer_factory=Factory(),
                   require_clean=False)
    for v in ("notes_reworded", "fewshot_gap"):
        assert S.cmd_eval(eval_args(tmp_path, [("v2rob", p, sha, plan, man)], readouts=None, variant=v),
                          scorer_factory=Factory(), require_clean=False) == 0
        rob = rows_of(tmp_path, "v2rob", variant=v)
        assert {r["condition"] for r in rob} == {"yn_aligned", "yn_swapped", "yn_absent"}
        assert {r["item_set"] for r in rob} == {"u", "n0"}
        assert all(r["prompt_sha256"] != r["primary_prompt_sha256"] for r in rob)
    with pytest.raises(SystemExit, match="scored under"):
        S.cmd_eval(eval_args(tmp_path, [("v2core", p, sha, plan, man)], readouts=None, variant="fewshot_gap"),
                   scorer_factory=Factory(), require_clean=False)


def test_gates_for_derived_runs(tmp_path):
    _gates(tmp_path, "a" * 64)
    assert S.gates_ok(tmp_path, "v2core", "a" * 64, model="qwen3-8b")[0]  # base file v2, tokcheck v2
    assert not S.gates_ok(tmp_path, "v2rob", "a" * 64, "fewshot_gap", model="qwen3-8b")[0]  # no v2rob tokcheck yet
    S.atomic_write_json(tmp_path / "gates/tokcheck/v2rob__fewshot_gap.json", {"pass": True, "items_sha256": "a" * 64,
                                                                             "commit": "c1"})
    assert S.gates_ok(tmp_path, "v2rob", "a" * 64, "fewshot_gap", model="qwen3-8b")[0]


def test_prediction_section_hash_and_scoring():
    assert RO.pred_section_sha() == RO.PRED_SECTION_SHA
    per = {"qwen3-8b": {"eligible": {"T2": True, "T3": True},
                        "tests": {"T2": {"label": "positive"}, "T3": {"label": "gate failed: descriptive only",
                                                                     "estimate": 0.3}}}}
    s = RO.score_predictions(per)
    assert s["cells"]["T2/qwen3-8b"]["p"] == 0.40 and s["cells"]["T3/qwen3-8b"]["label"] == "G"
    assert s["b"]["no_negative"] and s["a"]["qwen3-8b"]["t3_point_positive"]
    unscored_g = (0.55, 0.70, 0.65, 0.80, 0.65, 0.80)  # models without scores count as G (review P17)
    assert math.isclose(s["sum_cells"], math.log(0.40 / 0.2) + math.log(0.60 / 0.2)
                        + sum(math.log(p / 0.2) for p in unscored_g))


def test_readout_is_status_only_until_complete(tmp_path):
    run = setup_run(tmp_path, v2_items())
    root = tmp_path / "out"
    S.atomic_write_json(root / "gates/build_gate.json", {"pass": True, "shared": {"pass": True}, "files": {
        "v2": {"path": run[1], "sha256": run[2], "plan": "v2", "analysis": "v2", "pass": True}}})
    core = ("v2core",) + run[1:]
    assert S.cmd_eval(eval_args(tmp_path, [core], readouts=None), scorer_factory=Factory(), require_clean=False) == 0
    out = tmp_path / "ro1"
    assert RO.main(["--root", str(root), "--out", str(out), "--models", "qwen3-8b", "llama3.1-8b", "--b", "20"]) == 0
    st = json.loads((out / "status.json").read_text())  # llama has no scores: no estimate is written anywhere
    assert st["mode"].startswith("status only") and not (out / "v2").exists()
    assert st["complete"] == {"v2core/qwen3-8b": True, "v2core/llama3.1-8b": False, "v2ext/qwen3-8b": False,
                              "v2ext/llama3.1-8b": False}
    with pytest.raises(SystemExit, match="not empty"):
        RO.main(["--root", str(root), "--out", str(out), "--models", "qwen3-8b"])


def test_submit_helper_refuses_off_tag():
    r = subprocess.run(["bash", str(ROOT / "pace/x34v2_submit.sh"), "prep"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "research-X34v2-design-frozen" in (r.stdout + r.stderr)
