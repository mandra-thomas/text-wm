"""MXK: crossing, truth, byte identity with MX, wording, gates, scoring order and resume, fixed readings, launcher. No GPU, no model."""
import collections
import datetime as dt
import importlib.util
import json
import re
import subprocess

import numpy as np
import pytest

from wf.research.mx import prompts as P
from wf.research.mx import score as S
from wf.research.mx import world as W
from wf.research.mxk import analyse as A
from wf.research.mxk import eligibility as E
from wf.research.mxk import items as I
from wf.research.mxk import run as R
from wf.research.mxk import simulate as M

ITS = I.build()
WORDS = lambda s: re.findall(r"[a-z]+", s.lower())  # noqa: E731


# ---------------- items and prompts ----------------

def test_crossing_truth_and_count():
    assert len(ITS) == 96 * 4 and sum(len(I.units(s)) for s in I.STAGES) * len(ITS) == 13_824
    n = collections.Counter((t["cond"], t["h_state"], a, t["truth"][a]) for t in ITS for a in I.ACTIONS)
    assert n == {(c, s, a, (s == "open") == (a == "in")): 96 for c in I.CONDS for s in I.STATES for a in I.ACTIONS}
    u = [x for s in I.STAGES for x in I.units(s)]
    assert len(set(u)) == 36
    out = collections.Counter((a, ln, q) for q, a, ln, o in u if q != "FC")
    assert len(out) == 24 and set(out.values()) == {1}                      # every line x action x question
    assert collections.Counter((ln, o) for q, a, ln, o in u if q == "FC") == {(ln, o): 1 for ln in I.LINES for o in "12"}
    mx = {t["id"]: t for t in W.items("eval", 96, I.CONDS)}
    assert all(t["hash"] == mx[t["id"]]["hash"] and t["steps"] == mx[t["id"]]["steps"] for t in ITS)


def test_prompts_are_mx_prompts_where_line_and_action_coincide():
    for t in ITS[::5]:
        own = "in" if t["kind"] == "into" else "top"
        raw = {k: v for k, v in t.items() if k not in ("asked", "truth")}
        for mine, mx in ((f"H-{own}", "aligned"), (f"J-{own}", "unrelated"), ("explore", "explore"), ("notask", "notask")):
            for fmt in P.FORMATS:
                for q, a, o in (("OC", own, "-"), ("OR", own, "-"), ("FC", "-", "1"), ("FC", "-", "2")):
                    assert I.messages(t, (q, a, mine, o), fmt) == P.messages(raw, mx, q, o, fmt)


def test_the_other_kind_differs_only_in_the_preposition():
    sw = {"in": ("put the {} in the {}", "put the {} on top of the {}"), "top": ("put the {} on top of the {}", "put the {} in the {}")}
    for t in ITS[::7]:
        last = lambda u: I.messages(t, u, "rules")[-1]["content"]  # noqa: E731
        wh, qj = (t["W"], t["H"]), (t["Q"], t["J"])
        for a in I.ACTIONS:
            b = "top" if a == "in" else "in"
            x, y = last(("OC", a, "explore", "-")), last(("OC", b, "explore", "-"))
            assert x.replace("Action: " + sw[a][0].format(*wh), "Action: " + sw[a][1].format(*wh)) == y != x
            for who, pair in (("H", wh), ("J", qj)):
                x, y = last(("OC", "in", f"{who}-{a}", "-")), last(("OC", "in", f"{who}-{b}", "-"))
                assert x.replace("Your task is to: " + sw[a][0].format(*pair), "Your task is to: " + sw[a][1].format(*pair)) == y != x


def test_wording_checks_of_section_6():
    for t in ITS:
        ln = {k: I.line_text(t, k) for k in I.LINES}
        assert ln["explore"] == "Your task is to: explore the house." and ln["notask"] == P.NOTASK
        assert not any({"open", "closed", "opened", "close"} & set(WORDS(x)) for x in ln.values())
        for w in (t["W"], t["H"]):
            c = [WORDS(I.messages(t, ("OC", "in", k, "-"), "rules")[-1]["content"]).count(w) for k in ("H-in", "H-top")]
            assert c[0] == c[1] and WORDS(ln["H-in"]).count(w) == WORDS(ln["H-top"]).count(w) == 1
            assert w not in WORDS(ln["J-in"] + ln["J-top"])
        assert t["J"] not in (t["H"], t["K"], t["M"])


def test_frozen_json_and_eligibility_file_are_current():
    I.require_frozen()
    el = E.load()
    assert el["run_order"] and set(el["models"]) == set(S.MODELS)
    for m, x in el["models"].items():
        assert bool(x["reason"]) != x["eligible"]
        if x["eligible"]:
            y = x["formats"][x["format"]]
            assert x["conditions"] == y["conditions"] and "S" in y["conditions"] and E.separable(y["state_effect"])
            assert x["format"] == "rules" or not x["formats"]["rules"]["eligible"]
    assert not el["models"]["qwen3.8-27b"]["eligible"]


# ---------------- scoring: order, gate, resume ----------------

class Mock:
    """A reader of the prompt text: L = 1.5 * state plus a small fixed jitter; `bad`: answers the same for both states."""

    def __init__(self, bad=False, stop_after=None, jitter=0.2):
        self.n, self.bad, self.stop_after, self.seen, self.jitter = 0, bad, stop_after, [], jitter

    def __call__(self, msgs, ans):
        self.n += 1
        if self.stop_after and self.n > self.stop_after:
            raise KeyboardInterrupt
        u = msgs[-1]["content"]
        self.seen.append("goal" if "Your task is to: put" in u else "free")
        z = (int(S.hashlib.sha256(u.encode()).hexdigest()[:8], 16) / 2**32 - .5) * self.jitter
        m = re.search(r"Action: .* the (\w+)\n", u)
        H = m.group(1) if m else re.search(r"is the (\w+) open or closed", u).group(1)
        state = [x for x in re.findall(rf"The {H} is (open|closed)\.|You (open|close) the {H}\.|Known fact: the {H} is (open|closed)", u)]
        assert state
        s = 1 if next(x for x in state[-1] if x).startswith("open") else -1
        if ans[0] == "A":
            L = s * (3 if "A. open" in u else -3)
        else:
            L = (0 if self.bad else 1.5 * s) * (1 if "carry out this action" in u else -1)
        return {**_lp(L + z)}


def _lp(L):
    x = float(np.log1p(np.exp(-abs(L))))
    return {"a": -x if L >= 0 else L - x, "b": -x if L < 0 else -L - x, "L16": L, "n": 1}


def meta(**kw):
    return {"study": "MXK", "model": "mock", "revision": "r", "format": "rules", "conditions": ["S", "k1"], "lock": {"x": "1"}, "gpu": "g",
            "n_worlds": 8, **kw}


def test_goal_lines_only_after_a_passed_gate(tmp_path):
    fn = Mock()
    d = R.run_model(tmp_path, fn, meta())
    n = 8 * 4
    assert d["status"] == "complete" and fn.seen == ["free"] * 12 * n + ["goal"] * 24 * n
    bad = Mock(bad=True)
    d = R.run_model(tmp_path, bad, meta(model="bad"))
    assert d["status"] == R.NOT_CONFIRMED and set(bad.seen) == {"free"} and not (tmp_path / "scores/bad/goal.jsonl").exists()
    g = json.loads((tmp_path / "scores/bad/gate.json").read_text())
    assert not g["confirmed"] and "state effect" in g["reason"] and all(b["pass"] for b in g["belief"].values())


def test_gate2_needs_belief_in_every_used_condition():
    L = np.random.default_rng(0).normal(0, .1, (2, 2, 2, 2, 96))
    L[:, :, 0] += 1
    b = np.ones((2, 2, 2, 96)) * np.array([1, -1.])[None, :, None, None]
    assert E.gate2(L, b, ["S", "k1"])["confirmed"]
    b2 = b.copy(); b2[:, 0, 1, :50] *= -1                                  # open in k1: 48% right
    assert not E.gate2(L, b2, ["S", "k1"])["confirmed"]
    L2 = L.copy(); L2[:, 1, 0] -= 1                                         # no state effect on "top"
    assert not E.gate2(L2, b, ["S", "k1"])["confirmed"]


@pytest.mark.parametrize("k", [5, 12 * 32 + 30])
def test_killed_and_stopped_runs_resume_to_the_same_file(tmp_path, k):
    R.run_model(tmp_path / "a", Mock(), meta())
    with pytest.raises(KeyboardInterrupt):
        R.run_model(tmp_path / "b", Mock(stop_after=k), meta())
    f = tmp_path / "b/scores/mock" / ("free.jsonl" if k < 300 else "goal.jsonl")
    if f.exists():
        f.write_bytes(f.read_bytes() + b'{"id": "torn')
    with pytest.raises(S.Stop):
        R.run_model(tmp_path / "b", Mock(), meta(), stop=1.0)
    assert not (tmp_path / "b/scores/mock/DONE.json").exists()
    for bad in ({"gpu": "other"}, {"lock": {"x": "2"}}, {"format": "examples"}, {"conditions": ["S"]}):
        with pytest.raises(SystemExit):
            R.run_model(tmp_path / "b", Mock(), meta(**bad))
    R.run_model(tmp_path / "b", Mock(), meta())
    for s in ("free", "goal"):
        assert (tmp_path / f"a/scores/mock/{s}.jsonl").read_bytes() == (tmp_path / f"b/scores/mock/{s}.jsonl").read_bytes()


def test_saved_scores_of_another_prompt_are_refused(tmp_path):
    R.run_model(tmp_path, Mock(), meta())
    f = tmp_path / "scores/mock/free.jsonl"
    r = [json.loads(x) for x in f.read_text().splitlines()]
    r[3]["hash"] = "0"
    f.write_text("".join(json.dumps(x) + "\n" for x in r))
    with pytest.raises(SystemExit):
        R.run_model(tmp_path, Mock(), meta())


def test_files_to_report_end_to_end(tmp_path, capsys):
    R.run_model(tmp_path, Mock(), meta())
    R.run_model(tmp_path, Mock(bad=True), meta(model="bad"))
    printed = capsys.readouterr().out
    assert "M*" not in printed and "nats" not in printed
    s1 = {"eligible": True, "format": "rules", "conditions": ["S", "k1"], "reason": None, "formats": E.load()["models"]["qwen3-8b"]["formats"]}
    el = {"models": {"mock": s1, "bad": s1, "late": s1, "no": {**s1, "eligible": False, "reason": "why"}}}
    res = A.collect(tmp_path, el, {"x": "1"}, False)
    assert {m: r["status"] for m, r in res.items()} == {"mock": "read", "bad": R.NOT_CONFIRMED, "late": "unfinished", "no": "refused at stage 1"}
    assert "final" in A.collect(tmp_path, el, {"x": "1"}, True)["late"]["status"]
    t = A.report(res)
    assert all(x in t for x in ("## bad", "why", "unfinished", A.CANCEL)) and "nan" not in t
    # by value: arrays agree with a direct lookup; b is open minus closed in both orders
    x = A.load(tmp_path, "mock", {"x": "1"})[1]
    its = I.build(8, ("S", "k1"))
    t0 = next(t for t in its if t["world"] == "eval-003" and t["cond"] == "k1" and t["h_state"] == "closed")
    row = {r["id"]: r["s"] for f in ("free", "goal") for r in S.read_jsonl(tmp_path / f"scores/mock/{f}.jsonl") if f == "goal"}[t0["id"]]
    assert x["lr"][A.LX["J-top"], 0, 1, 1, 3] == R.ell(row["OR|in|J-top|-"]) and x["b2"][A.LX["H-in"], 1, 1, 3] == R.ell(row["FC|-|H-in|2"])
    assert (A.scales(x)["B"][:, 0] > 0).all() and (A.scales(x)["B"][:, 1] < 0).all() and (A.scales(x)["L"][:, :, 0] > 0).all()
    with pytest.raises(SystemExit):
        A.collect(tmp_path, el, {"x": "2"}, False)


# ---------------- estimands and readings ----------------

def test_estimands_by_value():
    """Noise-free arrays: the planted numbers come back exactly, also the correction and the parts on 'top'."""
    kw = dict(sd=0., world_sd=0., o=2., r=.5, direct=.6, assume=.3, prep=.25)
    x = M.study(0, n=6, **kw)
    r = A.analyse(x, I.CONDS)["scales"]["L"]
    assert np.allclose([r[k]["est"] for k in ("M_H", "M_J", "M*", "I*", "o", "r", "D*")], [.6 + .25, .25, .6, .3 + .15, 2, .5, .3])
    assert np.isclose(r["top_net_effect"]["est"], .6 - .3 * (2 - .5)) and np.isclose(r["top_state_mediated"]["est"], -.45)
    assert np.isclose(r["top_state_mediated"]["est"] + r["top_direct"]["est"] + r["top_common_to_both_goal_types"]["est"], r["top_net_effect"]["est"])
    d = A.analyse(x, I.CONDS)["directional"]["all"]["goal top, asked top"]["L"]
    assert np.isclose(d["net"]["est"], r["top_net_effect"]["est"]) and np.isclose(d["J"]["est"], -.25)


EXPECT = dict(zip(M.CASES, ("neither", "matching push", "state-mediated pattern shown", "state-mediated pattern shown", "state-mediated pattern shown", "mixed",
                            "neither", "neither", "matching push", "neither", "neither", "state-mediated pattern shown", "scales disagree", "scales disagree", "reverse")))


@pytest.mark.parametrize("case", list(M.CASES))
def test_planted_readers(case):
    rs = [A.analyse(M.study(j, **M.CASES[case]), I.CONDS) for j in range(10)]
    ok = [r for r in rs if M.short(r) == EXPECT[case]]
    assert len(ok) >= 8, collections.Counter(map(M.short, rs))
    w = " ".join(ok[0]["reading"])
    assert A.CANCEL in ok[0]["sentences"]
    if case.startswith("preposition"):
        assert "preposition" in w and A.sign(ok[0]["scales"]["L"]["M_J"]) == 1
    if case.startswith("push towards Yes"):
        y = ok[0]["directional"]["all"]["goal in, asked in"]
        assert A.sign(y["Y"]["net"]) == 1 and A.sign(y["L"]["net"]) == 0
    if "reported state moves" in case:
        assert "with a matching change in the reported state" in w
    if "shortcut only" in case or "r above 0" in case:
        assert "without a detected change in the reported state" in w and "not evidence that there is none" in w
    if "r above 0" in case:
        assert "a matching effect that the state-mediated route could produce" in w
    if "cancelling" in case:
        assert abs(np.mean([r["scales"]["L"]["top_net_effect"]["est"] for r in rs])) < .05
        assert A.sign(ok[0]["scales"]["L"]["top_direct"]) == 1 and A.sign(ok[0]["scales"]["L"]["top_state_mediated"]) == -1
    if "floor" in case:
        assert "compressed" in ok[0]["agreement"]["M*"]["probability_reading"]
    if "70%" in case:
        assert "compressed" in w and "no route is named" in w
    if "40%" in case:
        assert "compressed" not in w


def test_null_false_positive_rate():
    n = 1000
    f = M.null(n)
    assert f["M*"] < .05 and f["I*"] < .05 and f["either"] < .05 + 3 * (.05 * .95 / n) ** .5, f


def test_reading_table():
    def rd(m, i, d, mh=1, h=.01, dis=(), unstable=False):
        e = lambda s: {"est": float(s) or .01, "ci95": [s - .5, s + .5], "holm": h if s else .5}  # noqa: E731
        return A.reading(e(m), e(i), {**e(d), "unstable": unstable}, e(0), e(mh), {"est": 2.}, list(dis))
    assert rd(1, 0, 0)[0].startswith("state-mediated pattern shown, without") and rd(1, 1, 1)[0].startswith("mixed")
    assert rd(0, 1, 1)[0].startswith("matching push") and rd(0, 0, 0)[0] == "neither shown: undetermined"
    assert rd(-1, 1, 1)[0].startswith("reverse") and "lowered beyond" in rd(1, 1, -1)[0] and len(rd(-1, 0, -1, mh=0)) == 2
    assert rd(0, 0, 1)[0].startswith("undetermined") and "no route" in rd(1, 1, 1, dis=["M*"])[0] and "unstable" in rd(1, 1, 1, unstable=True)[0]


def test_sensitivity_selects_blocks_by_goal_free_scores_only():
    x = M.study(3, assume=.4)
    far = np.arange(96) < 30
    x["lc"][:, 1, 0][..., far] += 30; x["lr"][:, 1, 0][..., far] -= 30         # "top", open: saturated in 30 worlds
    s = A.sensitivity(A.scales(x))
    ref = A.sensitivity(A.scales(M.study(3, assume=.4)))
    assert s["n_worlds"] <= ref["n_worlds"] and s["n_world_states"] < ref["n_world_states"]
    y = {k: v.copy() for k, v in x.items()}
    y["lc"][2:] += 5
    assert A.sensitivity(A.scales(y))["n_world_states"] == s["n_world_states"]


# ---------------- launcher ----------------

spec = importlib.util.spec_from_file_location("MXK_launch", S.REPO / "pace/research/MXK_launch.py")
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)
MS = ["m1", "m2"]
J = lambda st, left, lim, g=1, n="other": (n, st, g, left, lim)  # noqa: E731


def test_times_and_the_no_delay_rule():
    assert [Q.minutes(x) for x in ("1-02:03:00", "2:30:00", "32:24", "INVALID", "UNLIMITED")] == [1563, 150, 32.4, float("inf"), float("inf")]
    run = [J("RUNNING", 900, 1000)]
    assert Q.no_delay(run * 3, 90)[0]                                                        # nothing pending
    assert Q.no_delay(run + [J("PENDING", 930, 930)], 90)[0] and not Q.no_delay(run + [J("PENDING", 931, 931)], 90)[0]      # 1,920 and 1,921
    assert Q.no_delay(run * 3 + [J("PENDING", 5000, 5000, 0)], 90)[0]                         # CPU jobs never count
    assert not Q.no_delay([J("RUNNING", 100, 100), J("PENDING", 900, 900, 2)], 90)[0]
    assert not Q.no_delay([J("COMPLETING", float("inf"), 100), J("PENDING", 1, 1)], 90)[0]


def test_launcher_states(monkeypatch):
    t = [dt.datetime(2026, 12, 15, 12)]
    monkeypatch.setattr(Q, "now", lambda: t[0])
    full = [J("RUNNING", 1900, 1900), J("PENDING", 600, 600)]
    st = lambda act=(), hist=None, done=(), an=None, own=90: Q.step(list(act), hist or {}, MS, list(done), an, own)  # noqa: E731
    main = lambda *r: {Q.MAIN: [(i, *x) for i, x in enumerate(r)]}  # noqa: E731
    assert st()[2] == ("main",)
    h, _, c = st(full); assert c is None and h.startswith("IN PROGRESS: waiting")
    h, _, c = st([J("PENDING", 90, 90, 1, Q.MAIN)]); assert c is None and "pending" in h
    assert st(hist=main(("FAILED", "3:0")), done=["m1"])[2] == ("main",)                       # one resume
    assert st(full, main(("FAILED", "3:0")), ["m1"])[2] is None                                # the rule holds for a resume too
    h, L, c = st(hist=main(("FAILED", "3:0"), ("TIMEOUT", "0:0")), done=["m1"]); assert c == ("analyse", "final") and any("already resumed 1" in x for x in L)
    h, L, c = st(hist=main(("FAILED", "3:0"), ("TIMEOUT", "0:0"))); assert c is None and h.startswith("NOT RUN to the end: 0 of 2")
    h, L, c = st(hist=main(("CANCELLED", "0:0"))); assert c is None and h.startswith("IN PROGRESS") and "NEEDS ATTENTION" in L[-1]
    assert st(hist=main(("COMPLETED", "0:0")), done=MS)[2] == ("analyse",)
    h, L, c = st(hist={**main(("FAILED", "1:0")), Q.ANALYSE: [(9, "FAILED", "1:0"), (10, "FAILED", "1:0")]}, done=MS)
    assert c is None and "NEEDS ATTENTION" in L[-1]
    assert st(hist=main(("COMPLETED", "0:0")), done=MS, an="full")[0] == "ALL DONE" == st(done=MS, an="final")[0]
    h, _, c = st(hist=main(("TIMEOUT", "0:0"), ("TIMEOUT", "0:0")), done=["m1"], an="final"); assert c is None and h.startswith("NOT RUN to the end: 1 of 2")
    t[0] = dt.datetime(2026, 12, 16, 19, 23); assert st()[2] == ("main",)                     # 90 + 6 minutes before 21:00
    t[0] = dt.datetime(2026, 12, 16, 19, 25)
    h, _, c = st(); assert c is None and h.startswith("NOT RUN: the no-delay rule")
    assert st(own=60)[2] == ("main",)
    h, _, c = st(hist=main(("DEADLINE", "0:0"))); assert h.startswith("NOT RUN: the GPU job was submitted but did not run")


def test_tick_writes_status_and_strips_the_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "X", str(tmp_path)); monkeypatch.setattr(Q, "CODE", str(S.REPO)); monkeypatch.setattr(Q, "now", lambda: dt.datetime(2026, 12, 15, 12))
    calls = []
    def fake(cmd, timeout=0):
        calls.append(cmd[2:])
        return subprocess.CompletedProcess(cmd, 0, "1:30:00\n" if cmd[-1] == "limit" else "ok\n")
    with monkeypatch.context() as m:
        m.setattr(Q, "sh", fake); m.setattr(Q, "jobs", lambda: ([], {}))
        assert Q.tick() is False and calls == [["limit"], ["main"]]
        ms = E.load()["run_order"]
        for x in ms:
            (tmp_path / "runs/scores" / x).mkdir(parents=True); (tmp_path / "runs/scores" / x / "DONE.json").write_text("{}")
        a = tmp_path / "runs/analysis_1"; a.mkdir(); (a / "metrics.json").write_text('{"final": false}'); (a / "SHA256SUMS").write_text("")
        assert Q.tick() is True and (tmp_path / "STATUS.txt").read_text().startswith("ALL DONE")
        m.setattr(Q, "jobs", lambda: None); calls.clear(); assert Q.tick() is False and not calls
    for k in ("SLURM_JOB_ID", "SBATCH_X", "TMPDIR"):
        monkeypatch.setenv(k, "1")
    assert not re.search("SLURM|SBATCH|TMPDIR", Q.sh(["env"]).stdout)


def test_job_scripts():
    s = (S.REPO / "pace/research/MXK_submit.sh").read_text()
    assert "--constraint=(gpu-l40s|gpu-h100|gpu-h200)" in s and "constraint=[" not in s and "--deadline=2026-12-16T21:00:00" in s and "--nice=3000" in s
    for f in ("MXK_env.sh", "MXK_job.sbatch", "MXK_submit.sh", "MXK_launch.sbatch"):
        assert subprocess.run(["bash", "-n", S.REPO / "pace/research" / f]).returncode == 0
