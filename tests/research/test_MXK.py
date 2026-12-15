"""MXK: crossing, truth, byte identity with MX, wording, gates, scoring order and resume, fixed readings, launcher. No GPU, no model."""
import collections
import datetime as dt
import importlib.util
import json
import os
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
    assert all(x in t for x in ("## bad", "why", "unfinished", A.CANCEL, A.CHANCE, "'Yes' and 'No' together, goal-free questions: median 1.000")) and "nan" not in t and "@@" not in t
    assert res["bad"]["stage2"]["answer_mass"]["min"] > .999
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

def test_final_analysis_runs_once_and_provisional_ones_stay_apart(tmp_path, monkeypatch):
    s1 = {"eligible": True, "format": "rules", "conditions": ["S", "k1"], "reason": None, "formats": E.load()["models"]["qwen3-8b"]["formats"]}
    monkeypatch.setattr(E, "load", lambda: {"models": {"mock": s1, "two": s1}, "run_order": ["mock", "two"]})
    monkeypatch.setattr(I, "require_frozen", lambda: {"x": "1"})
    go = lambda *a: A.main(["--root", str(tmp_path), *a])  # noqa: E731
    met = lambda d: json.loads((tmp_path / d / "metrics.json").read_text())  # noqa: E731
    R.run_model(tmp_path, Mock(), meta())
    assert go("--id", "7") == 0 and not (tmp_path / "analysis_final").exists()
    assert met("provisional_7")["models"]["two"]["status"] == "unfinished" and met("provisional_7")["models"]["mock"]["status"] == "read"
    assert "PROVISIONAL" in (tmp_path / "provisional_7/report.md").read_text()
    with monkeypatch.context() as m:                                        # killed while writing: nothing is left that blocks
        m.setattr(A, "report", lambda r: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            go("--id", "8")
    assert go("--id", "8") == 0
    R.run_model(tmp_path, Mock(), meta(model="two"))
    assert go("--id", "9") == 0 and met("analysis_final")["complete"] and met("analysis_final")["final"] and not (tmp_path / "provisional_9").exists()
    with pytest.raises(SystemExit):
        go("--id", "10", "--final")
    (tmp_path / "analysis_final").rename(tmp_path / "x"); (tmp_path / "scores/two/DONE.json").unlink()
    assert go("--id", "11", "--final") == 0 and not met("analysis_final")["complete"] and "final" in met("analysis_final")["models"]["two"]["status"]


def test_estimands_by_value():
    """Noise-free arrays: the planted numbers come back exactly, also the correction and the parts on 'top'."""
    kw = dict(sd=0., world_sd=0., o=2., r=.5, direct=.6, assume=.3, prep=.25)
    x = M.study(0, n=6, **kw)
    r = A.analyse(x, I.CONDS)["scales"]["L"]
    assert np.allclose([r[k]["est"] for k in ("M_H", "M_J", "M*", "I*", "o", "r", "D*", "match", "cross")],
                       [.6 + .25, .25, .6, .3 + .15, 2, .5, .3, .6, .6])
    assert np.isclose(r["top_net_effect"]["est"], .6 - .3 * (2 - .5)) and np.isclose(r["top_state_mediated"]["est"], -.45)
    assert np.isclose(r["top_state_mediated"]["est"] + r["top_differential_half"]["est"] + r["top_common_to_both_goal_types"]["est"], r["top_net_effect"]["est"])
    d = A.analyse(x, I.CONDS)["directional"]["all"]["goal top, asked top"]["L"]
    assert np.isclose(d["net"]["est"], r["top_net_effect"]["est"]) and np.isclose(d["J"]["est"], -.25)


def test_halves_and_d_star_by_condition():
    """Unequal pushes move only the matching half; unequal penalties only the cross half; strength by condition leaves D* at 0."""
    C = np.zeros((2, 2, 2, 4, 2))
    L0 = np.array([[[3., 2.], [-2., -1.]], [[1., -.5], [-.5, -2.5]]])       # action, state, condition: r/o differs by condition
    C[..., 0], C[..., 1] = L0[..., None], -L0[..., None]
    f = lambda **k: {n: v["est"] for n, v in A.core(A.scales(M.planted(C, 0, noise=0., **k)))["scales"]["L"].items()}  # noqa: E731
    x = f(d=(1., .4))
    assert np.allclose([x["match"], x["cross"], x["M*"], x["I*"]], [.3, 0, .15, .35])
    x = f(pen=(1., .4))
    assert np.allclose([x["match"], x["cross"], x["I*"]], [0, -.3, .35])
    x = f(lam=(.05, .4))
    assert abs(x["D*"]) < 1e-9 and x["match"] > 0 and x["cross"] > 0
    Z = A.scales(M.planted(C, 0, noise=0., lam=(.05, .4)))["L"]             # the pooled ratio would leave a remainder
    st, (o, r) = A.stars(Z), A.state_response(Z)
    assert abs(st["I*"].mean() - r.mean() / o.mean() * st["M*"].mean()) > .01
    assert np.isclose(f(lam=.2)["M*"], .2 * o.mean()) and np.isclose(f(lam=.2)["I*"], .2 * r.mean())
    x = f(lam=.3, cancel=True)
    assert abs(x["top_net_effect"]) < 1e-9 and x["D*"] > .05


def test_mixing_in_probability_gives_zero_d_star_on_p_only():
    x = A.core(A.scales(M.planted(M.load_cells()["qwen3-8b"], 0, noise=0., lam=.15, scale="P")))["scales"]
    assert abs(x["P"]["D*"]["est"]) < 1e-9 and abs(x["L"]["D*"]["est"]) > .02


LINEAR = dict(zip(M.LINEAR, ((0, 0), (0, 1), (1, 0), (1, 0), (1, 0), (1, 1), (0, 0), (0, 0), (0, 1), (0, 0), (0, 0), (1, 0), (0, 0), (0, 0), (-1, 0))))


@pytest.mark.parametrize("case", list(M.LINEAR))
def test_linear_readers(case):
    """(state, matching push beyond it: named or on log-odds only), and the sentences that go with them."""
    rs = [A.analyse(M.study(j, **M.LINEAR[case]), I.CONDS) for j in range(10)]
    got = lambda r: (r["reading"]["state"], int(r["reading"]["direct"] or r["reading"]["direct_log_odds_only"]))  # noqa: E731
    ok = [r for r in rs if got(r) == LINEAR[case]]
    assert len(ok) >= 8, collections.Counter(map(got, rs))
    w = ". ".join(ok[0]["reading"]["words"])
    assert "State route: " in w and "Direct route: " in w and A.CANCEL in ok[0]["sentences"]
    assert (A.LIMIT in w) == bool(LINEAR[case][0] or case.startswith("L and P"))
    if case.startswith("preposition"):
        assert "preposition" in w and A.sign(ok[0]["scales"]["L"]["M_J"]) == 1
    if case.startswith("push towards Yes"):
        y = ok[0]["directional"]["all"]["goal in, asked in"]
        assert A.sign(y["Y"]["net"]) == 1 and A.sign(y["L"]["net"]) == 0
    if "reported state moves" in case:
        assert "with a matching change in the reported state" in w
    if "shortcut only" in case or "r above 0" in case:
        assert "without a detected change in the reported state" in w
    if "r above 0" in case:
        assert "a matching effect that the state-mediated route could produce" in w and "not evidence that there is none" in w
    if "cancelling" in case:
        assert abs(np.mean([r["scales"]["L"]["top_net_effect"]["est"] for r in rs])) < .05 and ok[0]["reading"]["direct"] and "Mixed" in w
        assert A.sign(ok[0]["scales"]["L"]["top_differential_half"]) == 1 and A.sign(ok[0]["scales"]["L"]["top_state_mediated"]) == -1
    if "floor" in case:
        assert "compressed" in ok[0]["agreement"]["M*"]["probability_reading"]
    if case.startswith("L and P"):
        assert "scales disagree for M*" in w and "no state route is named. The log-odds words alone would be: state-mediated" in w
        assert "log-odds alone: state-mediated" in ok[0]["reading"]["summary"]


@pytest.mark.parametrize("case", list(M.CASES))
def test_planted_routes_on_real_goal_free_values(case):
    """The committed simulation (section 10) has at most about 5% wrong routes except the stated limit; a small rerun agrees with it."""
    f = json.loads(M.RESULT.read_text())
    assert f["analysis_sha"] == I.lock()["analysis_sha"]
    rows = [r for r in f["rows"] if r["case"] == case and r["n"]]
    assert len(rows) >= 3 and all(r["n"] >= 200 for r in rows)
    assert all(r["wrong"] > .9 if case.startswith("LIMIT") else r["wrong"] <= .05 for r in rows)
    x = M._one((case, "olmo2-7b-instruct", 20))
    y = next(r for r in rows if r["model"] == "olmo2-7b-instruct")
    assert all(abs(x[k] - y[k]) < .25 for k in ("wrong", "state", "direct", "direct_log_odds_only"))


def test_practice_cells_are_goal_free_and_match_the_eligibility_record():
    d, el = json.loads(M.CELLS.read_text()), E.load()
    assert "explore" in d["what"] and list(M.load_cells()) == sorted(el["run_order"])
    for m, v in d["models"].items():
        C, e = np.array(v["cells"]), el["models"][m]
        y = e["formats"][e["format"]]
        assert v["practice_scores_sha256"] == y["practice_scores_sha256"] and v["conditions"] == e["conditions"]
        L = (C[..., 0] - C[..., 1]) / 2
        for i, a in enumerate(I.ACTIONS):
            assert np.isclose((L[i, 0] - L[i, 1]).mean(), y["state_effect"][a]["est"], atol=1e-3)


def test_reading_table():
    def rd(m=0, i=0, d=0, a=None, c=None, pm=None, pi=None, dp=None, comp=False, un=False, unp=False, mh=1):
        e = lambda s: {"est": float(s) or .01, "ci95": [s - .5, s + .5]}  # noqa: E731
        o = lambda x, y: y if x is None else x  # noqa: E731
        L = {"M*": e(m), "I*": e(i), "D*": {**e(d), "unstable": un}, "match": e(o(a, m)), "cross": e(o(c, m)), "M_H": e(mh), "M_J": {"est": 2.}}
        Pp = {"M*": e(o(pm, m)), "I*": e(o(pi, i)), "D*": {**e(o(dp, d)), "unstable": unp}}
        r = A.reading(L, Pp, {"M*": .01 if m else .5, "I*": .01 if i else .5}, e(0), comp)
        return r["state"], r["direct"], r["direct_log_odds_only"], " | ".join(r["words"])
    x = rd(1); assert x[:3] == (1, False, False) and "pattern shown, without a detected" in x[3] and A.LIMIT in x[3]
    x = rd(-1); assert x[0] == -1 and "reverse pattern" in x[3] and A.LIMIT in x[3]
    x = rd(1, 1, 1); assert x[:3] == (1, True, False) and "Mixed" in x[3]
    x = rd(0, 1, 1); assert x[:3] == (0, True, False) and "matching push shown" in x[3]
    # B1: both halves are needed, in M*'s sign
    for s in (1, -1):
        assert "unequal matching pushes" in rd(s, c=0)[3] and "unequal effects on the action" in rd(s, a=0)[3] and "neither of its halves" in rd(s, a=0, c=0)[3]
        assert all(rd(s, **k)[0] == 0 for k in ({"c": 0}, {"a": 0}, {"a": 0, "c": 0}, {"c": -s}, {"a": -s}))
    # B2: a direct part needs I*, D* on both scales, and an uncompressed probability scale
    for k in ({"dp": 0}, {"dp": -1}, {"pi": -1}, {"comp": True}, {"unp": True}):
        x = rd(1, 1, 1, **k); assert x[:3] == (1, False, True) and "log-odds only, not named" in x[3] and "Mixed" not in x[3]
    assert "D* is above 0 but I* is not rejected" in rd(0, 0, 1)[3] and not rd(0, 0, 1)[1]
    x = rd(1, 1, 1, un=True); assert x[:3] == (1, False, False) and "unstable" in x[3]
    # M2: a negative D* keeps the state words; M3: a disagreement blocks only its own route
    x = rd(1, 1, -1); assert x[0] == 1 and "lowered beyond" in x[3] and "could produce" in x[3]
    assert rd(1, 1, 1, dp=-1)[0] == 1
    x = rd(1, 1, 1, pm=-1); assert x[:2] == (0, True) and "log-odds words alone" in x[3]
    # m3: I* below 0 is not called "not rejected"
    x = rd(0, -1, -1); assert "(I* is below 0)" in x[3] and "I* is not rejected" not in x[3]


def test_saturation_is_flagged_from_the_single_questions():
    x = M.study(0, n=96, sd=0., world_sd=0., o=0., r=0.)
    x = {k: (np.full_like(v, -9.) if k in ("lc", "lr") else v) for k, v in x.items()}          # "No" to both: P = 0.5
    sc = A.scales(x)
    assert np.allclose(sc["P"], .5) and [q.mean() for q in A.saturated(sc)] == [1., 1.] and A.core(sc)["saturated"] == [1., 1.]
    assert "compressed" in A.directional(sc)["goal in, asked in"]["agreement_net"]["probability_reading"]
    x["lr"][:] = 0.
    assert [q.mean() for q in A.saturated(A.scales(x))] == [1., 0.]
    s = A.sensitivity(A.scales(x)); assert s["n_worlds"] == 0 and s["note"] == "not assessable"
    x["lc"][..., :30] = 0.; assert "L" in A.sensitivity(A.scales(x))
    x["lc"][..., 29] = -9.; assert A.sensitivity(A.scales(x))["note"] == "not assessable"        # 29 worlds


def test_sensitivity_selects_blocks_by_goal_free_scores_only():
    x = M.study(3, assume=.4)
    far = np.arange(96) < 30
    x["lc"][:, 1, 0][..., far] += 30; x["lr"][:, 1, 0][..., far] -= 30         # "top", open: saturated in 30 worlds
    s = A.sensitivity(A.scales(x))
    ref = A.sensitivity(A.scales(M.study(3, assume=.4)))
    assert s["n_worlds"] <= ref["n_worlds"] and "L" in s and s["n_world_states"] < ref["n_world_states"]
    y = {k: v.copy() for k, v in x.items()}
    y["lc"][2:] += 5
    assert A.sensitivity(A.scales(y))["n_world_states"] == s["n_world_states"]


# ---------------- launcher ----------------

spec = importlib.util.spec_from_file_location("MXK_launch", S.REPO / "pace/research/MXK_launch.py")
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)
MS = ["m1", "m2"]
J = lambda st, left, lim, g=1, n="other", i="1", why="Priority": (n, st, g, left, lim, i, why)  # noqa: E731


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
    st = lambda act=(), hist=None, done=(), an=None, own=90, cov=(), ours=None: Q.step(list(act), hist or {}, MS, list(done), an, own, cov, ours)  # noqa: E731
    main = lambda *r: {Q.MAIN: [(i, *x) for i, x in enumerate(r)]}  # noqa: E731
    assert st()[2] == ("main",)
    h, _, c = st(full); assert c is None and h.startswith("IN PROGRESS: waiting")
    h, _, c = st([J("PENDING", 90, 90, 1, Q.MAIN)]); assert c is None and "pending" in h
    assert st(hist=main(("FAILED", "3:0")), done=["m1"])[2] == ("main",)                       # one resume
    assert st(full, main(("FAILED", "3:0")), ["m1"], cov=["m1"])[2] is None                                # the rule holds for a resume too
    h, L, c = st(hist=main(("FAILED", "3:0"), ("TIMEOUT", "0:0")), done=["m1"]); assert c == ("analyse", "final") and any("already resumed 1" in x for x in L)
    h, L, c = st(hist=main(("FAILED", "3:0"), ("TIMEOUT", "0:0"))); assert c is None and h.startswith("NOT RUN to the end: 0 of 2")
    h, L, c = st(hist=main(("CANCELLED", "0:0"))); assert c is None and h.startswith("IN PROGRESS") and "NEEDS ATTENTION" in L[-1]
    assert st(hist=main(("COMPLETED", "0:0")), done=MS)[2] == ("analyse",)
    h, L, c = st(hist={**main(("FAILED", "1:0")), Q.ANALYSE: [(9, "FAILED", "1:0"), (10, "FAILED", "1:0")]}, done=MS)
    assert c is None and "NEEDS ATTENTION" in L[-1]
    assert st(hist=main(("COMPLETED", "0:0")), done=MS, an="full")[0] == "ALL DONE" == st(done=MS, an="final")[0]
    h, _, c = st(hist=main(("TIMEOUT", "0:0"), ("TIMEOUT", "0:0")), done=["m1"], an="final"); assert c is None and h.startswith("NOT RUN to the end: 1 of 2")
    # M4: the pending GPU job is held and released by the rule; other people's holds are left alone
    mine = lambda why="Priority": J("PENDING", 90, 90, 1, Q.MAIN, "77", why)  # noqa: E731
    h, _, c = st(full + [mine()]); assert c == ("hold", "77") and "now held" in h
    assert st([J("RUNNING", 1230, 1300), J("PENDING", 600, 600), mine()])[2] is None             # 1,920 with its own 90
    assert st([J("RUNNING", 1231, 1300), J("PENDING", 600, 600), mine()])[2] == ("hold", "77")
    h, _, c = st(full + [mine("JobHeldUser")], ours="77"); assert c is None and "held" in h
    assert st([mine("JobHeldUser")], ours="77")[2] == ("release", "77")
    for ours in (None, "76"):
        h, L, c = st([mine("JobHeldUser")], ours=ours); assert c is None and "by hand" in h and "NEEDS ATTENTION" in L[-1]
    assert st(full + [J("RUNNING", 80, 90, 1, Q.MAIN, "77", "None")])[2] is None
    # a start that left with 75 is neither a run nor a resume; six at most
    w = ("FAILED", "75:0")
    assert st(hist=main(w, w, ("FAILED", "3:0"), w), done=["m1"], cov=["m1"])[2] == ("main",) and st(full, main(w))[2] is None
    h, L, c = st(hist=main(*[w] * 6)); assert c is None and h.startswith("NOT RUN: the GPU job started 6 times") and "deferred 6 times" in L[-1]
    h, L, c = st(hist=main(*[w] * 6, ("FAILED", "3:0")), done=["m1"]); assert c == ("analyse", "final")
    # M5: finished models of a job that died are read while scoring waits, once
    assert st(full, main(("TIMEOUT", "0:0")), ["m1"])[2] == ("provisional",) and st(full, main(("TIMEOUT", "0:0")), ["m1"], cov=["m1"])[2] is None
    assert st(hist=main(("TIMEOUT", "0:0")), done=["m1"])[2] == ("main",) and st(hist=main(("CANCELLED", "0:0")), done=["m1"])[2] == ("provisional",)
    assert st(full, {**main(("TIMEOUT", "0:0")), Q.PROVISIONAL: [(8, "FAILED", "1:0"), (9, "FAILED", "1:0")]}, ["m1"])[2] is None
    h, _, c = st(full + [J("RUNNING", 9, 9, 0, Q.PROVISIONAL)], main(("TIMEOUT", "0:0")), ["m1"]); assert c is None and "provisional" in h
    # m1: at most 45 jobs listed after a submission; a hold needs no slot
    cpu = [J("PENDING", 5, 5, 0)]
    assert st(cpu * 44)[2] == ("main",) and st(cpu * 45)[2] is None and "free submit slot" in st(cpu * 45)[0]
    assert st(cpu * 45 + full + [mine()])[2] == ("hold", "77")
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
        a = tmp_path / "runs/provisional_1"; a.mkdir(); (a / "metrics.json").write_text('{"models": {}}'); (a / "SHA256SUMS").write_text("")
        calls.clear(); assert Q.tick() is False and calls == [["limit"], ["analyse"]]
        a = tmp_path / "runs/analysis_final"; a.mkdir(); (a / "metrics.json").write_text('{"complete": true}'); (a / "SHA256SUMS").write_text("")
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


def test_hold_release_and_check_at_start(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "X", str(tmp_path)); monkeypatch.setattr(Q, "CODE", str(S.REPO)); monkeypatch.setattr(Q, "now", lambda: dt.datetime(2026, 12, 15, 12))
    monkeypatch.setattr(Q.time, "sleep", lambda s: None); monkeypatch.setenv("MXK_LIMIT_S", "5400")
    calls, rc = [], [0]
    def fake(cmd, timeout=0):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0 if cmd[-1] == "limit" else rc[0], "1:30:00\n" if cmd[-1] == "limit" else "")
    monkeypatch.setattr(Q, "sh", fake)
    act = [[J("RUNNING", 1900, 1900), J("PENDING", 600, 600), J("PENDING", 90, 90, 1, Q.MAIN, "77", "Priority")]]
    monkeypatch.setattr(Q, "jobs", lambda: (act[0], {}))
    mark = tmp_path / "held_by_launcher"
    rc[0] = 1; Q.tick(); assert calls[-1] == ["scontrol", "hold", "77"] and "NEEDS ATTENTION" in (tmp_path / "STATUS.txt").read_text()
    rc[0] = 0; Q.tick(); assert calls[-1] == ["scontrol", "hold", "77"] and mark.read_text() == "77"
    act[0] = act[0][:2] + [act[0][2][:6] + ("JobHeldUser",)]
    calls.clear(); Q.tick(); assert [c for c in calls if c[0] == "scontrol"] == [] and "held" in (tmp_path / "STATUS.txt").read_text()
    act[0] = act[0][2:]; Q.tick(); assert calls[-1] == ["scontrol", "release", "77"] and not mark.exists()
    # at the start: its own job does not count, its own limit does
    run = J("RUNNING", 90, 90, 1, Q.MAIN, "77", "None")
    for other, want in (([], 0), ([J("RUNNING", 1230, 1300), J("PENDING", 600, 600)], 0), ([J("RUNNING", 1231, 1300), J("PENDING", 600, 600)], 75)):
        act[0] = other + [run]; assert Q.check_start() == want
    monkeypatch.setattr(Q, "jobs", lambda: None); assert Q.check_start() == 75
    # successor: late, once, with a free slot
    me = J("RUNNING", 60, 60, 0, Q.LAUNCH)
    for listed, n in (([me], 1), ([me, me], 0), ([me] + [J("PENDING", 5, 5, 0)] * 44, 0)):
        monkeypatch.setattr(Q, "jobs", lambda: (listed, {})); calls.clear(); Q.successor(); assert len(calls) == n  # noqa: B023


def _job(tmp_path, stage="main", check=0, score=0, analyse=0):
    """The real job script with a stub preamble and interpreter; returns (exit code, calls)."""
    d = tmp_path / "code/pace/research"; d.mkdir(parents=True, exist_ok=True)
    log = tmp_path / "log"; log.write_text("")
    py = tmp_path / "py"
    py.write_text(f"""#!/bin/bash
case "$*" in
  *--check-start*) echo check >> {log}; exit {check} ;;
  "-") cat > /dev/null; exit 0 ;;
  -c*) echo m1 m2 ;;
  *score*) echo "score $5" >> {log}; [[ $5 == m1 ]] && exit {score}; exit 0 ;;
  *analyse*) echo "analyse ${{*:3}}" >> {log}; exit {analyse} ;;
esac
""")
    py.chmod(0o755)
    (d / "MXK_env.sh").write_text(f"set -euo pipefail\nPY={py}; MXK_TAG=t; MXK_RUNS=R; MXK_CODE=C; nvidia-smi() {{ :; }}\n")
    e = {"PATH": os.environ["PATH"], "MXK_CODE_HINT": str(tmp_path / "code"), "MXK_STAGE": stage, "MXK_LIMIT_S": "5400", "SLURM_JOB_ID": "5"}
    r = subprocess.run(["bash", S.REPO / "pace/research/MXK_job.sbatch"], env=e, cwd=S.REPO, capture_output=True, text=True)
    return r.returncode, log.read_text().splitlines()


def test_job_checks_first_and_always_analyses(tmp_path):
    an = "analyse --root R --id 5"
    assert _job(tmp_path) == (0, ["check", "score m1", "score m2", an])
    assert _job(tmp_path, check=75) == (75, ["check"])                        # nothing is loaded or scored
    assert _job(tmp_path, score=1) == (1, ["check", "score m1", "score m2", an])
    assert _job(tmp_path, score=3) == (3, ["check", "score m1", an])
    assert _job(tmp_path, analyse=1)[0] == 1 and _job(tmp_path, score=3, analyse=1)[0] == 3
    assert _job(tmp_path, stage="provisional") == (0, [an])


def test_deferred_starts_do_not_use_up_the_resume(tmp_path):
    s = (S.REPO / "pace/research/MXK_submit.sh").read_text()
    fn = s[s.index("earlier() {"):s.index("sub() {")]
    for rows, want in (("", "1:30:00"), ("60|75:0\n60|75:0\n", "1:30:00"), ("60|75:0\n5400|3:0\n0|0:0\n", "0:58:00"), ("600|1:0\n600|3:0\n", None)):
        r = subprocess.run(["bash", "-c", f"set -euo pipefail\nsacct() {{ printf '{rows}'; }}\n{fn}\nlimit"], capture_output=True, text=True)
        assert (r.stdout.strip() or None) == want, r.stderr


def test_preposition_sentence_follows_the_direction_of_the_effect():
    e = lambda x, lo, hi, **k: {"est": x, "ci95": [lo, hi], "p": 0.0001, **k}  # noqa: E731
    base = {"I*": e(0, -1, 1), "D*": e(0, -1, 1), "match": e(-1, -1.2, -.8), "cross": e(-1, -1.2, -.8), "M_J": e(0, -.1, .1)}
    L = {**base, "M*": e(-1, -1.2, -.8), "M_H": e(-1, -1.2, -.8)}
    r = A.reading(L, L, {"M*": 0.001, "I*": 0.9}, e(0, -1, 1), False)
    assert r["state"] == -1 and not any("preposition" in w for w in r["words"])
    P = {**L, "M*": e(0, -.1, .1), "match": e(0, -.1, .1), "cross": e(0, -.1, .1), "M_J": e(-1, -1.2, -.8)}      # all of it with the J lines too
    assert any("belongs to the preposition" in w for w in A.reading(P, P, {"M*": 0.9, "I*": 0.9}, e(0, -1, 1), False)["words"])


def test_a_compressed_model_says_that_no_direct_part_can_be_named():
    e = lambda x, lo, hi, **k: {"est": x, "ci95": [lo, hi], "p": 0.0001, **k}  # noqa: E731
    L = {k: e(0, -1, 1) for k in ("M*", "I*", "D*", "match", "cross", "M_H", "M_J")}
    w = lambda c: " ".join(A.reading(L, L, {"M*": 0.9, "I*": 0.9}, e(0, -1, 1), c)["words"])  # noqa: E731
    assert "not evidence against one" in w(True) and "however large" not in w(False)
