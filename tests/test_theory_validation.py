"""Planted-effect tests for scripts/research/theory_validation_A.py and theory_validation_B.py (no real data)."""
import importlib.util
import math
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")


def load(name):
    p = Path(__file__).resolve().parents[1] / "scripts/research" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


A = load("theory_validation_A")


def step(action, obs, fail, goal, det=True, reason=None):
    return {"action": action, "obs": obs, "fail": fail, "targets_goal_object": goal, "context_determined": det,
            "determination_reason": reason}


def test_counts_recover_planted_odds_ratio():
    steps = ([step("take mug 1 from desk 1", "You pick up the mug 1.", False, True)] * 90
             + [step("take mug 1 from desk 2", "Nothing happens.", True, True, reason="away_from_receptacle")] * 10
             + [step("take pen 1 from desk 1", "You pick up the pen 1.", False, False)] * 5
             + [step("take pen 1 from desk 2", "Nothing happens.", True, False, reason="hands_full")] * 95)
    tr = list(A.transitions([{"steps": steps}], {}, lambda e: "mug"))
    assert all(t[4] == t[7] for t in tr)
    c = A.count(tr)
    assert c.lam(("verb", "take")) == pytest.approx(math.log((90.5 / 10.5) / (5.5 / 95.5)), abs=1e-9)
    assert c.mix(("verb", "take")) == pytest.approx(math.log((90.5 / 101) / (5.5 / 101)), abs=1e-9)
    # missed-fact cell for "away": every success, only the away failures
    assert c.c[(("fact", "take", "away"), True)] == [90.0, 10.0]
    assert c.c[(("fact", "take", "away"), False)] == [5.0, 0.0]


def test_weights_and_named_flag():
    w = {"take|det": {"succ": 2.0, "fail": 3.0}}
    steps = [step("take mug 1 from desk 1", "You see a pen 2.", False, True),
             step("take pen 2 from desk 1", "Nothing happens.", True, False, reason="hands_full"),
             step("go to desk 1", "x", False, False)]
    tr = list(A.transitions([{"steps": steps}], w, lambda e: "mug"))
    assert [t[5] for t in tr] == [2.0, 3.0] and [t[2] for t in tr] == [False, True]


def test_bayes_reader_effect_is_the_log_odds_ratio_for_any_error_rate():
    """The identity the pre-registration rests on: the task effect is the same whatever was read and however noisy.
    First the algebra, then the theory note's own simulated learner."""
    n = {(1, "s"): 90, (1, "f"): 10, (0, "s"): 5, (0, "f"): 95}
    lam = math.log(90 / 10) - math.log(5 / 95)
    for eta in (0.001, 0.05, 0.4):
        for read in ("s", "f"):
            lo = {}
            for m in (0, 1):
                ls, lf = ((1 - eta, eta) if read == "s" else (eta, 1 - eta))
                lo[m] = math.log(n[(m, "s")] * ls) - math.log(n[(m, "f")] * lf)
            assert lo[1] - lo[0] == pytest.approx(lam)
    T = load("theory_sim")
    for eta in (0.05, 0.3):
        nr = T.NoisyReader([], eta)
        for (m, o), k in {(1, 1): 90, (1, 0): 10, (0, 1): 5, (0, 0): 95}.items():
            nr.n[(T.DS if o else T.DF, m, o)] = float(k)
        for v in (T.DS, T.DF):
            nr.n[(v, 0, 1 if v == T.DF else 0)] = nr.n[(v, 1, 1 if v == T.DF else 0)] = 0.0
        for m in (0, 1):
            nr.n[(T.UND, m, 0)] = nr.n[(T.UND, m, 1)] = 0.0
        for v in (T.DF, T.DS):
            assert nr.predict(v, 1)[1] - nr.predict(v, 0)[1] == pytest.approx(lam, abs=1e-6)


def test_prediction_falls_back_when_unsupported():
    c = A.Counts()
    for i in range(50):
        c.add(("verb", "take"), i % 2 == 0, 1.0, i % 4 == 0)
    items = [{"action_type": "take", "goal_object": "mug", "determination_reason": "hands_full", "history_pairs": []}]
    m, vals, fell = A.predict(c, items, "verb x object", lambda t: False)
    assert fell == 1 and m == pytest.approx(c.lam(("verb", "take")))


def test_every_verdict_branch():
    rng = random.Random(0)
    def near(mu, n=5, sd=0.05):
        return [mu * math.exp(rng.gauss(0, sd)) for _ in range(n)]
    t = {"a": A.level_test(near(2.0), [2.0] * 5), "b": A.level_test(near(1.0), [6.0] * 5),
         "c": A.level_test(near(2.0), [4.0] * 5), "d": A.level_test(near(0.05), [0.0] * 5),
         "e": A.level_test([1.1, 1.2, 1.0, 1.15, 0.9], [0.1] * 5)}
    v = A.verdicts(t)
    assert [v[k]["verdict"] for k in "abcde"] == ["met", "contradicted", "not determined", "met", "contradicted"]
    assert A.direction_test([0.5, 0.6, 0.5], [1.0, 1.1, 1.0], [0.2, 0.22, 0.21], [0.1, 0.11, 0.1])["p_contradicted"] < 0.01
    assert A.direction_test([1.5, 1.6, 1.5], [1.0, 1.1, 1.0], [0.2, 0.22, 0.21], [0.1, 0.11, 0.1])["p_met"] < 0.01
    assert A.direction_test([1.0, 1.02], [1.0, 1.0], [0.2, 0.3], [0.1, 0.2])["p_met"] == 1.0
    assert A.direction_test([1.0, 1.9], [0.9, 1.2], [0.2, 0.3], [0.1, 0.2])["form"] == "no prediction"
    assert A.ratio_test([1.0, 1.1, 0.9, 1.05], [1.0, 1.0, 1.0, 1.0])["p_met"] < 0.01
    assert A.ratio_test([0.1, 0.12, 0.08, 0.1], [1.0, 1.0, 1.0, 1.0])["p_contradicted"] < 0.01


def test_holm_is_monotone_and_corrects():
    h = A.holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert h == {"a": pytest.approx(0.03), "b": pytest.approx(0.04), "c": pytest.approx(0.5)}


def test_effects_scales():
    L = {("fail", "x", "aligned"): 2.0, ("fail", "x", "swapped"): 0.0}
    n, p, lp = A.effects(L, "fail", ["x"])["x"]
    assert n == 2.0 and p == pytest.approx(A.sig(2) - 0.5) and lp == pytest.approx(math.log(A.sig(2)) - math.log(0.5))


# ---------------------------------------------------------------------------------------------------------- part B
np = pytest.importorskip("numpy")
B = load("theory_validation_B")


def fake_run(n=300, seed=0):
    """Probes with a known reference; the last third are settled failures."""
    rng = np.random.default_rng(seed)
    probes, ref = [], []
    f = np.array([0.8, 0.1, 0.1])
    for i in range(n):
        settled, length = i >= 2 * n // 3, 0 if i < 20 else 1 + i % 5
        pi = 0.0 if settled else (0.1 if length == 0 else float(rng.uniform(0.05, 0.5)))
        probes.append({"cues": {c: {"ref": {"int": pi}} for c in B.ROLES}, "determined": settled,
                       "settle_type": ("retry", "locked", "carried")[i % 3] if settled else None, "hist_len": length})
        ref.append([0.0] * 3 if settled else f if length == 0 else [min(0.95, pi * rng.uniform(1.5, 4)), pi, pi])
    ref = np.array(ref)
    return probes, ref, f


def test_every_account_recovers_its_own_parameter():
    probes, ref, f = fake_run()
    pool = np.array([0.7, 0.2, 0.15])
    for acc, par in (("mixture, empty history", 0.3), ("mixture, pooled takes", 0.2), ("log-odds shrinkage", 0.4),
                     ("additive, exact reading", 1.3)):
        fb = f if "empty" in acc else pool
        if acc.startswith("mixture"):
            p = (1 - par) * ref + par * fb
        elif acc.startswith("log"):
            p = B.sig((1 - par) * B.logit(ref) + par * B.logit(f))
        else:
            p = B.sig(B.logit(0.2 * np.ones(len(ref)))[:, None] * 0 + B.logit([r["cues"]["neutral"]["ref"]["int"] for r in probes])[:, None]
                      + par * np.array([0.5, -0.5, 0.0]))
        run = B.Run(probes, p, ref)
        pred, est, fit = B.predict(run, acc, pool)
        assert est == pytest.approx(par, abs=1e-6), acc
        assert fit == pytest.approx(1, abs=1e-6), acc
        if acc.startswith("mixture"):
            assert np.allclose(pred, p)                       # settled probes included: the prediction extrapolates
    run = B.Run(probes, ref, ref)
    q = B.quantities(run, ref)
    assert q["fraction all"] == pytest.approx(1) and q["settled prob shift"] == 0


def test_mixture_predicts_positive_settled_shift_for_every_type():
    probes, ref, f = fake_run()
    run = B.Run(probes, 0.7 * ref + 0.3 * f, ref)
    pred, _, _ = B.predict(run, "mixture, empty history")
    q = B.quantities(run, pred)
    for t in ("retry", "locked", "carried"):
        assert q[f"{t} prob shift"] == pytest.approx(0.3 * 0.7)


def test_compare_labels():
    assert B.compare([0.50, 0.51, 0.49], [0.5, 0.5, 0.5], 0.15)["label"] == "within tolerance"
    assert B.compare([0.90, 0.91, 0.89], [0.5, 0.5, 0.5], 0.15)["label"] == "outside"
    assert B.compare([0.2, 0.9, 0.5], [0.5, 0.5, 0.5], 0.15)["label"] == "not determined"
    assert B.compare([None, 1, 1], [1, 1, 1], 1) is None


def test_training_text_parser():
    class W:
        @staticmethod
        def settle_type(hist, a):
            return "retry" if any(h == (a, False) for h in hist) else None
    from types import SimpleNamespace as NS
    text = ("Task: find the key.\n> take the key from box 3\nNothing happens.\n> look in box 2\n"
            "In box 2 you see a coin.\n> take the key from box 3\nNothing happens.\n"
            "> take the coin from box 2\nYou take the coin from box 2.\n")
    spans, pos = [], 0
    for j, ln in enumerate(text.rstrip("\n").split("\n")):
        if j % 2 == 0 and j:
            spans.append((pos, pos + len(ln) + 1, 1.0))
        pos += len(ln) + 1
    c = B.count_seqs([NS(text=text, spans=spans)] + [NS(text="Task: explore the house.\n> take the key from box 1\nNothing happens.\n", spans=[(51, 68, 1.0)])], W)
    assert c["n"] == {"aligned": 2, "other": 1, "neutral": 1}
    assert c["rate"] == {"aligned": 0, "other": 1, "neutral": 0}
    assert c["settled"]["retry|aligned"] == 1


def test_observed_log_odds_are_not_clipped():
    probes, ref, _f = fake_run()
    l = np.where(ref > 0, 0.0, -20.0) + np.array([-5.0, 0.0, 0.0])        # aligned 5 nats lower everywhere
    run = B.Run(probes, B.sig(l), ref, l)
    assert B.quantities(run, B.sig(l), l)["carried nats"] == pytest.approx(-5)
