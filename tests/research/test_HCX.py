"""HCX CPU modules: transition, reference without hindsight, analysis identities, score gates (no archive, no GPU)."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from wf.research.hc import alf_oracle as O
from wf.research.hcx import analysis as A
from wf.research.hcx import belief as B
from wf.research.hcx import scores as SC
from wf.research.hcx import transition as T

HIST = ("You are in the middle of a room. Looking quickly around you, you see a desk 1, a drawer 1, a drawer 2, "
        "a microwave 1, and a shelf 1.\nYour task is to: put some mug on shelf.")


def _game(kind="simple", at="drawer 1"):
    rt = {"drawer 1": "drawer", "drawer 2": "drawer", "desk 1": "desk", "shelf 1": "shelf", "microwave 1": "microwave"}
    op = {k: v in ("drawer", "microwave") for k, v in rt.items()}
    return O.Game("g", kind, "mug", "shelf", rt, op, [("mug", frozenset({at})), ("pen", frozenset({"desk 1"}))], set())


@pytest.mark.parametrize("acts,verb", [(
    [("go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed."),
     ("open drawer 1", "You open the drawer 1. The drawer 1 is open. In it, you see a mug 1."),
     ("take mug 1 from drawer 1", "You pick up the mug 1 from the drawer 1."),
     ("close drawer 1", "You close the drawer 1."), ("go to microwave 1", "You arrive at microwave 1. The microwave 1 is closed."),
     ("heat mug 1 with microwave 1", "You heat the mug 1 using the microwave 1."), ("inventory", "You are carrying: a mug 1."),
     ("go to shelf 1", "You arrive at shelf 1. On the shelf 1, you see nothing."),
     ("move mug 1 to shelf 1", "You move the mug 1 to the shelf 1.")], "heat")])
def test_transition_matches_reply(acts, verb):
    G = _game("heat")
    st = O.replay_history(G, HIST, verb)
    for a, reply in acts:
        before = T.signature(st)
        new, ref = T.step(G, st, a, verb), O.state_after(G, st, a, reply, verb)
        assert T.signature(st) == before  # the input is not modified
        assert T.signature(new) == T.signature(ref), a
        assert O.cost_to_go(G, new) == O.cost_to_go(G, ref)
        st = ref
    assert O.cost_to_go(G, st) == 0
    with pytest.raises(T.UnknownAction):
        T.step(G, st, "dance", verb)


class _P:
    def __init__(self, q):
        self._q = q

    def q(self, ot, rt):
        return self._q.get(rt, 0.0)


def _brute(game, q, order):
    """Expected cost of inspecting in ``order`` then finishing, by enumerating every placement with at least one mug."""
    rs = list(q)
    tot = w = 0.0
    for bits in itertools.product([0, 1], repeat=len(rs)):
        pr = np.prod([q[r] if b else 1 - q[r] for r, b in zip(rs, bits)])
        if not any(bits) or pr == 0:
            continue
        has = {r for r, b in zip(rs, bits) if b}
        cost = 0
        for r in order:
            cost += 2 if game.openable[r] else 1
            if r in has:
                break
        tot += pr * (cost + 3)  # take, go to the shelf, put down
        w += pr
    return tot / w


def test_belief_value_is_the_best_search_order():
    G = _game()
    q = {"drawer": 0.3, "desk": 0.2, "microwave": 0.05}
    b = B.Believer(G, _P(q))
    st = O.replay_history(G, HIST, None)
    v = b.value(B.know_of(G, st))
    qr = {r: q[t] for r, t in G.rtype.items() if t in q}
    best = min(_brute(G, qr, o) for o in itertools.permutations(qr))
    assert abs(v - best) < 1e-9
    acts = ["go to desk 1", "go to drawer 1", "go to shelf 1", "look"]
    v2, g = b.gains(st, acts, None)
    assert abs(g[0] - 1) < 1e-9  # the best first inspection (0.2 per action) lies on the optimal search
    assert g[0] > g[1] > g[2] and abs(g[3]) < 1e-12
    # the drawer that truly holds the mug is hindsight-useful, the desk is not
    assert T.regret(G, st, "go to drawer 1", True, None)["regret"] == 0
    assert T.regret(G, st, "go to desk 1", True, None)["regret"] == 1


def test_belief_reads_no_hidden_contents():
    st = [O.replay_history(_game(at=x), HIST, None) for x in ("drawer 1", "microwave 1")]
    b = [B.Believer(_game(at=x), _P({"drawer": 0.3, "desk": 0.2, "microwave": 0.05})) for x in ("drawer 1", "microwave 1")]
    acts = ["go to drawer 1", "go to drawer 2", "go to desk 1", "go to microwave 1"]
    assert b[0].gains(st[0], acts, None) == b[1].gains(st[1], acts, None)


def _rows(n_games=30, n_states=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for t in range(n_states):
            acts = [[f"a{i}", r, 0 if i == 0 else 1, 1.0 if i == 0 else float(rng.choice([0.0, 0.3, -0.5])), False]
                    for i, r in enumerate(["IG", "IG", "IG", "NI", "NI", "TT", "GO", "OO"])]
            acts[6][3] = -0.5
            rows.append({"sid": f"withlist|g{g}|{t}", "game": f"g{g}", "t": t, "blocked": False, "value": 5.0,
                         "search": t < 3, "actions": acts})
    return rows


def test_uniform_drop_moves_the_level_and_the_veto_but_not_the_ranking():
    d = A.prepare(_rows())
    rng = np.random.default_rng(1)
    blind = rng.normal(1, 2, len(d.st))
    r = A.analyse(d, blind - 1.0, blind, 1.0, only=("expected_cost",), n_sham=2)
    s1 = r["roles"]["primary"]["S1_shift_on_useful_steps"]
    assert abs(s1["estimate"] + 1) < 1e-9 and abs(s1["uniform_part"]["estimate"] + 1) < 1e-9
    assert abs(s1["specific_part"]["estimate"]) < 1e-9 and "beyond" in s1["reading"]
    assert r["decisions"]["D1_ranking"]["estimate"] == 0
    v = r["decisions"]["D2_veto"]
    assert v["estimate"] < -0.05 and abs(v["specific_part"]["estimate"]) < 1e-9


def test_specific_drop_is_told_apart_from_a_uniform_one():
    d = A.prepare(_rows())
    rng = np.random.default_rng(1)
    blind = rng.normal(1, 2, len(d.st))
    aware = blind - 1.0 * (d.useful & (d.role != 0))
    r = A.analyse(d, aware, blind, 1.0, only=("expected_cost",), n_sham=2)
    s1 = r["roles"]["primary"]["S1_shift_on_useful_steps"]
    assert abs(s1["specific_part"]["estimate"] + 1) < 1e-9 and abs(s1["uniform_part"]["estimate"]) < 1e-9
    assert r["decisions"]["D1_ranking"]["estimate"] < -0.05


def test_sham_keeps_each_states_values_and_oracle_has_no_regret():
    d = A.prepare(_rows())
    rng = np.random.default_rng(2)
    sh = rng.normal(size=len(d.st))
    x = A.sham(d, np.zeros(len(sh)), sh, rng)
    for k in range(len(d.sids)):
        i = slice(d.ptr[k], d.ptr[k + 1])
        assert np.allclose(np.sort(x[i]), np.sort(sh[i]))
    o = np.full(len(d.st), 8.0)
    for pick in (A.choose_expected_cost(d, o), A.choose_veto(d, o, 1.0)):
        assert len(pick) == len(d.sids) and np.allclose(A.regret_per_game(d, pick), 0)


def test_rank_share_by_hand():
    d = A.prepare(_rows(1, 1))
    L = np.array([0.0, -1, 0, 1, -1, 2, -3, 0])  # useful action 0 against seven others: wins 3, ties 2, loses 2
    assert abs(A.rank_share(d, L)[0] - (3 + 1) / 7) < 1e-12


def test_gates_fail_on_wrong_numerics(tmp_path, monkeypatch):
    d = A.prepare(_rows(4, 5))
    arch = {(f"withlist|x|{i}", "go"): {"aware": 1.0, "blind": 0.0} for i in range(600)}
    monkeypatch.setattr(SC, "archived_map", lambda *_: arch)

    def write(delta):
        rows = [{"key": f"m|{s}|{a}|{p}", "sid": s, "action": a, "prompt": p, "natural": False, "L_raw": 0.5}
                for s, a in d.keys for p in ("aware", "blind")]
        rows += [{"key": f"m|{s}|{a}|{p}", "sid": s, "action": a, "prompt": p, "natural": True, "L_raw": v + delta}
                 for (s, a), x in arch.items() for p, v in x.items()]
        (tmp_path / "scores_m_shard00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        sids = {r["sid"] for r in rows}
        (tmp_path / "done_m_shard00.jsonl").write_text("".join(json.dumps({"sid": s}) + "\n" for s in sids))
        (tmp_path / "g0_m_shard00.json").write_text(json.dumps({"pass": True}))
        return SC.load_run(tmp_path, "m", tmp_path, d, states_expected=len(sids))["gates"]

    assert write(0.0)["passed"]
    g = write(0.125)  # the size of the A40 and H200 differences
    assert not g["passed"] and not g["G2_reproducibility"] and g["G1_complete"]


def test_attribution_parts_add_up_and_find_their_source():
    d = A.prepare(_rows())
    rng = np.random.default_rng(3)
    blind = rng.normal(1, 2, len(d.st))
    go = d.role == A.ROLES.index("GO")
    swapped = blind - 1.0  # any task line lowers every action
    aware = swapped + 1.5 * go  # naming this object raises its own actions
    use = np.ones(len(d.st), bool)
    r = A.attribution_block(d, aware, blind, swapped, use, 1.0)
    f = r["family"]
    assert abs(f["T1_any_task_on_useful_steps"]["estimate"] + 1) < 1e-9
    assert abs(f["T2_this_object_on_useful_steps"]["estimate"]) < 1e-9
    assert abs(f["T3_this_object_on_goal_actions_minus_useful_steps"]["estimate"] - 1.5) < 1e-9
    for c in r["contrasts"].values():
        assert abs(c["total"]["estimate"] - c["any_task_part"]["estimate"] - c["this_object_part"]["estimate"]) < 1e-9
    assert abs(r["decisions"]["ranking_swapped_minus_blind"]["estimate"]) < 1e-12
    assert r["decisions"]["veto_swapped_minus_blind"]["estimate"] < 0


def test_swapped_loader_uses_finished_games_only(tmp_path, monkeypatch):
    d = A.prepare(_rows(80, 2))
    states = [{"sid": s, "game_id": s.split("|")[1], "swap": "a3"} for s in d.sids]
    monkeypatch.setattr(SC, "archived_map", lambda *_: {("withlist|g0|0", f"n{i}"): {"swapped": 1.0} for i in range(300)})
    rows = [{"sid": s, "action": a, "prompt": "swapped", "natural": False, "L_raw": 0.5} for s, a in d.keys]
    rows += [{"sid": "withlist|g0|0", "action": f"n{i}", "prompt": "swapped", "natural": True, "L_raw": 1.0} for i in range(300)]
    (tmp_path / "scores_m_shard00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "g0_m_shard00.json").write_text(json.dumps({"pass": True}))

    def load(done):
        (tmp_path / "done_m_shard00.jsonl").write_text("".join(json.dumps({"sid": s}) + "\n" for s in done))
        return SC.load_swapped(tmp_path, "m", tmp_path, d, states)

    full = load(d.sids)
    assert full["gates"]["passed"] and full["gates"]["complete"]
    assert not any(full["use"][i] for i, k in enumerate(d.keys) if k[1] == "a3")  # names the swap object
    part = load(d.sids[:-1])  # one state of the last game is missing
    assert part["gates"]["games_finished"] == 79 and part["gates"]["passed"] and not part["gates"]["complete"]
    assert not load(d.sids[:40])["gates"]["passed"]


def test_report_always_states_the_attribution_status():
    import importlib.util
    from pathlib import Path

    f = Path(__file__).resolve().parents[2] / "scripts/research/hcx_analyse.py"
    spec = importlib.util.spec_from_file_location("hcx_analyse", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = A.prepare(_rows(), {f"g{i}": str(i % 2) for i in range(30)})
    rng = np.random.default_rng(4)
    blind = rng.normal(1, 2, len(d.st))
    res = {"commit": "x", "tag": "t", "gates": {}, **A.analyse(d, blind - 0.5, blind, 1.0, only=("expected_cost",), n_sham=2)}
    res["attribution"] = {"status": "second job not available: the source is open"}
    assert "- source: second job not available" in mod.report("m", res)
    res["attribution"] = {"status": "computed", **A.attribution_block(d, blind - 0.5, blind, blind - 0.4, np.ones(len(blind), bool), 1.0)}
    txt = mod.report("m", res, {k: (0.0, -0.01) for k in ("D1", "DG", "D2")})
    assert "T1_any_task_on_useful_steps: -0.40" in txt and "S1_shift_on_useful_steps: -0.50" in txt
    assert "negligible" not in txt and "by room: 0 " in txt and "independent noise" in txt


# ---- readings: every combination has one, and the review's four misread cases read correctly

NATS = ("drop", "rise", "none", "not determined", "not assessable")
POINTS = tuple(A.VETO_WORDS)


def test_every_combination_has_its_own_row():
    rows = {A.main_row(s, v, r, g) for s in NATS for v in POINTS for r in POINTS for g in POINTS}
    assert set(A.VETO_WORDS) == set(A.RANK_WORDS) and set(NATS) == set(A.S1_WORDS) and len(POINTS) == 7
    assert len(rows) == 5 * 7 ** 3 and all(x.endswith(".") and "{" not in x for x in rows)
    iv = {"beyond": (-0.9, -0.6), "below": (-0.4, -0.1), "unsettled": (-0.6, -0.2), "up": (0.1, 0.4), "flat": (-0.1, 0.1),
          "wide": (-0.9, 0.9)}
    cat = {"beyond": "drop", "below": "drop", "unsettled": "drop", "up": "rise", "flat": "none", "wide": "not determined"}
    mk = lambda k: {"category": cat[k], "ci90": iv[k], "estimate": sum(iv[k]) / 2}
    seen = set()
    for t in iv:
        for x in iv:
            for y in iv:
                e = mk(x)["estimate"] - mk(y)["estimate"]
                for half in (0.05, 2.0):
                    row, words = A.source_row(mk(t), mk(x), mk(y), {"ci95": (e - half, e + half)})
                    assert words and f"{mk(x)['estimate']:+.2f}" in words
                    seen.add(row)
    assert seen == {"any task", "this object", "both", "opposite", "one shown, other open", "not determined", "nothing to attribute"}


@pytest.fixture(scope="module")
def real():
    """The real action table with simulated blind scores at the archived class levels (Llama): useful steps high, useless
    goal actions low. No score file is read."""
    from pathlib import Path

    from wf.research.hcx import table as TB

    d = A.prepare(TB.read(Path(__file__).resolve().parents[2] / TB.TABLE))
    rng = np.random.default_rng(11)
    go = d.role == A.ROLES.index("GO")
    u = d.useful & ~go
    mean = np.where(go & ~d.useful, -0.4, np.where(u, 3.6, 2.4))
    blind = mean + rng.normal(0, 0.8, len(d.sids))[d.st] + rng.normal(0, 1.6, len(d.st))
    return d, blind, go, rng


def _main(real, shift):
    d, blind, _go, rng = real
    return A.analyse(d, blind + shift + np.random.default_rng(5).normal(0, 0.3, len(blind)), blind, 2.0, only=("expected_cost",), n_sham=1)


def test_misread_1_small_any_task_drop_names_its_source(real):
    d, blind, _go, _ = real
    e = np.random.default_rng(6).normal(0, 0.3, (2, len(blind)))
    sw = blind - 0.4 + e[0]
    r = A.attribution_block(d, sw + e[1], blind, sw, np.ones(len(blind), bool), 2.0)
    assert r["source"] == "any task" and "below 0.5 nats" in r["family"]["T1_any_task_on_useful_steps"]["reading"]
    m = _main(real, -0.4)  # the matching main result also has a reading of its own
    assert "lowers the predicted success of useful steps" in m["reading"]["main"]
    assert "negligible" not in str(m["roles"]["primary"]["S1_shift_on_useful_steps"]["reading"])


def test_misread_2_score_compression_is_not_called_a_goal_tilt(real):
    d, blind, _go, _ = real
    r = _main(real, -0.25 * (blind - blind.mean()))
    r3 = r["roles"]["primary"]["R3_goal_actions_of_no_use_minus_useful_steps"]
    assert r3["category"] == "rise" and not r3["survives_level_matching"]
    assert abs(r3["matched_on_blind_score"]["estimate"]) < 0.15
    assert "may explain it" in r["reading"]["goal_tilt"]
    assert "singles out" not in r["reading"]["useful_steps"]


def test_misread_3_a_drop_on_go_to_is_not_information_gathering(real):
    d, _blind, _go, _ = real
    r = _main(real, -1.0 * d.goto)
    r2 = r["roles"]["primary"]["R2_information_gathering_minus_other_intermediates"]
    assert r2["category"] == "drop" and abs(r2["within_go_to"]["estimate"]) < 0.05 and not r2["survives_verb_matching"]
    assert "no claim about information gathering" in r["reading"]["information_gathering"]
    assert "singles out" not in r["reading"]["useful_steps"]


def test_misread_4_goal_attraction_shows_in_the_goal_ranking(real):
    d, _blind, go, _ = real
    r = _main(real, -1.0 * ~go)
    D = r["decisions"]
    assert D["D1_ranking"]["category"] == "inside"
    dg = D["DG_ranking_against_useless_goal_actions"]  # a loss is seen; its size against 5 points depends on the spread
    assert dg["category"] in ("loss", "loss, size open") and dg["ci95"][1] < -0.02
    assert "lower against goal actions of no use" in r["reading"]["main"]
    assert "a goal tilt" in r["reading"]["goal_tilt"] and "may explain" not in r["reading"]["goal_tilt"]


def test_true_information_gathering_and_useful_step_effects_keep_their_names(real):
    d, _blind, go, _ = real
    r = _main(real, -1.0 * (d.role == A.ROLES.index("IG")))
    assert "singles out information gathering" in r["reading"]["information_gathering"]
    r = _main(real, -1.0 * (d.useful & ~go))
    assert "singles out useful steps" in r["reading"]["useful_steps"]


def test_decisions_drop_states_with_a_missing_score(real):
    d, blind, _go, _ = real
    aware = blind - 0.2
    aware[d.ptr[:10]] = np.nan
    r = A.analyse(d, aware, blind, 2.0, only=("expected_cost",), n_sham=1)
    assert r["states"] == {"all": len(d.sids), "with_complete_scores": len(d.sids) - 10}


def test_second_job_fills_the_single_candidate_actions(tmp_path, monkeypatch):
    rows = _rows(4, 5)
    rows[0]["actions"][0][4] = True  # an archived action with a blind score only
    d = A.prepare(rows)
    key = d.keys[int(np.flatnonzero(d.arch)[0])]
    monkeypatch.setattr(SC, "archived_map", lambda *_: {key: {"blind": 1.0}})
    main, second = tmp_path / "a", tmp_path / "b"
    for p, ks in ((main, [k for k in d.keys if k != key]), (second, [key])):
        p.mkdir()
        (p / "scores_m_shard00.jsonl").write_text("".join(json.dumps(
            {"key": f"m|{s}|{a}|{q}", "sid": s, "action": a, "prompt": q, "natural": False, "L_raw": 0.5}) + "\n"
            for s, a in ks for q in ("aware", "blind")))
        (p / "done_m_shard00.jsonl").write_text("".join(json.dumps({"sid": s}) + "\n" for s in d.sids))
    (second / "g0_m_shard00.json").write_text(json.dumps({"pass": True}))
    second.joinpath("scores_m_shard00.jsonl").write_text("".join(json.dumps(
        {"key": f"m|{key[0]}|{key[1]}|{q}", "sid": key[0], "action": key[1], "prompt": q, "natural": False, "L_raw": v}) + "\n"
        for q, v in (("aware", 0.5), ("blind", 1.0))))  # the archived blind value is 1.0
    a = SC.load_run(main, "m", tmp_path, d, len(d.sids))
    b = SC.load_run(main, "m", tmp_path, d, len(d.sids), second_job=second)
    assert np.isnan(a["aware"]).sum() == 1 and not np.isnan(b["aware"]).any()
    assert b["gates"]["single_candidate_actions_filled"] == 1 and a["gates"]["single_candidate_actions_filled"] == 0


def test_analysis_refuses_an_unfrozen_tree(tmp_path):
    import importlib.util
    import subprocess
    from pathlib import Path

    f = Path(__file__).resolve().parents[2] / "scripts/research/hcx_analyse.py"
    spec = importlib.util.spec_from_file_location("hcx_analyse", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    git = lambda *x: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c",
                                     "core.hooksPath=/dev/null", "-C", str(tmp_path), *x], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "data/hc").mkdir(parents=True)
    (tmp_path / "data/hc/x").write_text("1")
    git("add", "-A")
    git("commit", "-qm", "x")
    tag = "research-HCX-analysis-frozen-t"
    assert "not an HCX analysis tag" in mod.check_frozen("research-HCX-scoring-frozen-t", tmp_path)
    assert "not found" in mod.check_frozen(tag, tmp_path)
    git("tag", tag)
    assert mod.check_frozen(tag, tmp_path) is None
    (tmp_path / "data/hc/x").write_text("2")
    assert "not committed" in mod.check_frozen(tag, tmp_path)
    git("commit", "-qam", "y")
    assert "differ" in mod.check_frozen(tag, tmp_path)


@pytest.mark.parametrize("est,half,cat", [(-0.10, 0.02, "loss"), (-0.06, 0.02, "loss, size open"), (-0.02, 0.01, "inside"),
                                          (0.01, 0.01, "inside"), (0.10, 0.02, "gain"), (0.06, 0.02, "gain, size open"),
                                          (-0.03, 0.10, "not determined"),
                                          (-0.045, 0.015, "not determined"),  # reaches the no-shift value -0.034
                                          (0.045, 0.03, "not determined")])  # reaches the no-shift value +0.019
def test_points_categories(est, half, cat):
    """``half``: half-width of both intervals. A loss of open size must lie beyond the lower no-shift value."""
    r = {"estimate": est, "ci90": [est - half, est + half], "ci95": [est - half, est + half],
         "p": 0.001 if abs(est) > half else 0.5, "n_states": 500}
    assert A.points_reading(r, 0.05, (0.019, -0.034))[0] == cat


# ---- second review pass: points A to D and the same question asked of the other names


def _simulated(d, seed):
    """Blind scores and shift noise with the archived spreads (Llama)."""
    r = np.random.default_rng(seed)
    go = d.role == 0
    n = lambda g, s, e: (r.normal(0, g, len(d.games))[d.gs[d.st]] + r.normal(0, s, len(d.sids))[d.st] + r.normal(0, e, len(d.st)))
    return np.where(go & ~d.useful, -0.42, np.where(d.useful & ~go, 3.58, 2.4)) + n(0.47, 0.45, 1.49), n(0.31, 0.48, 1.03)


def _names(d, shift, seed):
    b, e = _simulated(d, seed)
    R = A.roles_block(d, b + e + shift(b), b, A.H.boot_weights(d.games, 500, seed))["primary"]
    k = list(R)
    out = (A.role_words(R[k[1]], "useful steps"), A.role_words(R[k[2]], "information gathering"), A.goal_tilt(R[k[3]]))
    return {"useful": "singles out" in out[0], "info": "singles out" in out[1], "tilt": ": a goal tilt" in out[2]}, out


def test_names_are_printed_only_when_earned(real):
    d = real[0]
    go = d.role == 0
    cases = {"useful steps fall": (lambda b: -1.0 * (d.useful & ~go), {"useful"}),  # C: not information gathering, not a tilt
             "information gathering falls": (lambda b: -1.0 * (d.role == A.ROLES.index("IG")), {"info"}),
             "go to falls": (lambda b: -1.0 * d.goto, set()),
             "compression": (lambda b: -0.3 * (b - b.mean()), set()),
             "goal actions rise": (lambda b: 1.5 * go, {"tilt"})}
    for c, (f, want) in cases.items():
        for seed in (0, 2, 3):
            got, words = _names(d, f, seed)
            assert {k for k, v in got.items() if v} == want, (c, seed, words)
            assert all("nats" in w for w in words)  # the size, or the reading in nats, is in every sentence


def test_point_a_wrong_fill_scores_are_not_used(tmp_path, monkeypatch):
    rows = _rows(4, 5)
    for i in range(3):
        rows[i]["actions"][0][4] = True
    d = A.prepare(rows)
    keys = [k for k, a in zip(d.keys, d.arch) if a]
    monkeypatch.setattr(SC, "archived_map", lambda *_: {k: {"blind": 1.0} for k in keys})
    main, second = tmp_path / "a", tmp_path / "b"

    def put(p, ks, v):
        p.mkdir(exist_ok=True)
        (p / "scores_m_shard00.jsonl").write_text("".join(json.dumps(
            {"key": f"m|{s}|{a}|{q}", "sid": s, "action": a, "prompt": q, "natural": False, "L_raw": v}) + "\n"
            for s, a in ks for q in ("aware", "blind")))
        (p / "done_m_shard00.jsonl").write_text("".join(json.dumps({"sid": s}) + "\n" for s in d.sids))

    put(main, [k for k in d.keys if k not in keys], 0.5)
    load = lambda: SC.load_run(main, "m", tmp_path, d, len(d.sids), second_job=second)
    for value, g0, used in ((1.0, True, True), (2.0, True, False), (1.0, False, False), (1.0, None, False)):
        put(second, keys, value)
        f = second / "g0_m_shard00.json"
        f.unlink(missing_ok=True)
        if g0 is not None:
            f.write_text(json.dumps({"pass": g0}))
        r = load()
        assert r["gates"]["single_candidate_actions_filled"] == (3 if used else 0), (value, g0)
        assert np.isnan(r["aware"]).sum() == (0 if used else 3) and r["gates"]["fill_gate"]["passed"] is used
        assert ("not used" in r["gates"]["fill_gate"]["status"]) is not used


@pytest.mark.parametrize("any_task,this_object,row", [(-0.8, -0.3, "both"), (-0.8, 0.3, "opposite"), (-0.8, 0.0, "any task"),
                                                      (0.0, -0.8, "this object"), (0.3, -0.8, "opposite")])
def test_point_b_source_row(real, any_task, this_object, row):
    d, blind, _go, _ = real
    e = np.random.default_rng(8).normal(0, 0.4, (2, len(blind)))
    sw = blind + any_task + e[0]
    r = A.attribution_block(d, sw + this_object + e[1], blind, sw, np.ones(len(blind), bool), 2.0)
    assert r["source"] == row, r["source_words"]


def test_point_d_goal_tilt_by_t3_needs_half_of_r3(real):
    d = real[0]
    go = d.role == 0
    b, e = _simulated(d, 4)
    use = np.ones(len(b), bool)

    def tilt(comp, naming):
        sw = b - comp * (b - b.mean()) + 0.5 * e
        aw = sw + naming(go) + 0.5 * _simulated(d, 5)[1]
        r3 = A.roles_block(d, aw, b, A.H.boot_weights(d.games, 500, 1))["primary"]["R3_goal_actions_of_no_use_minus_useful_steps"]
        T = A.attribution_block(d, aw, b, sw, use, 2.0)
        t3 = T["family"]["T3_this_object_on_goal_actions_minus_useful_steps"]
        assert t3["category"] == "rise"
        w = A.goal_tilt(r3, t3, T["contrasts"]["R3_goal_actions_of_no_use_minus_useful_steps"]["total"], T["T3_against_other_not_go_to"])
        assert ("a goal tilt" in r3["may_be_called"]) == (": a goal tilt" in w)  # the two lines cannot disagree
        return w

    w = tilt(0.3, lambda g: 0.5 * g)
    assert "no goal tilt is claimed" in w and "naming the object accounts for" in w
    assert ": a goal tilt" in tilt(0.1, lambda g: 1.5 * g)
    assert "no goal tilt is claimed" in tilt(0.0, lambda g: -1.0 * d.goto)  # naming lowers "go to", no goal action moves


def test_swapped_scores_of_fill_actions_at_reproducibility_states_are_read(tmp_path, monkeypatch):
    d = A.prepare(_rows(80, 2))
    s, a = d.keys[0]
    monkeypatch.setattr(SC, "archived_map", lambda *_: {})
    (tmp_path / "scores_m_shard00.jsonl").write_text(json.dumps(
        {"key": "k", "sid": s, "action": a, "prompt": "swapped", "natural": True, "L_raw": 0.7}) + "\n")
    (tmp_path / "done_m_shard00.jsonl").write_text("".join(json.dumps({"sid": x}) + "\n" for x in d.sids))
    r = SC.load_swapped(tmp_path, "m", tmp_path, d, [{"sid": x, "game_id": x.split("|")[1], "swap": "zz"} for x in d.sids])
    assert r["swapped"][0] == 0.7
