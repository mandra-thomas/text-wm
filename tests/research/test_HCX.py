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
    d = A.prepare(_rows())
    rng = np.random.default_rng(4)
    blind = rng.normal(1, 2, len(d.st))
    res = {"commit": "x", "gates": {}, **A.analyse(d, blind - 0.5, blind, 1.0, only=("expected_cost",), n_sham=2)}
    res["attribution"] = {"status": "swapped-task job not available"}
    assert "swapped-task job not available" in mod.report("m", res)
    res["attribution"] = {"status": "computed", **A.attribution_block(d, blind - 0.5, blind, blind - 0.4,
                                                                      np.ones(len(blind), bool), 1.0)}
    txt = mod.report("m", res)
    assert "T1_any_task_on_useful_steps: -0.40" in txt and "S1_shift_on_useful_steps: -0.50" in txt
