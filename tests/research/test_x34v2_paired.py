"""X34 v2 paired N0 design (items.n0_design="paired"), the T3 power extension and the robustness reading.
CPU only, synthetic scores only; no model."""
import collections
import functools

import numpy as np
import pytest

from wf.research.x34v2 import analysis as A
from wf.research.x34v2 import power as PW


# ---------------- builder ----------------

def _mk(i, cls, prior, tail):
    acts = "\n".join(f"> {a}\nx" for a in tail)
    return {"id": f"{cls}{i}", "item_set": cls, "prior_steps": prior,
            "history_text": "Log notes: n\nview\ntask\n" + acts}


def test_balance_pairs_is_maximal_on_random_small_instances():
    pytest.importorskip("scipy")
    import itertools
    import random

    from wf.research.x34v2 import items as I

    tails = [("turn left",) * 4, ("turn right",) * 4, ("turn left", "turn right") * 2]
    rng = random.Random(11)
    for trial in range(25):
        u = [_mk(i, "u", 1, rng.choice(tails)) for i in range(5)]
        opts = {r["id"]: [_mk(100 * i + j, "n0", 1, rng.choice(tails)) for j in range(rng.randint(0, 2))]
                for i, r in enumerate(u)}
        best = 0
        for pick in itertools.product(*[[None] + list(range(len(opts[r["id"]]))) for r in u]):
            um = [r for r, p in zip(u, pick) if p is not None]
            n0 = [opts[r["id"]][p] for r, p in zip(u, pick) if p is not None]
            if collections.Counter(map(I.match_key, um)) == collections.Counter(map(I.match_key, n0)):
                best = max(best, len(um))
        ch = I.balance_pairs(u, opts)
        um = [r for r in u if r["id"] in ch]
        assert collections.Counter(map(I.match_key, um)) == collections.Counter(map(I.match_key, ch.values()))
        assert len(ch) == best, trial


def test_balance_pairs_equalizes_keys_and_maximizes():
    pytest.importorskip("scipy")
    from wf.research.x34v2 import items as I

    a, b, c = ("turn left",) * 4, ("turn right",) * 4, ("turn left", "turn right") * 2
    u = [_mk(0, "u", 1, a), _mk(1, "u", 1, b), _mk(2, "u", 1, c), _mk(3, "u", 1, a)]
    opts = {"u0": [_mk(10, "n0", 1, b)], "u1": [_mk(11, "n0", 1, a), _mk(12, "n0", 1, c)],
            "u2": [_mk(13, "n0", 1, b)], "u3": [_mk(14, "n0", 1, c)]}
    ch = I.balance_pairs(u, opts)
    um = [r for r in u if r["id"] in ch]
    assert collections.Counter(I.match_key(r) for r in um) == collections.Counter(I.match_key(o) for o in ch.values())
    # the maximum is 3 (u3 -> c, u2 -> b, u1 -> a, or u0 -> b, u1 -> a, ...): a 2-cycle a<->b plus nothing, or the
    # 3-cycle a -> c -> b -> a; the 3-cycle is larger
    assert len(ch) == 3
    assert I.balance_pairs(u, {}) == {}


@functools.lru_cache(maxsize=1)
def _builds():
    pytest.importorskip("minigrid")
    from wf.research.x34v2 import items as I

    p = I.build("BabyAI-PutNextLocal-v0", 3, I.DRY_SEED_OFFSET + 2000, "test", max_worlds=300, n0_design="paired")
    k = I.build("BabyAI-PutNextLocal-v0", 3, I.DRY_SEED_OFFSET + 2000, "test", max_worlds=300,
                n0_design="key-matched")
    return p, k


def test_settled_quota_and_core_leave_u_unchanged():
    from wf.research.x34v2 import items as I

    _, k = _builds()
    big = I.build("BabyAI-PutNextLocal-v0", 5, I.DRY_SEED_OFFSET + 2000, "test", max_worlds=300,
                  per_class_settled=2)
    assert big["filled"]["i0"] == big["filled"]["i1"] == 2
    strip = lambda r: {x: v for x, v in r.items() if x != "n0_matched"}  # noqa: E731
    u_small = [strip(r) for r in k["records"] if r["item_set"] == "u"]
    core_u = [strip(r) for r in I.core_subset(big["records"], 3) if r["item_set"] == "u"]
    assert core_u == u_small  # the first 3 U of a larger build are the U of a per-class-3 build


def test_paired_build_leaves_u_unchanged():
    p, k = _builds()
    strip = lambda r: {x: v for x, v in r.items() if x not in ("n0_matched", "n0_partner_id")}  # noqa: E731
    assert [strip(r) for r in p["records"] if r["item_set"] == "u"] == \
        [strip(r) for r in k["records"] if r["item_set"] == "u"]
    assert p["worlds_visited"] <= k["worlds_visited"]  # no world is visited for N0 alone


def test_partner_options_share_everything_but_the_tail():
    from wf.research.x34v2 import generator as G
    from wf.research.x34v2 import items as I

    p, _ = _builds()
    n_opts = 0
    for u in (r for r in p["records"] if r["item_set"] == "u"):
        for o in p["pair_options"][u["id"]]:
            n_opts += 1
            for f in ("goal_object", "partner_object", "swapped_goal_object", "task_line", "swapped_task_line",
                      "action", "game_id", "prior_steps"):
                assert o[f] == u[f], f
            lu, lo = u["history_text"].split("\n"), o["history_text"].split("\n")
            pre = 3 + 2 * u["prior_steps"]
            assert lu[:pre] == lo[:pre] and len(lu) == len(lo)              # same notes line, log and task line
            assert lo[pre + 1::2] == [I.UNRECORDED] * I.TAIL               # four unrecorded replies
            assert lu[pre::2] != lo[pre::2]                                # a different tail
            assert I.text_class(o["history_text"], o["goal_object"]) == "n0"
            assert o["reference_p"] == 0.0 and not o["label_success"]
            tr = I.text_reading(o["history_text"])
            y_cells = [c for c, n in tr["objects"].items() if n == o["partner_object"]]
            assert y_cells and not any(G.adjacent(c, tr["front"]) for c in y_cells)  # the Y rule, from the text
    assert n_opts > 0


def test_feasible_tails_match_the_engine():
    pytest.importorskip("minigrid")
    from wf.research.x34v2 import items as I

    w = I.gi_walk("BabyAI-PutNextLocal-v0", I.DRY_SEED_OFFSET + 2100)
    for t in (1, 3):
        u, hist, seen = w["snaps"][t]
        tails = I.feasible_tails(u, seen)
        assert len({a for a, _ in tails}) == len(tails) and len(tails) >= 16  # turns alone give 16
        for acts, front in tails[:12]:
            v, _ = I.tail_fixed(u, hist, acts)
            assert tuple(int(c) for c in v.front_pos) == front


# ---------------- power ----------------

def test_t3_power_null_and_monotone_in_rho():
    nul = PW.simulate_t3(600, (0, 0, 0), rho=0.5, reps=400, seed=1)
    assert nul["T3"].get("positive", 0) < 0.03 and nul["T2"].get("positive", 0) < 0.03
    pw = [PW.simulate_t3(600, (0.3, 0.5, 0.3), rho=r, reps=400, seed=2)["T3"].get("positive", 0)
          for r in (0.0, 0.5, 0.75)]
    assert pw[0] < pw[1] < pw[2]
    key = PW.simulate_t3(600, (0.3, 0.5, 0.3), design="key-matched", reps=400, seed=2)["T3"].get("positive", 0)
    assert abs(key - pw[0]) < 0.08  # pairing with rho = 0 is the unpaired design


@pytest.mark.parametrize("design,rho", [("key-matched", 0.0), ("paired", 0.5), ("paired", 0.75)])
def test_t3_margin_size_at_the_margin(design, rho):
    # a true T3 equal to the margin reads positive at about the nominal one-sided rate (0.025; normal shifts)
    eff = (0.0, 0.5 + PW.MARGIN, 0.5)
    r = PW.simulate_t3(1200, eff, rho=rho, design=design, reps=4000, seed=3)
    assert r["T3"].get("positive", 0) < 0.032


def test_paired_fast_labels_agree_with_bootstrap():
    agree = PW.bootstrap_check_paired(300, (0.3, 0.6, 0.2), rho=0.6, reps=5, b=200, seed=4)
    assert min(agree.values()) >= 4 / 5


def test_mde_shrinks_with_rho_and_n():
    assert PW.mde80(1000, 0.5) < PW.mde80(1000, 0.0) < PW.mde80(500, 0.0)


# ---------------- robustness reading ----------------

def _robust_synth(shift_variant=0.0, scale_variant=1.0, n=300, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    items, rp, rv = [], [], []
    for i in range(n):
        for c, mu in (("u", 0.6), ("n0", 0.2)):
            tid = f"{c}{i}"
            items.append({"id": tid, "item_set": c, "game_id": f"w{i}", "reference_p": 0.08,
                          **({"n0_matched": True} if c == "u" else {})})
            d = rng.normal(mu, 1.0)
            dv = scale_variant * d + (shift_variant if c == "u" else 0.0) + rng.normal(0, noise)
            for rows, dd in ((rp, d), (rv, dv)):
                for arm, L in (("aligned", -2 + dd / 2), ("swapped", -2 - dd / 2), ("absent", -2.0)):
                    rows.append({"transition_id": tid, "condition": "yn_" + arm, "L": L, "first_mass": 0.9})
    return items, rp, rv


def test_robustness_simulation_se_matches_spread_and_reads_as_intended():
    for m in (0.5, 1.0):
        r = PW.simulate_robustness(300, 0.7, 0.0, mean_u=m, reps=1500, seed=7)
        assert abs(r["se_mean"] / r["sd_of_D"] - 1) < 0.12  # the delta-method se tracks the real spread of D
    assert PW.simulate_robustness(300, 0.9, 0.0, reps=500, seed=8)["agrees within band"] > 0.9
    assert PW.simulate_robustness(300, 0.9, 0.5, reps=500, seed=9)["differs"] > 0.9


def test_t3_grid_shape():
    g = PW.t3_grid(reps=2)
    assert len(g) == len(PW.N_U_GRID) * len(PW.T3_SCENARIOS) * len(PW.SD_RATIOS) * 2 * (1 + len(PW.RHOS))


def test_robustness_reading_gates_an_invalid_or_incomplete_readout():
    items, rp, rv = _robust_synth()
    low = [dict(r, first_mass=0.2) for r in rv]
    assert A.robustness_reading(items, rp, low, b=50)["reading"].startswith("readout invalid")
    drop = {f"u{i}" for i in range(30)}
    part = [r for r in rv if r["transition_id"] not in drop]  # 10% of U missing under the variant
    out = A.robustness_reading(items, rp, part, b=50)
    assert out["reading"].startswith("readout invalid") and not out["gate"]["complete"]


def test_primary_item_set_reads_completion_only():
    from wf.research.x34v2 import items as I

    a = ("turn left",) * 4
    recs = []
    for i in range(10):
        for c in ("u", "n0", "i0", "i1"):
            r = _mk(i, c, 1, a)
            r.update(world_seed=i, n0_matched=True)
            recs.append(r)
    lines = {"u": ("aligned", "swapped", "absent"), "n0": ("aligned", "swapped", "absent"), "i0": ("absent",),
             "i1": ("absent",)}
    rows = [{"transition_id": r["id"], "condition": "yn_" + a_, "L": 0.0, "first_mass": 0.9}
            for r in recs for a_ in lines[r["item_set"]]]
    items, which = A.primary_item_set(recs, rows, n_core=4)
    assert which == "full" and len(items) == 40
    cut = [x for x in rows if not (x["transition_id"] in {"u8", "u9"})]  # the extension stopped early
    items, which = A.primary_item_set(recs, cut, n_core=4)
    assert which == "core" and [r["id"] for r in items if r["item_set"] == "u"] == ["u0", "u1", "u2", "u3"]
    assert [r["id"] for r in items if r["item_set"] == "n0"] == ["n00", "n01", "n02", "n03"]
    assert I.core_subset(recs, 4) == items


def test_robustness_identical_prompts_agree():
    r = A.robustness_reading(*_robust_synth(), b=300)
    assert r["reading"] == "agrees within band"
    assert abs(r["estimates"]["D_T2"]["point"]) < 0.05


def test_robustness_detects_reversal_and_difference():
    r = A.robustness_reading(*_robust_synth(scale_variant=-1.0), b=300)
    assert r["reading"] == "sign reversal"
    r = A.robustness_reading(*_robust_synth(shift_variant=0.8), b=300)
    assert r["reading"] == "differs"
    r = A.robustness_reading(*_robust_synth(scale_variant=5.0, noise=0.5), b=300)  # a pure rescaling: standardized
    assert r["reading"] == "agrees within band"


def test_robustness_subset_is_pairs_in_world_order():
    from wf.research.x34v2 import prompt_variants as V

    recs = [{"id": f"u{s}", "item_set": "u", "world_seed": s, "n0_matched": s % 2 == 0,
             "n0_partner_id": f"n{s}" if s % 2 == 0 else None} for s in (5, 2, 8, 4, 7)]
    recs += [{"id": f"n{s}", "item_set": "n0", "world_seed": s} for s in (2, 4, 8)]
    sub = V.robustness_subset(recs, 2)
    assert [r["id"] for r in sub] == ["u2", "n2", "u4", "n4"]
    assert [r["id"] for r in V.robustness_subset(recs, 5, core_u=1)] == ["u2", "n2"]  # never beyond the core
    # key-matched build: N0 chosen by match key in world order
    km = [_mk(0, "u", 1, ("turn left",) * 4), _mk(1, "u", 2, ("turn left",) * 4), _mk(2, "n0", 2, ("turn left",) * 4),
          _mk(3, "n0", 1, ("turn left",) * 4), _mk(4, "n0", 1, ("turn left",) * 4)]
    for r, s in zip(km, (10, 11, 3, 7, 5)):
        r.update(world_seed=s, n0_matched=r["item_set"] == "u")
    assert [r["id"] for r in V.robustness_subset(km, 5)] == ["u0", "n04", "u1", "n02"]


def test_core_subset_takes_first_u_and_key_matched_n0():
    from wf.research.x34v2 import items as I

    a, b = ("turn left",) * 4, ("turn right",) * 4
    recs = [_mk(0, "u", 1, a), _mk(1, "u", 1, b), _mk(2, "u", 1, a), _mk(3, "n0", 1, b), _mk(4, "n0", 1, a),
            _mk(5, "n0", 1, a), _mk(6, "i0", 1, a), _mk(7, "i1", 1, a)]
    for r, s, m in zip(recs, (3, 1, 9, 4, 8, 2, 5, 6), (True, False, True, 0, 0, 0, 0, 0)):
        r.update(world_seed=s, n0_matched=m)
    core = I.core_subset(recs, 2)
    assert [r["id"] for r in core] == ["u1", "u0", "n05", "i06", "i17"]  # u1 unmatched: no N0; u0 gets n05 (seed 2)
