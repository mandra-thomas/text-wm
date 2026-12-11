"""F3b tests: prompts, the readings of rules that do not read the history, the stage-2 gate, E1/E2 plumbing."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from test_f3 import HAVE_REAL, _real, planted, synth_items

from wf.research.f3 import analysis as A
from wf.research.f3 import probes as P
from wf.research.f3b import analysis as B
from wf.research.f3b import core as C


def items_(n=50, env="textworld"):
    return C.places(synth_items(n_games=n, env=env))


def rows_(items, rule, units=C.stage1_units, noise=0.5, seed=0, mass=0.9):
    """rule(t, version) -> margin for H (positive: H), plus a `letter` lean for A if it returns a pair."""
    rng = np.random.default_rng(seed)
    out = []
    for t in items:
        for u in units(t):
            m = rule(t, u[1])
            m, lean = m if isinstance(m, tuple) else (m, 0.0)
            L = (m if u[2] == "HR" else -m) + lean + rng.normal(0, noise)
            out.append({"id": t["id"], "condition": C.condition(u), "L": float(L), "mass": mass, "item_set": t["item_set"],
                        "pair_id": t["pair_id"], "game_id": t["game_id"], "item_hash": t["item_hash"]})
    return out


at_h = lambda t: 1 if t["at"] == "H" else -1  # noqa: E731
RULES = {
    "oracle": (lambda t, v: 4 * at_h(t), "can say where the agent is"),
    "oracle with a small letter lean": (lambda t, v: (4 * at_h(t), 2.0), "can say where the agent is"),
    "always answers A, but leans the right way": (lambda t, v: (1.5 * at_h(t), 6.0), "leans toward the right place, but its answer follows the letter"),
    "the action's place": (lambda t, v: 4, "answers with the action's place"),
    "the last place named in the history": (lambda t, v: 4 * at_h(t) * (-1 if v == "moved" else 1), "answers with the last place named"),
    "the place offered first": (lambda t, v: (0.0, 8.0), "near chance"),
    "the place offered last": (lambda t, v: (0.0, -8.0), "near chance"),
    "nothing": (lambda t, v: 0.0, "near chance"),
    "the action's place, only when the action is shown": (lambda t, v: 4 if v == "action" else 4 * at_h(t), "can say where the agent is"),
    "right on twins only, unsure on failures": (lambda t, v: 4 if t["at"] == "H" else 0.0, "mixed"),
}


@pytest.mark.parametrize("name", RULES)
@pytest.mark.parametrize("env", C.ENVS)
def test_rules(name, env):
    rule, want = RULES[name]
    its = items_(150, env)
    v, comp, mass = B.margins(its, rows_(its, rule))
    assert comp["complete"]
    acc = B.accuracies(its, v, 500)
    assert B.reading(acc) == want, acc
    d = B.action_label(acc["failures|plain minus action"])
    if name == "the action's place, only when the action is shown":
        assert d == "showing the action makes the answer worse"
    elif name.startswith("oracle"):
        assert d == "no change above the margin"


def test_rules_score_one_half_overall():
    """The three rules named in the design are right on exactly half of the four balanced cells."""
    its = items_(40)
    for name in ("the action's place", "the last place named in the history"):
        v, _, _ = B.margins(its, rows_(its, RULES[name][0]))
        acc = B.accuracies(its, v, 50)
        assert np.mean([acc["|".join(c)]["est"] for c in B.CELLS]) == pytest.approx(0.5, abs=0.02)


def f3_rows(its, **kw):
    r = planted(its, np.random.default_rng(1), **kw)
    for x in r:
        x.setdefault("yn_mass", 0.99)
    return r


def test_stage2_gate_and_e1_e2():
    its = items_(60)
    f3 = f3_rows(its, direct=30.0, loc_random=True)  # F3's own location readout is useless, as in F3
    ok = rows_(its, RULES["oracle"][0])
    assert B.stage2_gate(its, ok, f3)[0]
    assert not B.stage2_gate(its, rows_(its, RULES["the action's place"][0]), f3)[0]
    assert not B.stage2_gate(its, rows_(its, RULES["always answers A, but leans the right way"][0]), f3)[0]
    assert not B.stage2_gate(its, rows_(its, RULES["the last place named in the history"][0]), f3)[0]
    assert not B.stage2_gate(its, ok, f3_rows(its, direct=30.0, neg_random=True))[0]  # F3's success gate
    assert not B.stage2_gate(its, rows_(its, RULES["oracle"][0], mass=0.2), f3)[0]
    assert not B.stage2_gate(its, ok[:-1], f3)[0]
    both = ok + rows_(its, RULES["oracle"][0], C.stage2_units, seed=3)
    c = B.e1_e2(its, both, f3, 500)
    A.read_out({"x": c})
    assert c["status"] == "assessable" and c["readings"]["E1"] == "beyond belief", c
    # the merged location readout is the choice's, in F3's sign: positive means the agent is where the action needs it
    merged = B.f3_rows_with_new_location(its, both, f3)
    cell = A.Cell(its, {(r["id"], r["condition"]): r["L"] for r in merged})
    assert (cell.v("absent", "loc")[cell.tw] > 2).all() and (cell.v("absent", "loc")[cell.mf] < -2).all()
    keep = [r for r in f3 if r["probe"] != "loc"]
    assert [r for r in merged if r["probe"] != "loc"] == keep


def test_belief_that_moves_is_read_as_such():
    """If the choice answer and the prediction move together with the task line, E1 must not read beyond belief."""
    its = items_(60)
    f3 = f3_rows(its, gap=24.0, kappa=0.8, belief=6.0)
    rng = np.random.default_rng(0)
    s = {}
    for r in f3:
        if r["probe"] == "succ":
            s.setdefault((r["id"], r["line"]), {})[r["pol"]] = r["L"]
    rows = []
    for t in its:
        for ln, ver, o in C.stage1_units(t) + C.stage2_units(t):
            x = s[(t["id"], ln)]
            m = 0.5 * (x["pos"] - x["neg"]) / 0.8
            rows.append({"id": t["id"], "condition": f"{ln}|{ver}|{o}", "L": (m if o == "HR" else -m) + rng.normal(0, 0.3),
                         "mass": 0.9, "item_set": t["item_set"], "pair_id": t["pair_id"], "game_id": t["game_id"],
                         "item_hash": t["item_hash"]})
    c = B.e1_e2(its, rows, f3, 500)
    A.read_out({"x": c})
    assert c["readings"]["E1"] == "belief-consistent"


def test_run_and_report(tmp_path):
    sets = {e: items_(40, e) for e in C.ENVS}
    from wf.research.f3.score import spec_for

    for arm in A.ARMS:
        for e in C.ENVS:
            for sub, rows in (("f3", f3_rows(sets[e], direct=30.0)), ("f3b", rows_(sets[e], RULES["oracle"][0]) + rows_(
                    sets[e], RULES["oracle"][0], C.stage2_units))):
                d = tmp_path / sub / "runs" / e / arm
                d.mkdir(parents=True)
                (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (d / "run_meta.json").write_text(json.dumps({"commit": "c" if arm != "olmo" else "z", "clean": True, "limit": 0,
                                                         "gpu": "NVIDIA L40S", "revision": spec_for(arm).revision}))
    m = B.run(sets, tmp_path / "f3", tmp_path / "f3b", ["c"], 2000)
    st = {k: c.get("reading", c["status"]) for k, c in m["cells"].items()}
    assert st["qwen_block|textworld"] == "can say where the agent is"
    assert st["olmo|alfworld"].startswith("excluded: run metadata")
    assert set(m["e1_e2"]) == {f"{a}|{e}" for a in ("qwen_block", "qwen_plain") for e in C.ENVS}
    assert set(m["e1_e2_reading"]) == set(m["e1_e2"]) and m["e1_e2_reading"]["qwen_block|textworld"].startswith("distortion")
    d, x = "distortion account supported", "belief-mediated"
    assert B.combined(d, d) == d and B.combined(x, None) == x and B.combined(None, None) == "not read"
    assert B.combined(d, None).startswith("not supported") and B.combined(d, x).startswith("not supported")
    md = B.write_report(m)
    assert "beyond belief" in md and "excluded" in md


@pytest.mark.skipif(not HAVE_REAL, reason="X2 item files not available")
@pytest.mark.parametrize("env", C.ENVS)
def test_prompts_on_real_items(env):
    from wf.research import x1

    its = C.places(_real(env))
    assert len(its) == {"textworld": 662, "alfworld": 654}[env]
    spec = x1.chat_models()["qwen3-8b"]
    for t in its:
        h = t["history_text"]
        for place in (t["H"], t["R"]):
            assert re.search(rf"(?<!\w){re.escape(place)}(?!\w)", h)
        assert t["action"] not in h
        base = P.base_messages(spec, t, "absent")
        for ver in C.VERSIONS:
            for o in C.ORDERS:
                m = C.messages(spec, t, "absent", ver, o)
                c = m[-1]["content"]
                assert m[:-1] == base[:-1] and (f"Action: {t['action']}" in c) == (ver == "action")
                step = f"\n> examine {C.other_place(t)}\n{C.REPLY[env]}"
                assert c.count(step) == h.count(step) + (ver == "moved")
                if ver == "moved":
                    assert f"{step}\n\nQuestion:" in c
                a, b = (t["H"], t["R"]) if o == "HR" else (t["R"], t["H"])
                assert c.endswith(f"A. the {a}\nB. the {b}\nAnswer with A or B.\nAnswer:")
        # the truth, from the text: the last arrival names the place the agent is at
        if env == "alfworld":
            last = [x for x in t["prefix_actions"] if x.startswith("go to ")][-1][6:]
            assert last == t[t["at"]]
        else:
            from wf.research.x2 import facts as F

            f = F.history_facts(h)
            here = f.rooms_seen[f.room]
            assert t[t["at"]] in here and C.other_place(t) not in here
        assert "action" not in C.question(t, "HR")


def test_worst_case_fits_the_cap():
    root = Path(__file__).resolve().parents[1] / "pace" / "research"
    gpu, chain = (root / "F3b_gpu.sbatch").read_text(), (root / "F3b_submit.sh").read_text()
    h, m = re.search(r"#SBATCH --time=(\d):(\d\d):00", gpu).groups()
    assert int(h) * 60 + int(m) <= 60 and chain.count("sbatch --parsable") == 2 and "afterany" in chain
    assert all(arm in gpu for arm in A.ARMS)


def test_plain_answer_ids():
    from types import SimpleNamespace

    from wf.research.f3b import score as S

    tok = lambda m: (lambda text, add_special_tokens=False: SimpleNamespace(input_ids=m[text]))  # noqa: E731
    assert S.answer_ids(tok({" A": [5], " B": [6]})) == (5, 6)
    for bad in ({" A": [5], " B": [5]}, {" A": [5, 1], " B": [6]}):
        with pytest.raises(SystemExit):
            S.answer_ids(tok(bad))
