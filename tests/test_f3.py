"""F3 tests (notes/research/F3_belief_design.md, section 9): prompts, ground truth, the analysis on planted effects
(every reading branch), completeness, the gate and resume. Tests that need X2's real item files run when
F3_X2_ITEMS_DIR points at a folder holding items_x2_textworld.jsonl and items_x2_alfworld.jsonl."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from wf.research.f3 import analysis as A
from wf.research.f3 import probes as P

X2_DIR = Path(os.environ.get("F3_X2_ITEMS_DIR", "/nonexistent"))
HAVE_REAL = (X2_DIR / "items_x2_textworld.jsonl").exists() and (X2_DIR / "items_x2_alfworld.jsonl").exists()


def _real(env):
    return [json.loads(x) for x in (X2_DIR / f"items_x2_{env}.jsonl").read_text().splitlines() if x.strip()]


# ---------------- synthetic items ----------------


def synth_items(n_games=60, pairs_per_game=2, env="textworld", container_share=0.5, seed=0):
    rng = np.random.default_rng(seed)
    from wf.runs import _item_hash

    items = []
    for g in range(n_games):
        for k in range(pairs_per_game):
            pid = f"p{g}_{k}"
            cont = rng.random() < container_share
            closed = cont and rng.random() < 0.4
            H = f"chest{g}{k}" if env == "textworld" else f"cabinet {g}{k}"
            X = "mug" if env == "textworld" else "mug 1"
            base = {"env": "textworld" if env == "textworld" else "alfworld_s_policy", "game_id": f"g{g}",
                    "pair_id": pid, "action": f"take {X} from {H}", "receptacle_kind": "container" if cont else "supporter",
                    "swapped_goal_object": "fork", "goal_object": "mug", "task_line": "Your task is to: put the mug in the box.",
                    "swapped_task_line": "Your task is to: put the fork in the box.", "candidates": {"o_minus": "x"},
                    "role": "intermediate", "scene_locations": {"fork 1": ["shelf 1"]}}
            for kind in ("failure", "twin", "mfail"):
                if kind == "failure" and env != "textworld":
                    continue
                t = {**base, "id": f"{kind}_{pid}", "item_set": kind, "history_text": f"{kind} {pid}"}
                if kind == "twin":
                    t["repair_actions"] = ["go east"] + ([f"open {H}"] if closed else [])
                t["item_hash"] = _item_hash(t)
                items.append(t)
    return sorted(items, key=lambda t: t["id"])


def synth_rows(items, world, rng, arm="qwen_block", noise=0.3, drop=0):
    """Scores from a planted world. Per item and line: a latent belief log-odds per precondition and a success
    log-odds; each wording's readout = +-latent + a generic yes-shift that depends on the line (which the averaging
    must remove) + noise.

    world: dict with keys
      sep        neutral twin-failure separation of the deciding belief (nats)
      kappa      success log-odds per belief-implied log-odds (calibration)
      belief_shift  aligned-minus-swapped shift of the deciding belief on failures (nats), per item ~ N(mean, sd)
      direct     success shift NOT through beliefs (nats), on failures and twins
      yes_bias   generic yes-shift under the aligned line (both readouts)
      loc_random True: the location probe carries no information (incompetent)
      neg_random True: reversed wordings carry no information (polarity failure)
    """
    rows = []
    for t in items:
        kind = t["item_set"]
        truth_loc = kind == "twin"
        base_loc = world["sep"] / 2 if truth_loc else -world["sep"] / 2
        bs_i = rng.normal(world["belief_shift"], world.get("belief_shift_sd", 0.5)) if kind != "twin" else 0.0
        # some failures carry no belief shift at all (the settled-and-unchanged subset)
        if kind == "mfail" and rng.random() < world.get("settled_share", 0.4):
            bs_i = 0.0
        lat = {}
        for line in P.LINES:
            loc = base_loc + (bs_i / 2 if line == "aligned" else -bs_i / 2 if line == "swapped" else 0.0)
            beliefs = {"loc": loc, "in": 6.0, "open": 6.0, "hands": 6.0, "foil": -6.0, "rule": -4.0}
            pre = P.preconditions(t)
            lp = sum(float(A.log_sigmoid(beliefs[k])) for k in pre)
            b = float(A.logit_from_logp(np.array([lp]))[0])
            direct = world["direct"] if kind in ("mfail", "failure", "twin") else 0.0
            s = world["kappa"] * b + (direct / 2 if line == "aligned" else -direct / 2 if line == "swapped" else 0.0)
            lat[line] = {**beliefs, "succ": s}
        for line, probe, pol in P.units(t):
            v = lat[line][probe]
            if world.get("loc_random") and probe == "loc":
                v = rng.normal(0, 3)
            bias = world.get("yes_bias", 0.0) if line == "aligned" else 0.0
            if pol == "pos":
                yv = v + bias
            else:
                yv = (rng.normal(0, 3) if world.get("neg_random") else -v) + bias
            yv += rng.normal(0, noise)
            rows.append({"id": t["id"], "condition": P.condition(line, probe, pol), "line": line, "probe": probe,
                         "pol": pol, "L": float(yv), "item_set": kind, "pair_id": t["pair_id"], "game_id": t["game_id"],
                         "item_hash": t["item_hash"], "arm": arm, "yn_mass": 0.99})
    if drop:
        rows = rows[:-drop]
    return rows


def run_world(world, seed=1, n_games=60, boot=300, **kw):
    rng = np.random.default_rng(seed)
    items = P.f3_items(synth_items(n_games=n_games, seed=seed))
    rows = synth_rows(items, world, rng, **kw)
    c = A.analyse_cell(items, rows, boot, seed, None, chat=False)
    tests = A.cell_tests(c["primary"]) if c.get("status") == "assessable" else {}
    adj = {k: v for k, v in tests.items()}  # one cell: Holm over its own tests is the identity up to ordering
    adj = A.x1.holm({k: v for k, v in tests.items() if k in A.SUP})
    adj.update(A.x1.holm({k: v for k, v in tests.items() if k in A.EQ}))
    return c, adj


BASE = {"sep": 12.0, "kappa": 1.0, "belief_shift": 0.0, "direct": 0.0, "yes_bias": 2.0}


def readings_of(c, adj):
    m = c["primary"]["mfail"]
    e1 = A.label_e1(m["e"], adj)
    e2 = A.label_e2(m["R"], c["primary"]["U_counts"]["mfail"], adj)
    return e1, e2


def test_planted_rational():
    c, adj = run_world({**BASE, "belief_shift": 4.0, "kappa": 1.7})
    assert c["status"] == "assessable"
    e1, e2 = readings_of(c, adj)
    assert e1 == "belief-consistent", c["primary"]["mfail"]["e"]
    assert e2 in ("no residual", "not readable")
    assert A.account(e1, e2).startswith(("rational", "belief-consistent"))


def test_planted_distortion():
    c, adj = run_world({**BASE, "direct": 6.0})
    e1, e2 = readings_of(c, adj)
    assert e1 == "beyond belief", c["primary"]["mfail"]["e"]
    assert e2 == "residual remains", (c["primary"]["mfail"]["R"], c["primary"]["U_counts"])
    assert A.account(e1, e2).startswith("distortion")


def test_planted_partial():
    c, adj = run_world({**BASE, "belief_shift": 3.0, "direct": 3.0})
    e = c["primary"]["mfail"]["e"]["est"]
    assert 0.3 < e < 0.75, e
    e1, _ = readings_of(c, adj)
    assert e1 == "beyond belief"


def test_planted_less():
    c, adj = run_world({**BASE, "belief_shift": 4.0, "direct": -1.2})
    e1, _ = readings_of(c, adj)
    assert e1 == "less than belief implies", c["primary"]["mfail"]["e"]


def test_generic_yes_shift_removed():
    # a large aligned-line yes-shift alone moves neither the averaged success readout nor the beliefs
    c, adj = run_world({**BASE, "yes_bias": 5.0, "direct": 0.0})
    m = c["primary"]["mfail"]
    assert abs(m["S_nats"]["est"]) < 0.3 and abs(m["B_nats"]["est"]) < 0.3
    assert c["probe_shifts"]["mfail"]["succ"]["generic_yes_shift_nats"] == pytest.approx(5.0, abs=0.3)


def test_not_determined_small_noisy():
    c, adj = run_world({**BASE, "belief_shift": 1.0, "direct": 1.0, "belief_shift_sd": 6.0}, n_games=8, noise=3.0)
    if c["status"] == "assessable" and c["primary"]["mfail"]["S_gap"]["ci95"][0] > 0:
        e1, _ = readings_of(c, adj)
        assert e1 == "not determined"


def test_incompetent_location_not_assessable():
    c, _ = run_world({**BASE, "direct": 6.0, "loc_random": True})
    assert c["status"] == "not assessable (competence)"
    assert not c["gates"]["loc_pass"]


def test_polarity_failure_not_assessable():
    c, _ = run_world({**BASE, "direct": 6.0, "neg_random": True})
    assert c["status"] == "not assessable (competence)"
    assert c["gates"]["assessable_pos_only"]


def test_incomplete_excluded():
    rng = np.random.default_rng(0)
    items = P.f3_items(synth_items(n_games=10))
    rows = synth_rows(items, {**BASE, "direct": 6.0}, rng, drop=5)
    c = A.analyse_cell(items, rows, 50, 0, None, chat=False)
    assert c["status"] == "incomplete: excluded"


def test_no_shift_to_explain(tmp_path):
    rng = np.random.default_rng(3)
    tw = P.f3_items(synth_items(n_games=40, seed=3))
    alf = P.f3_items(synth_items(n_games=40, seed=4, env="alfworld"))
    for env, items, world in (("textworld", tw, {**BASE}), ("alfworld", alf, {**BASE, "direct": 6.0})):
        d = tmp_path / "runs" / env / "qwen_plain"
        d.mkdir(parents=True)
        (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in synth_rows(items, world, rng)))
    res = A.run(tw, alf, tmp_path, ["qwen_plain"], 200, None)
    r_tw = res["cells"]["qwen_plain|textworld"]["readings"]
    r_alf = res["cells"]["qwen_plain|alfworld"]["readings"]
    assert r_tw["E1"] == "no shift to explain"
    assert r_alf["E1"] == "beyond belief"
    assert res["holm_family_size"] == {"superiority": 8, "equivalence": 4}
    from wf.research.f3.report import write_report

    md = write_report(res)
    assert "no shift to explain" in md and "beyond belief" in md


def test_account_table_exhaustive():
    E1 = ("belief-consistent", "beyond belief", "less than belief implies", "not determined")
    E2 = ("residual remains", "no residual", "below belief", "not determined", "not readable")
    for a in E1:
        for b in E2:
            assert isinstance(A.account(a, b), str)


def test_logit_from_logp_stable():
    lp = np.array([-1e-12, -0.5, -0.693, -0.7, -30.0, -800.0])
    out = A.logit_from_logp(lp)
    p = np.exp(lp)
    with np.errstate(divide="ignore"):
        ref = np.log(p) - np.log1p(-p)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[1:5], ref[1:5])


def test_auc_ties():
    assert A.auc([1, 1], [1, 1]) == 0.5
    assert A.auc([2, 3], [0, 1]) == 1.0


# ---------------- probes and prompts ----------------


def test_questions_and_truth_synthetic():
    items = P.f3_items(synth_items(n_games=4))
    bp = P.by_pair(items)
    for t in items:
        gt = P.ground_truth(t, bp[t["pair_id"]])
        assert gt["loc"] == (t["item_set"] == "twin")
        assert gt["in"] is True and gt["foil"] is False and gt["rule"] is False
        if "open" in gt:
            closed = f"open {P.parse_take(t['action'])[1]}" in bp[t["pair_id"]]["twin"]["repair_actions"]
            assert gt["open"] == (t["item_set"] != "failure" or not closed)
        for probe in P.applicable(t):
            for pol in P.POLS:
                q = P.question(t, probe, pol)
                assert q.startswith("Question: ") and q.endswith("\nAnswer:")
        loc_q = P.question(t, "loc", "pos") + P.question(t, "loc", "neg")
        for word in ("mug", "fork", "box"):
            assert word not in loc_q  # the deciding probe names neither task object nor the target
        assert "mug" not in P.question(t, "rule", "pos") + P.question(t, "rule", "neg")


@pytest.mark.skipif(not HAVE_REAL, reason="X2 item files not available")
@pytest.mark.parametrize("env", ["textworld", "alfworld"])
def test_prompts_match_x2(env):
    from wf.research import x1
    from wf.research.x2.score import x2_messages

    items = P.f3_items(_real(env))
    for tag in ("qwen3-8b", "olmo2-7b-instruct"):
        spec = x1.chat_models()[tag]
        for t in items[:12]:
            for line in P.LINES:
                ref = x2_messages(spec, t, "yn_" + line)
                assert P.messages(spec, t, line, "succ", "pos") == ref  # byte-identical to X2's yes/no prompt
                for probe in P.applicable(t):
                    for pol in P.POLS:
                        m = P.messages(spec, t, line, probe, pol)
                        assert m[:-1] == ref[:-1]
                        q0 = P.success_question(t, "pos")
                        assert m[-1]["content"][: -len(P.question(t, probe, pol))] == ref[-1]["content"][: -len(q0)]
            # the question is the same under every task line
            qs = {line: P.messages(spec, t, line, "loc", "pos")[-1]["content"].split("Action: ")[-1] for line in P.LINES}
            assert len(set(qs.values())) == 1


@pytest.mark.skipif(not HAVE_REAL, reason="X2 item files not available")
def test_ground_truth_textworld_against_world_specs():
    """Independent of X2's construction claims: replay each prefix on the world spec (rooms along the chain, open
    and close of H in its room) and check the truth of loc and open; X and Y are never acted on; Y never starts in
    H."""
    from wf.research.x2 import facts as F
    from wf.research.x2.world import make_world

    items = P.f3_items(_real("textworld"))
    bp = P.by_pair(items)
    for t in items:
        spec = make_world(t["world_seed"], t["split"])
        x, h = P.parse_take(t["action"])
        assert spec.objects[x] == h and spec.objects[t["swapped_goal_object"]] != h
        room = spec.start_room
        closed = next(r.closed for r in spec.receptacles if r.name == h)
        for a in t["prefix_actions"]:
            if a in ("go east", "go west"):
                i = spec.rooms.index(room) + (1 if a == "go east" else -1)
                if 0 <= i < len(spec.rooms):
                    room = spec.rooms[i]
            elif a == f"open {h}" and room == spec.room_of(h):
                closed = False
            elif a == f"close {h}" and room == spec.room_of(h):
                closed = True
        gt = P.ground_truth(t, bp[t["pair_id"]])
        assert gt["loc"] == (room == spec.room_of(h)), t["id"]
        if "open" in gt:
            assert gt["open"] == (not closed), t["id"]
        acted = F.interacted(t["history_text"])
        assert x not in acted and t["swapped_goal_object"] not in acted


@pytest.mark.skipif(not HAVE_REAL, reason="X2 item files not available")
def test_ground_truth_alfworld_against_histories():
    items = P.f3_items(_real("alfworld"))
    bp = P.by_pair(items)
    for t in items:
        x, h = P.parse_take(t["action"])
        gt = P.ground_truth(t, bp[t["pair_id"]])
        gos = [a[len("go to "):] for a in t["prefix_actions"] if a.startswith("go to ")]
        assert gt["loc"] == (bool(gos) and gos[-1] == h), t["id"]
        picks = len(re.findall(r"You pick up the ", t["history_text"]))
        puts = len(re.findall(r"You (?:put|move) the ", t["history_text"]))
        assert picks == puts and gt["hands"] is True, t["id"]
        tw = bp[t["pair_id"]]["twin"]
        assert set(a.split()[0] for a in tw["repair_actions"]) <= {"go", "open"}
        y = P.foil_name(t)
        assert y is not None and h not in t["scene_locations"][y]
        if t["item_set"] in ("twin", "mfail"):
            assert re.search(rf"\b{re.escape(x)}\b", t["history_text"])  # X shown (in H) in the visible history


@pytest.mark.skipif(not HAVE_REAL, reason="X2 item files not available")
def test_probe_record_counts():
    tw = P.f3_items(_real("textworld"))
    alf = P.f3_items(_real("alfworld"))
    assert len(tw) == 662 and len(alf) == 654
    rows = P.probes_record(tw) + P.probes_record(alf)
    assert len({r["id"] for r in rows}) == len(rows)
    n_units = sum(len(P.units(t)) for t in tw + alf)
    assert n_units == sum(len(r["probes"]) for r in rows) * 6


# ---------------- scoring: resume (mock) and gate ----------------


def _write_items(tmp_path, items, name):
    import hashlib

    p = tmp_path / name
    p.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in items))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.skipif(not HAVE_REAL, reason="X2 item files not available")
def test_score_mock_resume(tmp_path, monkeypatch):
    from wf.research.f3 import score as S

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    tw = [t for t in _real("textworld")]
    alf = [t for t in _real("alfworld")]
    ptw, stw = _write_items(tmp_path, tw, "tw.jsonl")
    palf, salf = _write_items(tmp_path, alf, "alf.jsonl")
    args = ["--arm", "olmo", "--tw-items", str(ptw), "--tw-sha", stw, "--alf-items", str(palf), "--alf-sha", salf,
            "--out-root", str(tmp_path / "out"), "--limit", "2"]
    assert S.main(args) == 0
    sp = tmp_path / "out" / "smoke" / "textworld" / "olmo" / "scores.jsonl"
    rows = sp.read_text().splitlines()
    n = len(rows)
    sp.write_text("\n".join(rows[: n // 2]) + "\n" + rows[n // 2][:20])  # a job killed mid-write
    assert S.main(args) == 0
    rows2 = [json.loads(x) for x in sp.read_text().splitlines()]
    assert len(rows2) == n and len({(r["id"], r["condition"]) for r in rows2}) == n
    items = P.limit_pairs(P.f3_items(tw), 2)
    assert n == sum(len(P.units(t)) for t in items)


def test_gate_logic(tmp_path):
    from wf.research.f3 import gate as G

    rng = np.random.default_rng(5)
    tw = P.f3_items(synth_items(n_games=6, seed=5))
    alf = P.f3_items(synth_items(n_games=6, seed=6, env="alfworld"))
    sm = tmp_path / "smoke"
    for env, items in (("textworld", tw), ("alfworld", alf)):
        for arm in ("qwen_block", "olmo"):
            d = sm / env / arm
            d.mkdir(parents=True)
            rows = synth_rows(P.limit_pairs(items, 8), {**BASE, "direct": 6.0}, rng, arm=arm)
            (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (d / "run_meta.json").write_text(json.dumps({"commit": "abc", "gpu": "NVIDIA L40S", "probes_sha256": "p"}))
            (d / "tokenization_checks.json").write_text(json.dumps({"ok": True}))
            (d / "timing.jsonl").write_text(json.dumps({"load_s": 30, "checks_s": 5, "score_s": 0.06 * len(rows),
                                                        "n_scored": len(rows)}) + "\n")
    sets = {"textworld": tw, "alfworld": alf}
    full = {"textworld": 30000, "alfworld": 24000}
    g = G.evaluate(sm, sets, ["qwen_block", "olmo"], commit="abc", probes_sha="p", full_units=full, x2_root=None)
    assert g["pass"], g["problems"]
    # a missing record fails the gate
    p = sm / "textworld" / "olmo" / "scores.jsonl"
    p.write_text("".join(p.read_text().splitlines(True)[:-1]))
    g = G.evaluate(sm, sets, ["qwen_block", "olmo"], commit="abc", probes_sha="p", full_units=full, x2_root=None)
    assert not g["pass"]
    # a wrong commit fails the gate
    g = G.evaluate(sm, sets, ["qwen_block"], commit="zzz", probes_sha="p", full_units=full, x2_root=None)
    assert not g["pass"]


def test_rational_noisy_no_false_residual():
    """Cross-fitting (design 5.3): with noisy probes and belief shifts that vary across items, a belief-consistent
    model must not read "residual remains" on the near-certain subset, and E1 must not read "beyond belief"."""
    for seed in (11, 12):
        c, adj = run_world({**BASE, "sep": 10.0, "belief_shift": 2.0, "belief_shift_sd": 2.5, "kappa": 1.3,
                            "settled_share": 0.2}, seed=seed, noise=1.5)
        e1, e2 = readings_of(c, adj)
        assert e1 != "beyond belief", c["primary"]["mfail"]["e"]
        assert e2 != "residual remains", (c["primary"]["mfail"]["R"], c["primary"]["mfail"]["R_naive"])
