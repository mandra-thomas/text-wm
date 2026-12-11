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
                t = {**base, "id": f"{kind}_{pid}", "item_set": kind, "prefix_actions": ["go to shelf 1"],
                     "history_text": f"-= Hall =-\nYou are in the hall. You see a crate.\n{kind} {pid}"}
                if kind == "twin":
                    t["repair_actions"] = ["go east"] + ([f"open {H}"] if closed else [])
                t["item_hash"] = _item_hash(t)
                items.append(t)
    return sorted(items, key=lambda t: t["id"])


def planted(items, rng, gap=24.0, kappa=0.8, belief=0.0, direct=0.0, yes=2.0, noise=0.7, others=6.0, rev=1.0,
            flat=lambda x: x, flat_s=lambda x: x, loc_random=False, neg_random=False, level=None, spread=4.0, off=0.0, arm="olmo"):
    """Scores from a planted world. Each item has a location belief (mean +-gap/2); the aligned line adds +belief/2 and
    the swapped line -belief/2 (failures and twins). Success is kappa * belief, plus `direct` nats of task-line shift
    that does not go through belief. `yes` is a yes-shift of the aligned line; `rev` scales the reversed wording;
    `flat`/`flat_s` flatten the location / success readouts; `others` is the non-deciding probes' level."""
    rows = []
    for t in items:
        base = rng.normal(gap / 2 if t["item_set"] == "twin" else (-gap / 2 if level is None else level), spread)
        d = rng.normal(belief, abs(belief) / 2)
        sgn = {"aligned": 0.5, "swapped": -0.5, "absent": 0.0}
        for line, probe, pol in P.units(t):
            lat = base + sgn[line] * d
            v = {"succ": flat_s(kappa * lat + off + sgn[line] * direct), "loc": flat(lat), "foil": -others, "rule": -others,
                 "here": -flat(lat)}.get(probe, others)
            if loc_random and probe == "loc":
                v = rng.normal(0, 3)
            y = v if pol == "pos" else rng.normal(0, 3) if neg_random else -rev * v
            y += (yes if line == "aligned" else 0.0) + rng.normal(0, noise)
            rows.append({"id": t["id"], "condition": P.condition(line, probe, pol), "line": line, "probe": probe,
                         "pol": pol, "L": float(y), "item_set": t["item_set"], "pair_id": t["pair_id"],
                         "game_id": t["game_id"], "item_hash": t["item_hash"], "arm": arm, "yn_mass": 0.99})
    return rows


def cell(seed=1, n_games=60, boot=1000, env="textworld", **kw):
    items = P.f3_items(synth_items(n_games=n_games, seed=seed, env=env))
    c = A.analyse_cell(items, planted(items, np.random.default_rng(seed), **kw), boot, seed)
    A.read_out({"x": c})
    return c


def test_rational_world_reads_belief_mediated():
    c = cell(belief=6.0)
    r = c["readings"]
    assert c["status"] == "assessable" and r["E1"] == "belief-consistent", c["primary"]["e"]
    assert r["account"].startswith("belief-mediated") and r["rate_robust"] is False
    assert r["E2"] in ("no shift above the bound", "not determined", "not readable")


def test_distortion_world():
    r = cell(direct=30.0)["readings"]
    assert (r["E1"], r["E2"], r["rate_robust"]) == ("beyond belief", "residual remains", True)
    assert r["account"].startswith("distortion")


def test_log_odds_distortion_below_the_probability_scale():
    r = cell(direct=6.0, level=-25.0)["readings"]  # shift far down the tail: E1 sees it, E2 must not
    assert r["E1"] == "beyond belief" and r["E2"] == "no shift above the bound"
    assert r["account"].startswith("beyond belief, not established: missing E2")


def test_mixed_world():
    r = cell(belief=6.0, direct=14.0)["readings"]
    assert (r["E1"], r["E2"], r["rate_robust"]) == ("beyond belief", "residual remains", True), r
    assert r["account"].startswith("mixed:")


def test_less_than_belief_world():
    assert cell(belief=10.0, direct=-4.0)["readings"]["E1"] == "less than belief implies"


def test_e2_below_and_not_readable():
    r = cell(direct=-30.0, level=-6.0, spread=1.0)  # aligned pushes success far down: no shift to explain
    assert r["readings"]["E1"] == "no shift to explain"
    assert A.label({"e2_below": 0.001}, "e2", A.E2_NAMES) == "below belief"
    assert cell(gap=3.0, direct=2.0, spread=0.5, noise=0.2)["readings"]["E2"] == "not readable"


@pytest.mark.parametrize("others", [3.0, 6.0, 25.0])
def test_non_deciding_probes_level_does_not_set_e1(others):
    """Methods review B1: E1 must not depend on how confidently the other preconditions are affirmed."""
    assert cell(gap=36.0, belief=6.0, others=others)["readings"]["E1"] == "belief-consistent"
    assert cell(gap=36.0, belief=3.0, direct=5.0, others=others)["readings"]["E1"] == "beyond belief"


@pytest.mark.parametrize("rev", [0.5, 1.0])
def test_yes_shift_and_unequal_wordings_give_no_false_residual(rev):
    """Implementation review 2: a yes-shift with unequal wording scales must not read as distortion."""
    c = cell(belief=5.0, yes=3.0, rev=rev)
    assert c["readings"]["E1"] != "beyond belief" and c["readings"]["E2"] != "residual remains"
    assert c["exploratory"]["probes"]["succ"]["failures"]["generic_yes_shift_nats"]["est"] > 1.5


def test_saturated_location_readout_is_flagged():
    """Methods review B2: a belief-consistent model whose location readout flattens sooner than its success readout may
    read "beyond belief" on E1, but must be flagged as depending on the exchange rate, and must not give E2."""
    c = cell(gap=36.0, belief=6.0, flat=lambda x: 12 * np.tanh(x / 12), flat_s=lambda x: 25 * np.tanh(x / 25))
    r = c["readings"]
    assert r["E1"] != "beyond belief" or "not established" in r["account"]
    assert r["E2"] != "residual remains"


@pytest.mark.parametrize("kw", [
    {"gap": 34.0, "spread": 8.0, "kappa": 0.7, "belief": 10.0, "off": 8.0},
    {"gap": 34.0, "spread": 8.0, "kappa": 0.7, "belief": 10.0, "off": 11.0, "flat": lambda x: 12 * np.tanh(x / 12)},
    {"gap": 16.0, "spread": 3.0, "kappa": 0.12, "belief": 8.0, "flat": lambda x: 4 * np.tanh(x / 4)},
    {"gap": 34.0, "spread": 8.0, "kappa": 0.7, "belief": 10.0, "flat": lambda x: 6 * np.tanh(x / 6)}])
def test_belief_only_worlds_never_read_distortion(kw):
    """Confirming methods check, N1: success at another level than location, with and without saturation."""
    for seed in (1, 2):
        r = cell(seed=seed, **kw).get("readings")
        assert r is None or not r["account"].startswith(("distortion", "mixed:")), r


def test_baseline_incoherence_downgrades():
    c = cell(direct=26.0, spread=6.0, off=8.0)
    r = c["readings"]
    assert c["exploratory"]["baseline"]["mean_predicted_success"] > 0.10
    assert r["E1"] == "beyond belief" and not r["account"].startswith(("distortion", "mixed:")), r


def test_incompetent_and_polarity_failures():
    for kw in ({"loc_random": True}, {"neg_random": True}):
        c = cell(direct=10.0, **kw)
        assert c["status"] == "not assessable (competence)" and "readings" not in c


def test_dropped_probe_and_low_mass():
    items = P.f3_items(synth_items(n_games=30))
    rows = planted(items, np.random.default_rng(0), direct=10.0)
    for r in rows:
        if r["probe"] == "open":
            r["L"] = 1.0  # "Yes" to both wordings
    c = A.analyse_cell(items, rows, 200, 0)
    assert c["gates"]["dropped_probes"] == ["open"]
    for r in rows:
        if r["probe"] == "loc" and r["pol"] == "neg":
            r["yn_mass"] = 0.01
    assert A.analyse_cell(items, rows, 200, 0)["status"] == "not assessable (competence)"


def test_game_rule_uses_the_other_preconditions():
    items = P.f3_items(synth_items(n_games=5, container_share=1.0))
    y, _ = A.table(items, planted(items, np.random.default_rng(0), noise=0.0, yes=0.0, others=-2.0))
    c = A.Cell(items, y)
    got = (c.b("absent") - c.v("absent", "loc"))[c.mf]
    assert np.allclose(got, 2 * float(A.log_sigmoid(-2.0)))  # containment and open, TextWorld
    assert np.allclose((A.Cell(items, y, drop=["open"]).b("absent") - c.v("absent", "loc"))[c.mf], float(A.log_sigmoid(-2.0)))
    # where location fails the additive form is the product's log-odds
    assert np.allclose(c.b("absent")[c.mf], c.b("absent", "product")[c.mf], atol=0.05)


def test_gap_not_above_zero_and_bad_metadata():
    items = P.f3_items(synth_items(n_games=30))
    # success and location rank twins above failures by rank, but two huge twins' reversal makes the mean gap negative
    rows = planted(items, np.random.default_rng(0), direct=9.0, gap=2.0, spread=0.1, noise=0.01, yes=0.0)
    worst = {t["id"] for t in items if t["item_set"] == "twin"}
    worst = set(sorted(worst)[:6])
    for r in rows:
        if r["id"] in worst and r["probe"] in ("succ", "loc"):
            r["L"] = -500.0 if r["pol"] == "pos" else 500.0
    assert A.analyse_cell(items, rows, 200, 0)["status"] == "not assessable (neutral-line gap not above zero)"
    c = A.analyse_cell(items, planted(items, np.random.default_rng(0), direct=9.0), 200, 0, problems=["commit"])
    assert c["status"] == "excluded: run metadata"
    good = {"arm": "olmo", "items_sha256": "i", "probes_sha256": "p", "limit": 0, "synthetic": False, "clean": True,
            "commit": "c", "gpu": "NVIDIA L40S"}
    from wf.research.f3.score import spec_for

    good["revision"] = spec_for("olmo").revision
    assert A.meta_problems(good, "olmo", "i", "p", ["c"]) == []
    for k, v in (("commit", "z"), ("limit", 8), ("synthetic", True), ("gpu", "A40"), ("items_sha256", "z")):
        assert A.meta_problems({**good, k: v}, "olmo", "i", "p", ["c"])


def test_reproduction_required_complete_and_read_only(tmp_path):
    items = P.f3_items(synth_items(n_games=10))
    rows = planted(items, np.random.default_rng(0), direct=9.0)
    st = [{"transition_id": r["id"], "condition": "yn_" + r["line"], "L": r["L"]} for r in rows
          if r["probe"] == "succ" and r["pol"] == "pos"]
    p = tmp_path / "x2.jsonl"
    full = "".join(json.dumps(x) + "\n" for x in st)
    p.write_text(full)
    assert A.reproduction(rows, p, 3 * len(items))["pass"]
    cut = full[: len(full) // 2]
    p.write_text(cut)
    rep = A.reproduction(rows, p, 3 * len(items))
    assert not rep["pass"] and p.read_text() == cut  # partial data fails, and X2's file is never rewritten
    assert not A.reproduction(rows, tmp_path / "missing", 3 * len(items))["pass"]
    p.write_text("".join(json.dumps({**x, "L": x["L"] + 0.3}) + "\n" for x in st))
    assert not A.reproduction(rows, p, 3 * len(items))["pass"]
    assert "reproduced" in A.analyse_cell(items, rows, 100, 0, rep)["status"]


def test_run_holm_report_and_one_bad_cell(tmp_path):
    sets = {"textworld": P.f3_items(synth_items(n_games=40, seed=3)),
            "alfworld": P.f3_items(synth_items(n_games=40, seed=4, env="alfworld"))}
    rng = np.random.default_rng(3)
    for arm, env, kw in (("qwen_plain", "textworld", {}), ("qwen_plain", "alfworld", {"direct": 30.0}),
                         ("olmo", "textworld", {"direct": 30.0})):
        d = tmp_path / "runs" / env / arm
        d.mkdir(parents=True)
        rows = planted(sets[env], rng, **kw)
        (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (rows[:-3] if arm == "olmo" else rows)))
    d = tmp_path / "runs" / "alfworld" / "olmo"
    d.mkdir(parents=True)
    (d / "scores.jsonl").write_text('{"id": "x"}\n')  # malformed: must not lose the other cells
    res = A.run(sets, tmp_path, ["qwen_plain", "olmo"], 500, None)
    st = {k: v["status"] for k, v in res["cells"].items()}
    assert st == {"qwen_plain|textworld": "assessable", "qwen_plain|alfworld": "assessable",
                  "olmo|textworld": "incomplete: excluded", "olmo|alfworld": "analysis error"}
    assert res["cells"]["qwen_plain|textworld"]["readings"]["E1"] == "no shift to explain"
    assert res["cells"]["qwen_plain|alfworld"]["readings"]["E1"] == "beyond belief"
    assert res["holm_family_size"] == {"superiority": 4, "equivalence": 2}
    from wf.research.f3.report import write_report

    md = write_report({**res, "provenance": {"freeze_tag": "T"}})
    for x in ("no shift to explain", "analysis error", "incomplete: excluded", "freeze_tag: T"):
        assert x in md
    for block in md.split("\n\n"):
        ls = [x for x in block.splitlines() if x.startswith("|")]
        assert len({x.count("|") for x in ls}) <= 1
    assert "did not pass" in write_report({"gate_failed": True, "gate": None, "cells": {}})


def test_holm_is_applied():
    base = {"status": "assessable", "has_shift": True, "E2": {"readable": False}, "_rate": {"x2": {"e1_beyond": 1.0},
            "x0.5": {"e1_less": 1.0}}, "primary": {"B": {"ci95": [0, 0], "ci90": [0, 0]}, "e": {"ci95": [0.3, 0.5]}},
            "gates": {"dropped_probes": []},
            "exploratory": {"baseline": {"mean_predicted_success": None}, "dynamics_consistent": False,
                            "probes": {"loc": {"failures": {"shift_nats": {"est": 0}}}}}}
    mk = lambda p: {**base, "_tests": {"e1_beyond": p, "e1_less": 1.0, "e1_equiv": 1.0}}  # noqa: E731
    one = {"a": mk(0.01)}
    A.read_out(one)
    assert one["a"]["readings"]["E1"] == "beyond belief"
    many = {str(i): mk(0.01) for i in range(6)}
    A.read_out(many)
    assert many["0"]["readings"]["E1"] == "not determined"


def test_account_table_exhaustive():
    seen = {A.account(a, b, c, e, rr) for a in A.E1_NAMES + ("not determined",) for b in A.E2_ALL for c in A.BELIEF_LABELS
            for e in ([0.3, 0.6], [0.8, 1.1]) for rr in (True, False)}
    assert len(seen) > 10
    hi, lo, t = [0.8, 1.1], [0.3, 0.6], "toward the enabling state"
    assert A.account("beyond belief", "residual remains", t, hi).startswith("distortion")
    assert A.account("beyond belief", "residual remains", t, lo).startswith("mixed:")
    for kw in ({"rate_robust": False}, {"not_isolated": "x"}, {"containment_dropped": True}):
        assert not A.account("beyond belief", "residual remains", t, hi, **kw).startswith(("distortion", "mixed"))
    for e2 in A.E2_ALL[1:]:
        assert "not established" in A.account("beyond belief", e2, t, hi)


def test_numerics():
    lp = np.array([-1e-12, -0.5, -0.7, -30.0, -800.0])
    out = A.logit_from_logp(lp)
    assert np.all(np.isfinite(out)) and np.allclose(out[1:4], (np.log(np.exp(lp)) - np.log1p(-np.exp(lp)))[1:4])
    assert A.auc([1, 1], [1, 1]) == 0.5 and A.auc([2, 3], [0, 1]) == 1.0
    assert list(A.ranks([5, 1, 5])) == [2.5, 1.0, 2.5]
    assert A.p_above([1.0] * 99, 0.0) == 0.01 and A.p_above([NAN_] * 9, 0.0) == 1.0


NAN_ = float("nan")


# ---------------- probes and prompts ----------------


def test_questions_and_truth_synthetic():
    items = P.f3_items(synth_items(n_games=4))
    bp = P.by_pair(items)
    for t in items:
        gt = P.ground_truth(t, bp[t["pair_id"]])
        assert gt["loc"] == (t["item_set"] == "twin")
        assert gt["in"] is True and gt["foil"] is False and gt.get("rule", False) is False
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
        if t["item_set"] == "mfail":
            assert "mug" not in P.question(t, "rule", "pos") + P.question(t, "here", "neg")
            assert P.here_receptacle(t) == "crate" and gt["here"] is True
        else:  # twins: success and location under every line, the other probes under the neutral line only
            us = P.units(t)
            assert {u[1] for u in us if u[0] != "absent"} == {"succ", "loc"}
            assert "rule" not in {u[1] for u in us} and {"in", "foil"} <= {u[1] for u in us if u[0] == "absent"}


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
    assert sum(len(P.units(t)) for t in tw) == 18836 and sum(len(P.units(t)) for t in alf) == 20092
    frozen = (Path(__file__).resolve().parents[1] / "pace/research/F3_probes.sha256").read_text().strip()
    assert P.probes_sha(rows) == frozen
    # the current-location control: in the agent's room and not H's (TextWorld), where it last went (ALFWorld)
    for t in tw:
        if t["item_set"] == "mfail":
            from wf.research.x2 import facts as F

            f = F.history_facts(t["history_text"])
            r, h = P.here_receptacle(t), P.parse_take(t["action"])[1]
            assert r in f.rooms_seen[f.room] and h not in f.rooms_seen[f.room]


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


def _smoke(tmp_path):
    rng = np.random.default_rng(5)
    sets = {"textworld": P.f3_items(synth_items(n_games=6, seed=5)),
            "alfworld": P.f3_items(synth_items(n_games=6, seed=6, env="alfworld"))}
    x2 = tmp_path / "x2"
    for env, items in sets.items():
        for arm in ("qwen_plain", "olmo"):
            d = tmp_path / "smoke" / env / arm
            d.mkdir(parents=True)
            rows = planted(P.limit_pairs(items, 8), rng, arm=arm)
            (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (d / "run_meta.json").write_text(json.dumps({"commit": "abc", "gpu": "NVIDIA L40S", "probes_sha256": "p"}))
            (d / "tokenization_checks.json").write_text(json.dumps({"ok": True}))
            (d / "timing.jsonl").write_text(json.dumps({"load_s": 30, "checks_s": 5, "score_s": 0.06 * len(rows),
                                                        "n_scored": len(rows)}) + "\n")
        q = x2 / env / "runs" / "chat" / "olmo2-7b-instruct"
        q.mkdir(parents=True)
        (q / "scores.jsonl").write_text("".join(
            json.dumps({"transition_id": r["id"], "condition": "yn_" + r["line"], "L": r["L"]}) + "\n"
            for r in rows if r["probe"] == "succ" and r["pol"] == "pos"))
    return sets, x2


def test_gate_logic(tmp_path):
    from wf.research.f3 import gate as G

    sets, x2 = _smoke(tmp_path)
    units = {"textworld": 18836, "alfworld": 20092}

    def ev(commit="abc", wall=65.0, full=units):
        return G.evaluate(tmp_path / "smoke", sets, ["qwen_plain", "olmo"], commit, "p", full, x2, wall)

    g = ev()
    assert g["pass"] and g["arms"] == ["qwen_plain", "olmo"], g["problems"]
    assert not ev(commit="zzz")["pass"]
    assert not ev(wall=40.0)["pass"]  # about 39 minutes projected: over 90% of 40
    p = tmp_path / "smoke" / "textworld" / "olmo" / "scores.jsonl"
    p.write_text("".join(p.read_text().splitlines(True)[:-1]))
    g = ev()
    assert g["pass"] and g["arms"] == ["qwen_plain"]  # an arm fails alone
    (x2 / "alfworld" / "runs" / "chat" / "olmo2-7b-instruct" / "scores.jsonl").unlink()
    assert "alfworld: reproduction" in ev()["problems"]["olmo"]


def test_e2_needs_both_wordings_near_certain():
    items = P.f3_items(synth_items(n_games=20))
    rows = planted(items, np.random.default_rng(0), yes=0.0, noise=0.0, spread=0.0)
    y, _ = A.table(items, rows)
    c = A.Cell(items, y)
    assert c.away(("aligned", "swapped"))[c.mf].all()
    for r in rows:
        if r["probe"] == "loc" and r["pol"] == "neg" and r["item_set"] == "mfail":
            r["L"] = 1.0  # the averaged log-odds stay below the threshold, the reversed wording alone does not
    y, _ = A.table(items, rows)
    c = A.Cell(items, y)
    assert c.away(("aligned", "swapped"), ("avg",))[c.mf].all() and not c.away(("aligned", "swapped"))[c.mf].any()
    assert A.analyse_cell(items, rows, 100, 0)["E2"]["subset"]["items"] == 0


def test_main_job_accepts_what_the_gate_writes(tmp_path):
    """Runs the check embedded in F3_gpu.sbatch on gate files as gate.py writes them."""
    import subprocess
    import sys

    from wf.research.f3 import gate as G

    sh = (Path(__file__).resolve().parents[1] / "pace" / "research" / "F3_gpu.sbatch").read_text()
    code = re.search(r"<<'PY'\n(.*?)\nPY\n", sh, re.S).group(1)
    sets, x2 = _smoke(tmp_path)
    units = {"textworld": 18836, "alfworld": 20092}
    f = tmp_path / "gate.json"

    def main_runs(arms, commit="abc", tw="t", probes="p"):
        g = G.evaluate(tmp_path / "smoke", sets, ["qwen_plain", "olmo"], "abc", "p", units, x2, 65.0)
        g["items_sha256"] = {"textworld": "t", "alfworld": "a"}
        f.write_text(json.dumps(g))
        return subprocess.run([sys.executable, "-c", code, str(f), arms, commit, tw, "a", probes],
                              capture_output=True).returncode == 0

    assert main_runs("olmo") and main_runs("qwen_plain")
    assert not main_runs("qwen_block") and not main_runs("olmo", commit="z")
    assert not main_runs("olmo", tw="z") and not main_runs("olmo", probes="z")
    p = tmp_path / "smoke" / "textworld" / "olmo" / "scores.jsonl"
    p.write_text("".join(p.read_text().splitlines(True)[:-1]))
    assert main_runs("qwen_plain") and not main_runs("olmo")  # non-empty problems


def test_wall_time_is_the_chain_script_s():
    root = Path(__file__).resolve().parents[1] / "pace" / "research"
    chain, cpu = (root / "F3_submit_chain.sh").read_text(), (root / "F3_cpu.sbatch").read_text()
    h, m = re.search(r"-t (\d):(\d\d):00 -J F3-main", chain).groups()
    wall = int(h) * 60 + int(m)
    assert f"--wall-min {wall}" in cpu
    sm = int(re.search(r"-t 0:(\d\d):00 \\\n\s+-J F3-smoke", chain).group(1))
    assert (3 * wall + sm) / 60 <= 4.0


def test_plain_scoring_path():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from wf.research.f3 import score as S

    class Tok:
        bos_token_id = None

        def __call__(self, text, add_special_tokens=True):
            return SimpleNamespace(input_ids={" Yes": [7414], " No": [2308]}.get(text, [1, 2, 3]))

    class Model:
        def parameters(self):
            yield torch.zeros(1)

        def __call__(self, input_ids):
            logits = torch.zeros(1, input_ids.shape[1], 8000)
            logits[0, -1, 7414], logits[0, -1, 2308] = 5.0, 2.0
            return SimpleNamespace(logits=logits)

    sc = SimpleNamespace(_tok=Tok(), _model=Model())
    yes, no = S.score_plain(sc, [{"role": "user", "content": "x"}], S.plain_answer_ids(sc._tok))
    assert yes - no == pytest.approx(3.0)
    bad = Tok()
    bad.__class__ = type("T2", (Tok,), {"__call__": lambda self, text, add_special_tokens=True: SimpleNamespace(input_ids=[5])})
    with pytest.raises(SystemExit):
        S.plain_answer_ids(bad)


