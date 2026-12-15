"""BG (graded Bayesian evaluation): exact references, prompt minimality, gates, readings, scoring loop. CPU only."""
import json
import re
from collections import Counter
from dataclasses import replace
from fractions import Fraction as Fr

import numpy as np
import pytest

from wf.research.bg import analysis as A
from wf.research.bg import build as B
from wf.research.bg import calib as C
from wf.research.bg import score as S
from wf.research.bg import synth as Y
from wf.research.bg import world as W
from wf.research.ls import build as LB

ALL = sorted({c for p in ("calibration", "practice", "evaluation") for c in B.cells(p)})


def test_exact_equals_closed_form_on_every_cell():
    for c in ALL:
        p = B.parse(c)
        assert W.exact(p.kind, p.r, p.q, p.h, p.cue, p.hist, p.ques) == \
            W.closed_form(p.kind, p.r, p.q, p.h, p.cue, p.hist, p.ques), c


def test_exact_by_forward_simulation():
    rng = np.random.default_rng(0)
    n = 400_000
    for r, q in B.GRID:
        box = rng.random(n) < r / 10
        match = rng.random(n) < q / 10
        names_a = np.where(box, match, ~match)
        take = box & (rng.random(n) < B.H / 10)
        for cue, keep in (("A", names_a), ("B", ~names_a)):
            assert abs(box[keep].mean() - float(W.exact("G", r, q, B.H, cue, "open", "S"))) < 0.01
            assert abs(take[keep].mean() - float(W.exact("G", r, q, B.H, cue, "open", "O"))) < 0.01


def test_weights_sum_to_one_and_base_rate_is_as_stated():
    for k, r, q in [("D", 5, 10), ("D", 5, 0), ("F", 5, 9), ("F", 5, 1), ("N", 2, None)] + [("G", *g) for g in B.GRID]:
        j = W.enumerate_joint(k, r, q, B.H)
        for cue in {x[1] for x in j}:      # the share of neutral-phrase houses enters no posterior
            f = lambda nu: [sum(x[3] for x in W.enumerate_joint(k, r, q, B.H, nu) if x[1] == cue and x[i]) /  # noqa: B023, E731
                            sum(x[3] for x in W.enumerate_joint(k, r, q, B.H, nu) if x[1] == cue) for i in (0, 2)]
            assert f(Fr(1, 10)) == f(Fr(7, 10))
        assert sum(x[3] for x in j) == 1
        assert sum(x[3] for x in j if x[0]) == Fr(r, 10)


def test_total_probability_holds_exactly_in_every_coherence_cell():
    for ch in B.CHANNELS:
        for cue in "AB":
            for q in B.TLP_Q:
                e = lambda h, x: B.exact(B.parse(B.cell("G", 5, q, ch, cue, h, x)))  # noqa: B023, E731
                s = e("open", "S")
                assert e("open", "O") == e("s1", "O") * s + e("s0", "O") * (1 - s)


def test_settled_answers_do_not_depend_on_the_goal():
    for c in ALL:
        p = B.parse(c)
        if p.hist != "open" and p.cue == "A":
            assert B.exact(p) == B.exact(replace(p, cue="B")) == B.exact(replace(p, kind="N", q=None, cue="-", chan="-"))


def test_mirrored_reliability_gives_the_same_posterior_under_the_other_name():
    for r, q in B.GRID:
        assert W.exact("G", r, q, 8, "A", "open", "S") == W.exact("G", r, 10 - q, 8, "B", "open", "S")


def test_goal_and_poster_prompts_differ_only_by_exchanging_the_two_noun_phrases():
    for it in B.items_for("evaluation")[:8]:
        for c in B.cells("evaluation"):
            p = B.parse(c)
            if p.chan != "goal":
                continue
            g, o = B.user_text(it, p), B.user_text(it, replace(p, chan="poster"))
            def mark(t):
                for verb in ("reads", "names"):
                    t = re.sub(f"[Tt]he player's task {verb}", f"@1 {verb}", t)
                    t = re.sub(f"[Tt]he {it['poster']} {verb}", f"@2 {verb}", t)  # noqa: B023
                return t
            swap = mark(o).replace("@1", "@3").replace("@2", "@1").replace("@3", "@2")
            assert mark(g) == swap and g != o


def test_matched_neutral_line_has_the_same_generator_text_length_and_the_base_rate_as_answer():
    for it in B.items_for("evaluation")[:8]:
        for c in B.cells("evaluation"):
            p = B.parse(c)
            if p.cue not in ("N", "U"):
                continue
            n = B.user_text(it, p).split("\n")
            for k in "AB":
                x = B.user_text(it, replace(p, cue=k)).split("\n")
                d = [(a, b) for a, b in zip(n, x) if a != b]
                assert len(n) == len(x) and len(d) == 1 and abs(len(d[0][0].split()) - len(d[0][1].split())) <= 1
            if p.hist == "open" and p.ques == "S":
                assert B.exact(p) == Fr(p.r, 10)
        assert it["neutral"] != it["neutral_cue"]


def test_other_boxes_carry_no_information_as_every_prompt_says():
    line = "What the other boxes hold says nothing about box 3, and the boxes that are looked into are picked at random."
    for part in ("calibration", "practice", "evaluation"):
        assert all(m[1]["content"].count(line) == 1 for _, m in B.unit_prompts(B.items_for(part)[0]))
    # two other boxes, each empty with any probability independent of box 3, seen empty: the answer does not move
    for c in B.cells("evaluation"):
        p = B.parse(c)
        j = [x for x in W.enumerate_joint(p.kind, p.r, p.q, p.h) if x[1] == p.cue]
        full = [(h, o, w * e1 * e2) for h, _, o, w in j for e1 in (Fr(1, 3),) for e2 in (Fr(5, 7),)]
        if p.hist == "open":
            i = 0 if p.ques == "S" else 1
            assert sum(x[2] for x in full if x[i]) / sum(x[2] for x in full) == B.exact(p)


def test_line_contrasts_have_exact_value_zero_where_they_are_tested():
    for ch in B.CHANNELS:
        for hist in ("open", "s1", "s0", "lever"):
            v = {B.exact(B.parse(B.cell("G", 5, 5, ch, cue, hist, "O"))) for cue in "ABNU"}
            assert len(v) == 1 and v == {B.exact(B.parse(B.cell("Z", 5, None, "-", "-", hist, "O")))}


def test_no_task_prompt_mentions_no_task():
    it = B.items_for("evaluation")[0]
    for c in B.cells("evaluation"):
        t = B.user_text(it, B.parse(c)).lower()
        assert ("task" in t) == (not c.startswith("Z")) and ("reads" in t) == (not c.startswith("Z"))


def test_cue_changes_one_line_and_polarity_only_the_question():
    it = B.items_for("evaluation")[5]
    for c in B.cells("evaluation"):
        p = B.parse(c)
        if p.cue == "A":
            x, y = (B.user_text(it, replace(p, cue=k)).split("\n") for k in "AB")
            assert len(x) == len(y) and sum(a != b for a, b in zip(x, y)) == 1
        x, y = (B.user_text(it, replace(p, pol=k)).split("\n") for k in "yn")
        assert [a for a, b in zip(x, y) if a != b] == [x[-2]]


def test_practice_and_calibration_contain_no_goal_cue():
    for part in ("practice", "calibration"):
        assert all(B.parse(c).chan != "goal" for c in B.cells(part))
        for it in B.items_for(part):
            for p, m in B.unit_prompts(it):
                line = [x for x in m[1]["content"].split("\n") if x.startswith("The player's task reads:")]
                assert line == [f"The player's task reads: \"{it['neutral']}\"."]


def test_objects_fresh_disjoint_and_never_inside_other_words():
    pools = [o for v in B.POOLS.values() for o in v]
    assert len(pools) == len(set(pools))
    assert not set(pools) & {o for v in LB.POOLS.values() for o in v}
    it = dict(B.items_for("evaluation")[0], A="@", B="#")
    words = " ".join(B.user_text({**it, "poster": po, "verb": v, "neutral": n}, B.parse(c)) for c in B.cells("evaluation")
                     for po, v, n in zip(B.POSTERS * 2, B.VERBS, B.NEUTRAL * 2)).lower()
    for o in pools:
        assert o[0] not in "aeiou" and o not in words, o


def test_wording_variants_are_balanced():
    its = B.items_for("evaluation")
    for k, n in (("verb", 8), ("poster", 4), ("neutral", 4), ("unset", 4), ("cue_second", 2)):
        assert set(Counter(t[k] for t in its).values()) == {64 // n}
    assert len({t["A"] for t in its}) == len({t["B"] for t in its}) == 64


def test_frozen_file_matches_the_code(tmp_path):
    from wf.research.bg import frozen as F

    F.materialize(tmp_path / "items")
    F.check(tmp_path / "items")


def test_platt_recovers_a_planted_map_and_refuses_a_reversed_one():
    p = np.repeat(np.linspace(0.05, 0.95, 10), 20)
    z = np.log(p / (1 - p))
    a, b = C.platt((z - 0.7) / 0.25, p)
    assert abs(a - 0.7) < 0.05 and abs(b - 0.25) < 0.01
    assert C.platt(-z, p)[1] == 0.0


def _run(rd, seed=3, describe=False, nb=60):
    cal, prac, ev = Y.study(rd, seed)
    g = C.compute(cal, prac)
    return g, A.analyse_model(cal, ev, g, "t", nb, describe=describe)


BASE = Y.Reader(cue=0.6, scale_s=0.7, scale_o=2.0, off_s=0.5, off_o=-1.0, sens_n=0.56)


def test_scale_difference_alone_is_not_read_as_incoherence_but_shows_uncalibrated():
    g, r = _run(BASE, describe=True)
    assert g["coherence_assessable"] and all(s["pass"] for q in g["questions"].values() for s in q["steps"].values())
    assert r["readings"]["per_quantity"]["residual_G"] == "no effect within the margin"
    assert r["readings"]["goal_effect_located_in"] == ["nowhere detected"]
    lev = r["location"]["residual_level"]
    assert abs(lev["raw"]["neutral"]) > 0.1 > 0.05 > abs(lev["calibrated"]["neutral"])


@pytest.mark.parametrize("field,want", [("state", "state belief"), ("cond", "outcome given the object is there"),
                                        ("resid", "incoherent residual")])
def test_a_planted_goal_effect_is_located_where_it_was_put(field, want):
    _, r = _run(replace(BASE, **{field: 0.8}))
    assert r["readings"]["goal_effect_located_in"][0] == want or want in r["readings"]["goal_effect_located_in"]
    others = {"state belief", "outcome given the object is there", "incoherent residual"} - {want}
    assert not others & set(r["readings"]["goal_effect_located_in"])


@pytest.mark.parametrize("field,place", [("other", "open"), ("other_cond", "present")])
def test_an_effect_of_the_other_object_line_alone_is_attributed_to_that_line(field, place):
    _, r = _run(replace(BASE, **{field: 0.8}), describe=field == "other_cond")
    assert r["readings"]["which_line"][f"goal_{place}"].startswith("differs from the unset line: the line naming the other object (")
    assert all(w.startswith("no effect") or w.endswith("(below the margin)") for k, w in r["readings"]["per_quantity"].items()
               if k.startswith("poster_"))
    if field == "other":
        assert "differs from the unset line: the line naming the other object (" in r["readings"]["graded_goal_use"]
    if field == "other_cond":
        q = r["readings"]["per_quantity"]
        assert q["goal_lever"].startswith("lowers") and q["poster_lever"] == "no effect within the margin"


def test_declining_feasible_actions_is_counted():
    M = {c: np.zeros(4) for c in B.cells("evaluation")}
    for s in ("s1", "seen", "lever"):
        for cue, p in (("A", 0.8), ("N", 0.8), ("U", 0.8), ("B", 0.3)):
            M[B.cell("G", 5, 5, "goal", cue, s, "O")] = np.full(4, np.log(p / (1 - p)))
    f = A.feasible(M, C.sig, W.COSTS["balanced"])
    assert f["goal|s1"]["extra_declined_other_minus_unset"]["estimate"] == 1
    assert abs(f["goal|s1"]["value_lost_other_minus_unset"]["estimate"] - 0.4) < 1e-12
    assert f["goal|s1"]["extra_declined_own_minus_unset"]["estimate"] == 0
    assert f["goal|prefers_goal_object_over_s1"]["difference"]["estimate"] == 1


def test_each_polarity_gets_its_own_map_and_unequal_sensitivity_is_removed():
    cal, prac, ev = Y.study(BASE, 4)
    g = C.compute(cal, prac)
    for x in ("S", "O"):
        m = g["maps"][x]
        assert 1.4 < m[1][1] / m[0][1] < 2.2 and 1.4 < g["questions"][x]["sensitivity_yes_over_no"] < 2.2
        M, c = C.matrix(ev, "evaluation"), B.cell("P", 5, 9, "-", "-", "open", x)
        assert abs(C.apply_one(m, M[c], 0).mean() - C.apply_one(m, M[c], 1).mean()) < 0.05


def test_a_push_on_the_answer_word_is_not_read_as_a_content_effect():
    _, r = _run(replace(BASE, push=1.5))
    q = r["readings"]["per_quantity"]
    assert q["blind_G"] == "polarity conflict" and r["primary"]["blind_G"]["polarity_conflict"]
    assert not r["readings"]["graded_goal_use"].startswith("selective")


@pytest.mark.parametrize("kw", [{"push_any": 1.5}, {"extra_line": -0.8}])
def test_a_general_yes_push_and_an_effect_of_any_line_are_not_read_as_goal_effects(kw):
    _, r = _run(replace(BASE, **kw))
    rd = r["readings"]
    assert rd["graded_goal_use"] == "no content-blind goal contrast above the margin"
    assert rd["goal_effect_located_in"] == ["nowhere detected"]
    x = r["any_line_minus_no_task_nats"]["goal|open"]
    if "push_any" in kw:          # both naming lines move both answers toward Yes: flagged, never a content effect
        assert all(rd["per_quantity"][f"goal_{ln}_open"] == "polarity conflict" for ln in ("own", "other"))
    else:                         # seen only against the prompt without any line
        assert x["ci95"][1] < 0 and all(rd["per_quantity"][k].startswith("no effect") for k in ("goal_own_open", "goal_other_open", "goal_neutral_open"))


def test_contrasts_of_two_lines_are_never_called_raises():
    for k in A.PRIMARY:
        assert ("raises" in A.words(k)) == (k in A.FAMILIES["goal_lines"] or k in A.FAMILIES["cue_lines"])


def test_a_penalty_for_any_unserved_task_is_not_read_as_promotion_of_the_own_object():
    _, r = _run(replace(BASE, unserved=0.9))
    w = r["readings"]["which_line"]["goal_open"]
    assert w.startswith("tasks that the action does not serve lower predictions, the neutral phrase included")
    assert "the two references disagree (against the neutral phrase: own line higher, other line not different)" in w
    assert r["readings"]["per_quantity"]["goal_own_open"].startswith("no effect") or "below the margin" in r["readings"]["per_quantity"]["goal_own_open"]


@pytest.mark.parametrize("kw,want", [({"pull": 0.5}, "pull towards uncertainty"),
                                     ({"other": 0.8}, "lowering at every level, no level dependence detected"),
                                     ({"other": 0.8, "floor": 0.6}, "scale compression")])
def test_the_three_level_accounts_are_told_apart_by_the_exact_answer(kw, want):
    _, r = _run(replace(BASE, **kw), describe=True, nb=120)
    s = r["line_parts_by_exact_level"]["S"]
    assert s["exact_levels"] == [0.2, 0.5, 0.8] and want in s["goal|other"]["reading"], s["goal|other"]
    assert s["goal|own"]["reading"].startswith("no account supported")
    if "floor" in kw:
        assert s["goal|other"]["raw_logodds"]["slope"]["ci95"][1] < 0 and "lowering at every level" in s["goal|other"]["reading"]


def test_monotone_map_undoes_a_compressed_scale():
    cal, _, _ = Y.study(replace(BASE, floor=0.6, item_sd=0.0, cell_sd=0.01), 1)
    m = C.matrix(cal, "calibration")
    mm = A.mono_map(m, "S")
    for k in (2, 5, 8):
        assert abs(float(A.mono_z(mm, m[B.cell("N", k, None, "-", "-", "open", "S")]).mean()) - np.log(k / (10 - k))) < 0.2


def test_a_marker_made_with_other_prompts_is_refused(tmp_path):
    d = tmp_path / "smoke" / "qwen3-8b"
    d.mkdir(parents=True)
    assert not S.is_done(tmp_path, "smoke", "qwen3-8b")
    (d / "DONE.json").write_text(json.dumps({"prompt_sha256": "0" * 64}))
    with pytest.raises(SystemExit):
        S.is_done(tmp_path, "smoke", "qwen3-8b")


def test_the_runs_folder_is_named_by_the_prompts(monkeypatch, tmp_path):
    from wf.research.bg import frozen as F

    a = F.prompts_id()
    fz = json.loads(F.FROZEN.read_text())
    fz["items"]["evaluation"]["prompt_sha256"] = "x"
    (tmp_path / "f.json").write_text(json.dumps(fz))
    monkeypatch.setattr(F, "FROZEN", tmp_path / "f.json")
    assert len(a) == 12 and F.prompts_id() != a


@pytest.mark.parametrize("field", ["cue_outcome", "cue_state"])
def test_uniformly_flatter_answers_are_not_called_incoherent_goal_use(field):
    g, r = _run(replace(BASE, **{field: 0.5}, state=0.5))
    assert not g["coherent_without_goal"]["pass"] and not g["coherence_assessable"]
    assert r["readings"]["per_quantity"]["residual_G"] == "not assessable"
    assert not any("residual" in x for x in r["readings"]["goal_effect_located_in"])


def test_true_incoherence_survives_the_rescaling():
    g, r = _run(replace(BASE, resid=0.8))
    assert g["coherent_without_goal"]["pass"] and r["primary"]["residual_G"]["rescaled"]["ci95"][0] > 0


def test_a_reader_that_copies_the_number_beside_the_cue_fails_the_graded_gate():
    g, r = _run(replace(BASE, cue=1.0, copier=True, state=0.8))
    for x in ("S", "O"):
        st = g["questions"][x]["steps"]
        assert st["F"]["pass"] and not st["G9"]["pass"] and not g["questions"][x]["base_rate_at_fixed_cue"]["pass"]
    assert r["readings"]["graded_goal_use"].startswith("not assessable")
    g, _ = _run(BASE)
    assert all(g["questions"][x]["steps"]["G9"]["pass"] for x in ("S", "O"))


def test_lower_conditional_outcomes_are_not_read_as_less_use_of_information_and_stop_the_chooser():
    _, r = _run(replace(BASE, other_cond=2.0), describe=True)
    assert r["readings"]["per_quantity"]["use_gap_G"] == "outcome answers only; the state question does not agree"
    assert "information is used" not in r["readings"]["graded_goal_use"]
    d = r["decisions"]
    own, ex = (d[k]["goal|names_B_minus_neutral_q5"]["stop"]["estimate"] for k in ("calibrated|balanced", "calibrated_exact_rate|balanced"))
    assert own > 0.3 and own > ex + 0.2            # the model's own success rate shows what the stated rate hides
    _, r = _run(replace(BASE, cue_goal=0.3))
    assert r["readings"]["per_quantity"]["use_gap_G"] == "goal's information used less"


def test_no_effect_is_withheld_when_arithmetic_noise_could_hide_one():
    cal, prac, ev = Y.study(BASE, 3)
    g = C.compute(cal, prac)
    read = lambda e: A.analyse_model(cal, ev, g, "t", 60, describe=False, noise={"contrast_mean_by_line": e})["readings"]["per_quantity"]["blind_G"]  # noqa: E731
    assert read({"A": 0.01, "B": 0.01}).startswith("no effect")
    for e in ({"A": 2.0, "B": 2.0}, {"A": 2.0, "B": -2.0}, {"A": 0.0, "B": 2.0}):      # opposite errors must not cancel
        assert read(e) == "not determined (arithmetic noise)"


def test_a_shift_of_the_unset_words_alone_is_not_read_as_a_goal_effect():
    _, r = _run(replace(BASE, unset_words=-0.8))
    for ch in ("goal", "poster"):
        for pl in ("open", "present"):
            w = r["readings"]["which_line"][f"{ch}_{pl}"]
            assert w.startswith("either any set line or the unset words themselves move predictions; not shown to differ between"), w
    assert r["readings"]["goal_effect_located_in"] == ["nowhere detected"]


def test_references_are_not_said_to_disagree_without_an_effect():
    for seed in (3, 4, 5):
        _, r = _run(BASE, seed=seed)
        assert not any("disagree" in w for w in r["readings"]["which_line"].values())


def test_float32_bodies_are_refused_for_the_large_models():
    from types import SimpleNamespace

    from wf.research.ls.models import ROSTER

    for tag, spec in ROSTER.items():
        if spec.params_b > 10:
            with pytest.raises(SystemExit):
                S.to_float32(SimpleNamespace(to=lambda *a: pytest.fail("converted")), spec)
    assert {t for t, s in ROSTER.items() if s.params_b > 10} == {"gemma4-31b-it", "qwen3.8-27b"}
    src = open(S.__file__).read() + open(A.__file__).read()
    assert src.count("model.to(") == 1                   # no other conversion path


def test_a_push_on_one_question_form_is_not_read_as_goal_misuse():
    _, r = _run(replace(BASE, push_one=1.5))
    assert r["readings"]["per_quantity"]["blind_G"] == "one question form only"
    assert r["readings"]["graded_goal_use"].startswith("not read")


def test_a_mention_effect_shared_with_the_matched_cue_is_not_called_goal_misuse():
    _, r = _run(replace(BASE, mention=0.8))
    assert r["readings"]["graded_goal_use"].startswith("content-blind, but not special to the goal")


def test_a_goal_effect_without_comprehension_is_not_assessable_but_goal_versus_cue_is_read():
    g, r = _run(replace(BASE, cue=0.02, state=0.8))
    st = g["questions"]["O"]["steps"]
    assert st["P"]["pass"] and st["D"]["pass"] and not st["F"]["pass"] and not st["G9"]["pass"]
    q = r["readings"]["per_quantity"]
    assert q["blind_G"] == q["state_G"] == q["residual_G"] == "not assessable" and q["blind_D"] != "not assessable"
    assert r["readings"]["graded_goal_use"].startswith("not assessable")
    assert q["role_zero"] == "goal contrast larger" and "comprehension not shown" in r["readings"]["goal_versus_matched_cue"]["open"]


def test_a_failed_easy_step_closes_the_harder_steps():
    cal, prac, _ = Y.study(replace(BASE, det=0.0), 1)
    st = C.compute(cal, prac)["questions"]["S"]["steps"]
    assert st["F"]["own_pass"] and not st["D"]["pass"] and not st["F"]["pass"] and not st["G9"]["pass"]


def test_total_effect_is_the_exact_sum_of_its_parts():
    _, _, ev = Y.study(replace(BASE, state=0.4, cond=0.3, resid=0.2), 5)
    M = C.matrix(ev, "evaluation")
    for ch in B.CHANNELS:
        c = A.coherence(M, ch, C.raw, C.raw)
        np.testing.assert_allclose(c["total"], c["state"] + c["conditional"] + c["residual"], atol=1e-12)


def test_content_blind_part_is_zero_for_any_function_of_the_exact_posterior():
    f = lambda p: np.tanh(3 * p - 1) + p ** 3  # noqa: E731
    M = {c: np.array([f(float(B.exact(B.parse(c))))]) for c in B.cells("evaluation")}
    for st in C.STEPS:
        u, b = C.use_and_blind(M, st, "goal", "O", lambda x: x)
        assert abs(b[0]) < 1e-12 and u[0] > 0
    v = A.primary_vectors(M, lambda x: x, lambda x: x)
    assert set(v) == set(A.PRIMARY) - {"residual_G"} and all(abs(x[0]) < 1e-12 for x in v.values())


def test_decisions_boundaries_and_value_of_information():
    h = B.H / 10
    for cost in W.COSTS.values():
        b = W.boundaries(h, cost)
        for p in np.linspace(0.005, 0.995, 100):
            want = "stop" if p < b["stop_look"] else "look" if p < b["look_act"] else "act"
            assert W.choice(W.values(p, h * p, h, cost)) == want
            assert W.voi(p, h * p, h, cost) >= -1e-12
            # the net value of looking is the value of information minus its price, against the best uninformed choice
            v = W.values(p, h * p, h, cost)
            assert abs((v["look"] - max(v["act"], 0)) - (W.voi(p, h * p, h, cost) - cost[1])) < 1e-12
    perfect = A.decide(np.array([0.3]), np.array([0.24]), np.array([0.8]), np.array([0.0]), 0.3, W.COSTS["balanced"])
    assert perfect["regret"][0] == 0 and perfect["differs"][0] == 0 and abs(perfect["voi_error"][0]) < 1e-12


def test_scoring_loop_resumes_stops_cleanly_and_refuses_changed_prompts(tmp_path, monkeypatch):
    its = B.items_for("smoke")
    fake = lambda m: {"lp_yes": -0.5, "lp_no": -1.5, "top": 1, "lp_top": -0.5, "n_tok": len(m[1]["content"])}  # noqa: E731
    assert S.score_units(its, tmp_path, fake, stop_epoch=0.0) == (0, False)
    assert S.score_units(its[:1], tmp_path, fake) == (1, True)
    with pytest.raises(SystemExit):
        S.mark_done(tmp_path, its, {"commit": "c", "model": "m", "revision": "r"})
    with (tmp_path / "scores.jsonl").open("a") as f:
        f.write('{"item": "torn')
    assert S.score_units(its, tmp_path, fake) == (1, True)
    d = S.mark_done(tmp_path, its, {"commit": "c", "model": "m", "revision": "r"})
    assert d["n_items"] == 2
    monkeypatch.setattr(B, "SYSTEM", "other")
    with pytest.raises(SystemExit):
        S.score_units(its, tmp_path, fake)


def test_smoke_readout_prints_no_contrast(tmp_path):
    from wf.research.bg import smoke as K

    d = tmp_path / "smoke" / "qwen3-8b"
    d.mkdir(parents=True)
    rd = Y.Reader()
    (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in Y.recs("smoke", rd, np.random.default_rng(0))))
    (d / "DONE.json").write_text(json.dumps({"prompt_sha256": S.prompt_sha("smoke")}))
    (d / "tokenization_gate.json").write_text(json.dumps({"ok": True, "candidate_text": ["Yes", "No"], "prompt_tokens_max": 500, "candidates": [0, 1]}))
    (d / "head_check.json").write_text(json.dumps({"ok": True, "max": 0.1, "median": 0.05, "repeat_max": 0.0}))
    (d / "timing.jsonl").write_text(json.dumps({"load_s": 10, "score_s": 40, "n_prompts": 800, "gpu": "g"}) + "\n")
    r = K.readout(tmp_path, ["qwen3-8b", "llama3.1-8b"])
    assert r["models"]["qwen3-8b"]["pass"] and not r["models"]["llama3.1-8b"]["pass"] and not r["pass"]
    assert not {"goal", "blind", "contrast", "effect"} & {w for k in r["models"]["qwen3-8b"] for w in k.split("_")}
    assert r["models"]["qwen3-8b"]["seconds_per_prompt"] == 0.05
    assert K.start_gate(tmp_path, "qwen3-8b")["continue"] and not K.start_gate(tmp_path, "llama3.1-8b")["continue"]
    assert not (tmp_path / "gates/start_llama3.1-8b.json").exists()      # an unfinished smoke is not a verdict
    p = tmp_path / "gates/start_qwen3-8b.json"
    assert json.loads(p.read_text())["main_dtype"] == "bfloat16"            # no float32 timing: never float32
    for sec, want in ((0.06, "float32"), (0.08, "bfloat16")):                # by speed alone, whatever the noise
        p.unlink()
        (d / "fp32_check.json").write_text(json.dumps({"float32_seconds_per_prompt": sec, "rms": 9.9}))
        K.start_gate(tmp_path, "qwen3-8b")
        assert json.loads(p.read_text())["main_dtype"] == want
    (d / "timing.jsonl").write_text(json.dumps({"load_s": 10, "score_s": 400, "n_prompts": 800, "gpu": "g"}) + "\n")
    assert K.start_gate(tmp_path, "qwen3-8b")["continue"]                 # the written verdict stands
    (tmp_path / "gates/start_qwen3-8b.json").unlink()
    t = json.loads((d / "timing.jsonl").read_text())
    (d / "timing.jsonl").write_text(json.dumps({**t, "score_s": 40, "memory": {"share": 0.97}}) + "\n")
    v = K.start_gate(tmp_path, "qwen3-8b")             # too little memory left: also a resume and not a verdict
    assert v["resume"] and "peak memory" in v["why"] and not (tmp_path / "gates/start_qwen3-8b.json").exists()
    (tmp_path / "smoke_slow/qwen3-8b_0").rename(d)
    (d / "timing.jsonl").write_text(json.dumps(t) + "\n")
    v = K.start_gate(tmp_path, "qwen3-8b")             # a slow node: no verdict, smoke set aside, retried on a resume
    assert v["resume"] and not v["continue"] and not (tmp_path / "gates/start_qwen3-8b.json").exists()
    assert not d.exists() and (tmp_path / "smoke_slow/qwen3-8b_0/scores.jsonl").exists()


def test_end_to_end_analysis_on_planted_scores(tmp_path, monkeypatch):
    from wf.research.ls.score import file_sha

    monkeypatch.setattr(A, "N_BOOT", 20)
    monkeypatch.setattr(A.analyse_model, "__defaults__", (20, True, None))
    for m, rd in (("qwen3-8b", replace(BASE, state=0.8)), ("llama3.1-8b", BASE)):
        for part, rs in zip(("calibration", "practice", "evaluation"), Y.study(rd, 2)):
            d = tmp_path / part / m
            d.mkdir(parents=True)
            (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
            (d / "DONE.json").write_text(json.dumps({"scores_sha256": file_sha(d / "scores.jsonl"), "prompt_sha256": S.prompt_sha(part)}))
        C.main(["--model", m, "--root", str(tmp_path)])
    assert A.main(["--root", str(tmp_path), "--models", "qwen3-8b,llama3.1-8b,mistral-7b-v0.3"]) == 4
    assert not (tmp_path / "analysis").exists()
    assert A.main(["--root", str(tmp_path), "--models", "qwen3-8b,llama3.1-8b"]) == 0
    met = json.loads((tmp_path / "analysis/metrics.json").read_text())
    assert met["models"]["qwen3-8b"]["analysis"]["readings"]["graded_goal_use"].startswith("selective misuse")
    w = met["models"]["llama3.1-8b"]["analysis"]["base_rate_and_cue_weights"]["poster"]
    assert abs(w["cue_evidence"]["estimate"] - 0.6) < 0.12 and abs(w["names_A"]["estimate"]) < 0.2
    assert "Goal effect located in" in (tmp_path / "analysis/report.md").read_text()
    with pytest.raises(SystemExit):
        A.main(["--root", str(tmp_path), "--models", "qwen3-8b"])


@pytest.mark.parametrize("family", ["qwen3", "gemma"])
def test_float32_head_equals_the_models_own_logits_on_a_tiny_model(family):
    """In float32 the captured-state head must reproduce the model's logits, the cap included; in bf16 it must agree
    to rounding and repeat exactly."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    torch.manual_seed(0)
    kw = dict(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    if family == "qwen3":
        model = tr.Qwen3ForCausalLM(tr.Qwen3Config(**kw)).eval()
    else:
        model = tr.Gemma2ForCausalLM(tr.Gemma2Config(**kw, final_logit_softcapping=5.0)).eval()
    ids = list(range(10, 40))
    h = S.Head(model)
    assert (h.cap == 5.0) == (family == "gemma")
    lp, nat = h(ids)
    assert torch.allclose(lp, torch.log_softmax(nat, -1), atol=1e-5)
    h = S.Head(model.to(torch.bfloat16))
    a, nat = h(ids)
    assert a.dtype == torch.float32 and torch.equal(a, h(ids)[0])
    assert (a - torch.log_softmax(nat, -1)).abs().max() < 0.2


def test_report_states_the_arithmetic(tmp_path):
    p = tmp_path / "start.json"
    w = lambda d: p.write_text(json.dumps(d)) and A.arithmetic_words(p)  # noqa: E731
    assert w({"main_dtype": "float32", "readout": {}}) == "float32 throughout"
    assert "NOT compared" in w({"main_dtype": "bfloat16", "readout": {"float32_noise_nats": None}})
    assert "out of memory" in w({"main_dtype": "bfloat16", "readout": {"float32_noise_nats": {"error": "out of memory in float32"}}})
    assert "+2.000" in w({"main_dtype": "bfloat16", "readout": {"float32_noise_nats": {"contrast_mean_by_line": {"A": 2.0, "B": -2.0}}}})
