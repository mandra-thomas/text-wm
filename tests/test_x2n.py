"""X2N (object-name and goal-desirability test): substitution, task lines, mention records, grammar check, analysis on
planted patterns, and (TextWorld installed) the engine check of a relabelled world."""
import collections
import json
import random

import pytest

from wf.research.x2n import build as B


def test_substitute_whole_words_articles_simultaneous():
    m = {"apple": "slipper", "pen": "apple", "hat": "egg"}
    s = "You see an apple, a pen and a hat. The pencil is open. An apple."
    out = B.substitute(s, m)
    assert out == "You see a slipper, an apple and an egg. The pencil is open. A slipper."
    assert B.substitute("a apple", {"apple": "apple"}) == "a apple"  # identity map: untouched


def test_task_lines_pairs_share_words_and_x_position():
    L = B.task_lines("faku", "votte", "dresser", "on", "lotlu")
    strip = lambda t: collections.Counter(t.replace(".", "").split())
    assert strip(L["desire_pair"]) == strip(L["undesire_leave"])
    rec = B.mention_record(L, "faku", "votte", "dresser", "table", "lotlu")
    assert rec["desire_pair"]["x_word_index"] == rec["undesire_leave"]["x_word_index"] == 9
    assert rec["undesire_never"]["x_word_index"] == 10
    assert rec["desire_pair"]["n_words"] == rec["undesire_leave"]["n_words"] == rec["undesire_never"]["n_words"]
    assert rec["control_w"]["n_words"] == rec["undesire_leave"]["n_words"]
    assert [rec[k]["x"] for k in B.LINES] == [1, 1, 1, 1, 0, 0, 0]
    assert [rec[k]["w"] for k in B.LINES] == [0, 0, 0, 0, 1, 0, 0] and all(rec[k]["h"] == 0 for k in B.LINES)
    two = B.task_lines("red ball", "blue cone", "desk", "on", "grey disc")
    r2 = B.mention_record(two, "red ball", "blue cone", "desk", "box", "grey disc")
    assert r2["desire_pair"]["x_word_index"] == r2["undesire_leave"]["x_word_index"]


def test_grammar_check_flags_bad_article():
    r = {"naming": "c", "name_map": {"apple": "ogu"}, "history_text": "You see a ogu.", "action": "take ogu from box",
         "candidates": {"o_plus": "You take the ogu from the box.", "o_minus": "You can't see any such thing."},
         "task_lines": B.task_lines("ogu", "zek", "desk", "on", "bim")}
    assert any(p.startswith("article") for p in B.grammar_problems(r, {"apple"}))
    r["history_text"] = "You see an ogu."
    assert not B.grammar_problems(r, {"apple"})


def _synthetic(pattern, n=200, models=("m1", "m2"), seed=1, n_names=40):
    """Items in four naming conditions and yes/no scores with a planted pattern of line effects (nats). Names recur
    (n_names per role and condition), as in the real items."""
    rng = random.Random(seed)
    items, scores = {c: [] for c in B.CONDITIONS}, {}
    for c in B.CONDITIONS:
        for i in range(n):
            for kind in ("twin", "mfail"):
                items[c].append({"id": f"{kind}{i}_{c}", "pair_id": f"p{i}_{c}", "x2_id": f"{kind}{i}", "game_id": f"w{i // 2}",
                                 "item_set": kind, "naming": c, "item_hash": "h", "goal_object": f"{c}x{i % n_names}",
                                 "swapped_goal_object": f"{c}z{(i * 7) % n_names}", "control_object": f"{c}w{(i * 3) % n_names}",
                                 "fewshot_overlap": ["goal_object"] if (c == "a" and i % 3 == 0) else []})
        for m in models:
            rows = []
            for t in items[c]:
                base = (2.0 if t["item_set"] == "twin" else -3.0) + rng.gauss(0, 1)
                for ln in B.LINES:
                    eff = pattern(c, ln) if t["item_set"] == "mfail" else 0.0
                    rows.append({"transition_id": t["id"], "condition": f"yn_{ln}", "L": base + eff + rng.gauss(0, 0.5),
                                 "first_mass": 0.95, "item_hash": "h"})
            scores[(m, c)] = rows
    return items, scores


def _goal(c, ln):  # desirable lines +2; undesirable lines, the control and the swapped line 0; names irrelevant
    return {"aligned": 2.0, "desire_pair": 2.0}.get(ln, 0.0)


def test_analysis_recovers_goal_dependent_pattern():
    from wf.research.x2n import analysis as A

    res = A.run(*_synthetic(_goal), b=200)
    lab = res["accounts"]["labels"]
    assert res["G_a"]["positive"] and lab == {"D_a": "positive", "U_a": "about zero", "Ng_a": "about zero",
                                              "N_c": "about zero", "N_d": "about zero"}, lab
    st = {k: v["status"] for k, v in res["accounts"]["per_account"].items()}
    assert st["goal_dependent_distortion"] == "consistent" and st["verb_frame_or_failed_negation"] == "contradicted"
    assert res["accounts"]["reading"].startswith("consistent with goal_dependent_distortion")
    assert res["sensitivity"]["leave_one_name_out"]["D_a"]["robust"]
    assert res["bridge_reading"].startswith("bridge holds")


def test_analysis_recovers_verb_frame_pattern():
    from wf.research.x2n import analysis as A

    vf = lambda c, ln: {"aligned": 2.0, "desire_pair": 2.0, "undesire_never": 2.0}.get(ln, 0.0)
    res = A.run(*_synthetic(vf), b=200)
    assert res["accounts"]["labels"]["Ng_a"] == "positive"
    assert res["accounts"]["reading"].startswith("consistent with verb_frame_or_failed_negation")


def test_analysis_recovers_semantic_pattern():
    from wf.research.x2n import analysis as A

    def sem(c, ln):  # any mention of X helps, much less under made-up words
        if ln in ("aligned", "desire_pair", "undesire_leave", "undesire_never"):
            return 0.3 if c == "c" else 2.0
        return 0.0

    res = A.run(*_synthetic(sem), b=200)
    lab = res["accounts"]["labels"]
    assert lab["N_c"] == "negative" and lab["D_a"] == "about zero" and lab["U_a"] == "positive", lab
    assert res["accounts"]["per_account"]["semantic_association"]["status"] == "consistent"
    assert res["accounts"]["per_account"]["lexical_priming"]["status"] == "contradicted"


def test_nothing_to_decompose_when_goal_effect_is_null():
    from wf.research.x2n import analysis as A

    res = A.run(*_synthetic(lambda c, ln: 0.0), b=100)
    assert not res["G_a"]["positive"] and res["accounts"]["reading"].startswith("nothing to decompose")


def test_budget_cuts_keep_the_confirmatory_model_set():
    """Review X2N, B1: cut 1 (drop the negated line in b, c and d) and cut 2 (score d on half the worlds) leave the
    gate and the confirmatory model set intact."""
    from wf.research.x2n import analysis as A

    items, scores = _synthetic(_goal)
    s1 = {k: ([r for r in v if r["condition"] != "yn_undesire_never"] if k[1] != "a" else v) for k, v in scores.items()}
    r1 = A.run(items, s1, b=100)
    assert r1["models_competent_in_all_namings"] == ["m1", "m2"]
    assert all(r1["summary"][k]["models"] == ["m1", "m2"] for k in A.PRIMARY)
    half = {t["id"] for t in items["d"] if int(t["game_id"][1:]) % 2 == 0}
    s2 = {k: ([r for r in v if r["transition_id"] in half] if k[1] == "d" else v) for k, v in scores.items()}
    it2 = {**items, "d": [t for t in items["d"] if t["id"] in half]}
    r2 = A.run(it2, s2, b=100)
    assert r2["summary"]["N_d"]["models"] == ["m1", "m2"] and r2["summary"]["D_a"]["models"] == ["m1", "m2"]
    assert r2["summary"]["N_d"]["per_model"]["m1"]["n"] < r2["summary"]["N_c"]["per_model"]["m1"]["n"]


def test_competence_gate_excludes_model_from_confirmatory_set():
    from wf.research.x2n import analysis as A

    items, scores = _synthetic(_goal)
    for r in scores[("m2", "c")]:  # m2 cannot tell twins from failures under made-up names
        r["L"] = random.Random(r["transition_id"]).gauss(0, 1)
    res = A.run(items, scores, b=100)
    assert res["models_competent_in_all_namings"] == ["m1"] and res["summary"]["D_a"]["models"] == ["m1"]
    assert res["competence_lost_under_renaming"]["m2"] == ["c"]
    assert res["summary"]["N_c|models_competent_in_a"]["models"] == ["m1", "m2"]


def test_frozen_check_refuses_mismatch(tmp_path, monkeypatch):
    from wf.research.x2n import frozen

    for n in B.CONDITIONS:
        (tmp_path / f"items_x2n_{n}.jsonl").write_text(n); (tmp_path / f"fewshot_x2n_{n}.json").write_text(n * 2)
    sha = frozen.actual(tmp_path)
    for n in B.CONDITIONS:
        (tmp_path / f"items_x2n_{n}.sha256").write_text(sha[n]["items"]); (tmp_path / f"fewshot_x2n_{n}.sha256").write_text(sha[n]["fewshot"])
    p = tmp_path / "frozen.json"
    monkeypatch.setattr(frozen, "PATH", p)
    p.write_text(json.dumps({"sha256": sha}))
    assert frozen.check_files(tmp_path) == sha
    (tmp_path / "items_x2n_c.jsonl").write_text("changed")
    with pytest.raises(SystemExit):
        frozen.check_files(tmp_path)


def test_engine_check_of_relabelled_world(tmp_path):
    pytest.importorskip("textworld", reason="TextWorld engine not installed")
    from wf.research.x2.items import build_world
    from wf.research.x2.world import OBJECTS, World, make_world

    r = build_world(1, tmp_path / "x2")
    its = [t for t in r["items"] if t["item_set"] in ("twin", "mfail")]
    spec = make_world(1, "test")
    pools = {"matched": {"c": ["gelo", "votte", "lotlu", "nilo", "detdi"]},
             "pools": {"c_madeup": ["gelo", "votte", "lotlu", "nilo", "detdi", "morba", "terke", "sagip", "livip",
                                    "megal", "doka", "rogi"]}}
    pairs = collections.defaultdict(dict)
    for t in its:
        pairs[t["pair_id"]][t["item_set"]] = t
    wof = {p: B.choose_w(v["twin"], v["mfail"], spec, random.Random(p)) for p, v in pairs.items()}
    keys = {spec.goal} | {t["swapped_goal_object"] for t in its} | {w for w, _ in wof.values()}
    m = B.assign("c", spec, keys, B.world_vocab(its, spec), pools)
    w = World(B.renamed_spec(spec, m), tmp_path / "x2n")
    for t in its:
        rr = B.add_lines(B.relabel(t, m, "c", *wof[t["pair_id"]]))
        assert not B.grammar_problems(rr, set(OBJECTS))
        probs, _ = B.engine_problems(w, rr)
        assert not probs, probs


def test_exploratory_extras_run():
    from wf.research.x2n import analysis as A

    items, scores = _synthetic(_goal, models=("mistral-7b-v0.3", "m2"))
    res = A.run(items, scores, b=50)
    ex = A.extras(res, items, scores, {"token_counts": {"mistral-7b-v0.3": {}}},
                  {"x_position_mismatch_mfail_x2_ids": {"mistral-7b-v0.3": ["mfail0", "mfail1"]}}, None)
    assert ex["mistral_D_a_position_matched"]["n_items"] == 198
    assert ex["mistral_N_d_two_token_names_only"]["n_items"] == 0
