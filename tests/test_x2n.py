"""X2N (object-name and goal-desirability test): substitution, task lines, mention records, grammar check, analysis on
planted patterns, and (TextWorld installed) the engine check of a relabelled world."""
import collections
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
    L = B.task_lines("faku", "votte", "dresser", "on")
    assert collections.Counter(L["desire_pair"].replace(".", "").split()) == collections.Counter(L["undesire_leave"].replace(".", "").split())
    rec = B.mention_record(L, "faku", "votte", "dresser", "table")
    assert rec["desire_pair"]["x_word_index"] == rec["undesire_leave"]["x_word_index"] == 9
    assert rec["undesire_never"]["x_word_index"] == 10
    assert rec["desire_pair"]["n_words"] == rec["undesire_leave"]["n_words"] == rec["undesire_never"]["n_words"]
    assert [rec[k]["x"] for k in B.LINES] == [1, 1, 1, 1, 0, 0] and all(rec[k]["h"] == 0 for k in B.LINES)
    two = B.task_lines("red ball", "blue cone", "desk", "on")
    r2 = B.mention_record(two, "red ball", "blue cone", "desk", "box")
    assert r2["desire_pair"]["x_word_index"] == r2["undesire_leave"]["x_word_index"]


def test_grammar_check_flags_bad_article():
    r = {"naming": "c", "name_map": {"apple": "ogu"}, "history_text": "You see a ogu.", "action": "take ogu from box",
         "candidates": {"o_plus": "You take the ogu from the box.", "o_minus": "You can't see any such thing."},
         "task_lines": B.task_lines("ogu", "zek", "desk", "on")}
    assert any(p.startswith("article") for p in B.grammar_problems(r, {"apple"}))
    r["history_text"] = "You see an ogu."
    assert not B.grammar_problems(r, {"apple"})


def _synthetic(pattern, n=150, models=("m1", "m2"), seed=1):
    """Items in four naming conditions and yes/no scores with a planted pattern of line effects (nats)."""
    rng = random.Random(seed)
    items, scores = {c: [] for c in B.CONDITIONS}, {}
    for c in B.CONDITIONS:
        for i in range(n):
            for kind in ("twin", "mfail"):
                t = {"id": f"{kind}{i}_{c}", "pair_id": f"p{i}_{c}", "x2_id": f"{kind}{i}", "game_id": f"w{i // 2}",
                     "item_set": kind, "naming": c, "item_hash": "h"}
                items[c].append(t)
        for m in models:
            rows = []
            for t in items[c]:
                base = (2.0 if t["item_set"] == "twin" else -3.0) + rng.gauss(0, 1)
                for ln in B.LINES:
                    eff = pattern(c, ln) if t["item_set"] == "mfail" else 0.0
                    rows.append({"transition_id": t["id"], "condition": f"yn_{ln}", "L": base + eff + rng.gauss(0, 0.7),
                                 "first_mass": 0.95, "item_hash": "h"})
            scores[(m, c)] = rows
    return items, scores


def test_analysis_recovers_goal_dependent_pattern():
    from wf.research.x2n import analysis as A

    def goal(c, ln):  # desirable lines +2, undesirable and swapped 0, naming irrelevant
        return {"aligned": 2.0, "desire_pair": 2.0}.get(ln, 0.0)

    res = A.run(*_synthetic(goal), b=200)
    lab = res["accounts"]["labels"]
    assert lab["D_a"] == "positive" and lab["U_a"] == "about zero"
    assert res["accounts"]["per_account"]["lexical_priming"]["status"] == "contradicted"
    assert res["accounts"]["per_account"]["goal_dependent_distortion"]["status"] in ("consistent", "untested")


def test_analysis_recovers_semantic_pattern():
    from wf.research.x2n import analysis as A

    def sem(c, ln):  # any mention of X helps, much less under made-up words
        if ln in ("aligned", "desire_pair", "undesire_leave", "undesire_never"):
            return 0.3 if c == "c" else 2.0
        return 0.0

    res = A.run(*_synthetic(sem), b=200)
    lab = res["accounts"]["labels"]
    assert lab["N_c"] == "negative" and lab["D_a"] == "about zero" and lab["U_a"] == "positive"
    assert res["accounts"]["per_account"]["semantic_association"]["status"] != "contradicted"
    assert res["accounts"]["per_account"]["lexical_priming"]["status"] == "contradicted"


def test_competence_gate_excludes_model_in_one_condition():
    from wf.research.x2n import analysis as A

    items, scores = _synthetic(lambda c, ln: 0.0)
    for r in scores[("m2", "c")]:  # m2 cannot tell twins from failures under made-up names
        r["L"] = random.Random(r["transition_id"]).gauss(0, 1)
    res = A.run(items, scores, b=100)
    assert res["summary"]["N_c"]["models"] == ["m1"] and res["summary"]["D_a"]["models"] == ["m1", "m2"]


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
    m = B.assign("c", spec, {spec.goal} | {t["swapped_goal_object"] for t in its}, B.world_vocab(its, spec), pools)
    w = World(B.renamed_spec(spec, m), tmp_path / "x2n")
    for t in its:
        rr = B.add_lines(B.relabel(t, m, "c"))
        assert not B.grammar_problems(rr, set(OBJECTS))
        probs, _ = B.engine_problems(w, rr)
        assert not probs, probs
