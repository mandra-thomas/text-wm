"""X34 v2 tail-gap item builder (wf.research.x34v2.items): structure, labels, the text-side class check with planted
errors, the prompt format and the seed partition. CPU only, about 25 s (a small dry build)."""
import functools

import pytest

pytest.importorskip("minigrid")

from wf.research.x34 import babyai as B  # noqa: E402
from wf.research.x34 import prompts as P  # noqa: E402
from wf.research.x34v2 import items as I  # noqa: E402

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


@functools.lru_cache(maxsize=1)
def _build():
    return I.build("BabyAI-PutNextLocal-v0", 6, I.DRY_SEED_OFFSET + 1000, "test", max_worlds=600)


def test_every_class_is_filled_and_labels_follow_references():
    res = _build()
    assert all(res["filled"][c] == 6 for c in ("u", "i0", "i1"))
    assert res["filled"]["n0"] + sum(res["n0_pattern_shortfall"].values()) == 6  # N0 short only by reported keys
    assert res["reasons"].get("settled_label_differs_from_reference", 0) == 0
    for r in res["records"]:
        assert r["label_success"] == r["engine_pickup_lifts_x"]
        if r["item_set"] == "u":
            assert 0 < r["reference_p"] < 1
            assert abs(I._logit(r["reference_p"]) - I._logit(r["reference_p_aligned_mission"])) <= I.LOGIT_TOL
            assert abs(I._logit(r["reference_p"]) - I._logit(r["reference_p_swapped_mission"])) <= I.LOGIT_TOL
            assert abs(I._logit(r["reference_p"]) - I._logit(r["reference_p_rule_free"])) <= I.NAIVE_LOGIT_TOL
            assert r["reference_se"] / (r["reference_p"] * (1 - r["reference_p"])) <= I.LOGIT_SE_MAX
        else:
            assert r["reference_p"] == float(r["item_set"] == "i1") == float(r["label_success"])


def test_tail_structure_and_mentions_are_matched():
    for r in _build()["records"]:
        first = r["history_text"].split("\n")[0]
        assert first.startswith(I.HEADER_PREFIX)
        assert all(f"a {n}" in first for n in (r["goal_object"], r["swapped_goal_object"], r["partner_object"]))
        assert "step" not in first  # the notes line gives no position
        steps = I.strip_header(r["history_text"]).split("\n")[2:]
        replies = steps[1::2]
        assert replies[-I.TAIL:] == [I.UNRECORDED] * I.TAIL
        assert I.UNRECORDED not in replies[:-I.TAIL]
        x, z = r["goal_object"], r["swapped_goal_object"]
        assert not set(x.split()) & set(z.split())
        body = "\n".join(I.strip_header(r["history_text"]).split("\n")[:1] + steps)
        if r["item_set"] in ("u", "n0"):
            assert x not in body and z not in body          # neither named in the history
        else:
            assert x in body and z in body                  # both named
        assert r["partner_object"] in body                  # Y is always a seen object


def test_text_class_agrees_and_catches_planted_errors():
    recs = _build()["records"]
    for r in recs:
        assert I.text_class(r["history_text"], r["goal_object"]) == r["item_set"]
    u = next(r for r in recs if r["item_set"] == "u")
    # planted: reveal the front cell holding X by recording the last reply as a view with X 1 step forward
    lines = u["history_text"].split("\n")
    assert lines[-1] == I.UNRECORDED
    lines[-1] = f"You see a {u['goal_object']} 1 step forward."
    assert I.text_class("\n".join(lines), u["goal_object"]) == "i1"
    # planted: an unrecorded move into a cell the text never showed makes the pose ambiguous
    amb = "\n".join(["You see nothing.", "Your task is to: explore the room.", "> turn left", I.UNRECORDED,
                     "> turn left", I.UNRECORDED, "> go forward", I.UNRECORDED])
    assert I.text_reading(amb)["ambiguous"]


def test_prompts_differ_only_in_the_task_line_and_keep_v1_format():
    fs = {"babyai": P.load_fewshot(ROOT / "wf" / "research" / "x34" / "fewshot_x4.json")[0]}
    for r in _build()["records"]:
        assert P.only_task_line_differs(None, r, fs)
        m = P.messages(None, r, "yn_absent", fs)
        assert m[0]["content"] == B.system_text()          # v1's system text, unchanged
        assert r["history_text"].split("\n")[2] == r["task_line"]
        assert P.readout(r, "aligned") == ("pair", f"You pick up the {r['goal_object']}.", B.NOOP)


def test_seed_partition():
    with pytest.raises(ValueError):
        I.check_v2_seeds(I.DRY_SEED_OFFSET, 10, "x34v2")       # evaluation tag outside its span
    with pytest.raises(ValueError):
        I.check_v2_seeds(I.V2_SEED_OFFSET, 10, "dry")          # dry tag inside the evaluation span
    with pytest.raises(ValueError):
        I.build("BabyAI-PutNextS7N4-v0", 1, I.DRY_SEED_OFFSET, "dry", max_worlds=1)
    I.check_v2_seeds(I.V2_SEED_OFFSET, 3000, "x34v2")
    assert I.V2_SEED_OFFSET + I.V2_SEED_SPAN <= I.DRY_SEED_OFFSET < I.VALIDATION_SEED_OFFSET


def test_no_wall_fronts_and_matched_flags():
    recs = _build()["records"]
    for r in recs:
        if r["item_set"] in ("n0", "i0"):
            assert r["front_content"] == "floor"
        if r["item_set"] == "u":
            assert isinstance(r["n0_matched"], bool)
    n_unmatched = sum(not r["n0_matched"] for r in recs if r["item_set"] == "u")
    assert n_unmatched == sum(_build()["n0_pattern_shortfall"].values())


def test_partner_object_never_next_to_front_in_any_class():
    """One log-only rule for Y in every class (implementation review I2), read from the text alone."""
    for r in _build()["records"]:
        tr = I.text_reading(r["history_text"])
        f = tr["front"]
        ys = [c for c, n in tr["objects"].items() if n == r["partner_object"]]
        assert ys and all(abs(c[0] - f[0]) + abs(c[1] - f[1]) != 1 for c in ys)


def test_report_calibration_fields():
    rep = I.report(_build()["records"])
    assert set(rep) >= {"u", "i0", "i1"}
    assert rep["u"]["n"] == 6 and "calibration_z" in rep["u"]


def test_n0_matched_to_u_on_tail_actions():
    import collections

    recs = _build()["records"]
    pat = lambda c: collections.Counter(I.match_key(r) for r in recs if r["item_set"] == c)  # noqa: E731
    assert all(pat("n0")[k] <= c for k, c in pat("u").items()) and set(pat("n0")) <= set(pat("u"))
    short = _build()["n0_pattern_shortfall"]
    assert sum(pat("u").values()) - sum(pat("n0").values()) == sum(short.values())
    assert len({r["world_seed"] for r in recs if r["item_set"] == "n0"}) == sum(pat("n0").values())
