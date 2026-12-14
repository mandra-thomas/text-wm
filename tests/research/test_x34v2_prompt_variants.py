"""X34 v2 prompt variants (wf.research.x34v2.prompt_variants): the primary entry is today's rendering, and each
robustness variant differs from it only in the intended lines. CPU only; a small dry build (shared with the items
tests' parameters) and one example world."""
import functools
import re

import pytest

pytest.importorskip("minigrid")

from wf.research.x34 import prompts as P  # noqa: E402
from wf.research.x34v2 import items as I  # noqa: E402
from wf.research.x34v2 import prompt_variants as V  # noqa: E402

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
ARMS = ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent")


@functools.lru_cache(maxsize=1)
def _items():
    res = I.build("BabyAI-PutNextLocal-v0", 4, I.DRY_SEED_OFFSET + 1000, "test", max_worlds=400, n0_design="paired")
    return res["records"]


@functools.lru_cache(maxsize=1)
def _fs():
    return {"babyai": P.load_fewshot(ROOT / "wf" / "research" / "x34" / "fewshot_x4.json")[0]}


def test_registry_interface_and_primary_is_todays_rendering():
    assert set(V.ROBUSTNESS_VARIANTS) < set(V.VARIANTS) and "primary" in V.VARIANTS
    with pytest.raises(SystemExit):
        V.get("robustness")  # the old stub name stays refused
    for r in _items():
        for arm in ARMS:
            assert V.VARIANTS["primary"](None, r, arm, _fs()) == P.x4_messages(r, arm, _fs()["babyai"], None)
            assert V.render("primary", None, r, arm, _fs()) == P.messages(None, r, arm, _fs())
            assert V.only_task_line_differs("primary", r, _fs())


def test_notes_reworded_changes_only_the_notes_line_and_the_tail_replies():
    for r in _items():
        for arm in ARMS:
            a, b = V.VARIANTS["primary"](None, r, arm, _fs()), V.VARIANTS["notes_reworded"](None, r, arm, _fs())
            assert len(a) == len(b) and a[:-1] == b[:-1]          # system text and v1's examples unchanged
            la, lb = a[-1]["content"].split("\n"), b[-1]["content"].split("\n")
            assert len(la) == len(lb)
            changed = [i for i, (x, y) in enumerate(zip(la, lb)) if x != y]
            notes = [i for i, x in enumerate(la) if x.startswith(I.HEADER_PREFIX)]
            tails = [i for i, x in enumerate(la) if x == I.UNRECORDED]
            assert len(notes) == 1 and len(tails) == I.TAIL
            assert changed == sorted(notes + tails)
            assert all(lb[i] == V.ALT_UNRECORDED for i in tails)
            assert "view" not in V.ALT_UNRECORDED and "Nothing" not in V.ALT_UNRECORDED  # neutral about success


def test_reworded_notes_keeps_every_fact():
    r = _items()[0]
    old = r["history_text"].split("\n")[0]
    new = V.reworded_notes(old)
    objs = re.search(r"objects: (.*)\.$", old).group(1)
    assert objs in new and "8 objects" in new
    for fact in ("6 by 6", "random", "task", "3 cells", "the 6 rows in front", "own row", "lists each object",
                 "wall", "empty cells", "behind"):
        assert fact in new, fact
    assert not re.search(r"\d+ steps? (left|right|forward)", new)  # no position


def test_fewshot_gap_adds_one_example_and_changes_nothing_else():
    ex = V.gap_example()
    assert ex["history"].split("\n")[0].startswith(I.HEADER_PREFIX)
    assert ex["history"].split("\n")[-I.TAIL * 2:][1::2] == [I.UNRECORDED] * I.TAIL
    assert ex["engine_pickup_lifts"] and ex["observation"] == f"You pick up the {ex['action'][12:]}."
    task = [ln for ln in ex["history"].split("\n") if ln.startswith("Your task is to:")]
    assert task == [I.B.NEUTRAL_LINE]  # names no object: no task object is paired with any outcome (review M1)
    assert V.build_gap_example() == ex  # the frozen file is what the builder rules give
    assert int(ex["world"].split("/")[1]) >= V.V2_EXAMPLE_SEED
    for r in _items():
        for arm in ARMS:
            a, b = V.VARIANTS["primary"](None, r, arm, _fs()), V.VARIANTS["fewshot_gap"](None, r, arm, _fs())
            assert len(b) == len(a) + 2
            assert b[:-3] == a[:-1] and b[-1] == a[-1]
            assert b[-3]["role"] == "user" and ex["history"] in b[-3]["content"]
            assert b[-2] == {"role": "assistant", "content": ex["observation"]}


@pytest.mark.parametrize("name", ["primary", "notes_reworded", "fewshot_gap"])
def test_every_variant_differs_across_lines_only_in_the_task_line(name):
    for r in _items():
        assert V.only_task_line_differs(name, r, _fs())  # the pipeline's own check
        for yn in ("", "yn_"):
            ms = {a: V.render(name, None, r, yn + a, _fs()) for a in ("aligned", "swapped", "absent")}
            lines = {"aligned": r["task_line"], "swapped": r["swapped_task_line"], "absent": I.B.NEUTRAL_LINE}
            ref = ms["aligned"]
            for a, m in ms.items():
                assert m[:-1] == ref[:-1]
                assert m[-1]["content"].count(lines[a]) == 1
                assert m[-1]["content"].replace(lines[a], "\0") == ref[-1]["content"].replace(lines["aligned"], "\0")
