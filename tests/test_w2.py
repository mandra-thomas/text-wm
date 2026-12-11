"""W2 unit tests (run on ICE in the train environment by pace/W2_check.sbatch; no GPU, no model weights)."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from wf.research.w2 import analysis as W  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import lines as L  # noqa: E402


# --- task lines -----------------------------------------------------------------------------------------------

LINES = ["put a clean soapbar in countertop.", "put two soapbottle in toilet.", "put some keychain on armchair.",
         "heat some mug and put it in coffeemachine.", "find two statue and put them in sidetable.",
         "look at pillow under the desklamp.", "examine the pen with the desklamp.", "put a hot cup in fridge."]


def test_transforms():
    for s in LINES:
        line = L.PREFIX + s
        o, r = L.parse(line)
        assert o in L.OBJECTS and r in L.TARGETS
        of = L.objfree(line)
        assert o not in of.split() and "object" in of and r in of
        sy = L.symbolic(line)
        assert o not in sy and r not in sy and L.CODEBOOK[o] in sy and L.CODEBOOK[r] in sy
        assert sy.startswith(L.PREFIX)
    with pytest.raises(ValueError):
        L.parse("Your task is to: dance.")


def test_codebook():
    names = L.OBJECTS + L.TARGETS
    assert set(L.CODEBOOK) == set(names)
    codes = list(L.CODEBOOK.values())
    assert len(set(codes)) == len(codes)
    for c in codes:
        assert not any(c in n or n in c for n in names)
        assert not any(c != d and (d.startswith(c)) for d in codes)
    # stable across processes (no hash randomization)
    import subprocess

    out = subprocess.run([sys.executable, "-c", "from wf.research.w2.lines import CODEBOOK; import json; print(json.dumps(CODEBOOK))"],
                         capture_output=True, text=True, cwd=ROOT).stdout
    assert json.loads(out) == L.CODEBOOK


def test_strip_task_line():
    fo = "You are in the middle of a room. Looking quickly around you, you see a bed 1.\nYour task is to: put a pen in desk."
    assert L.strip_task_line(fo) == fo.split("\n")[0]
    with pytest.raises(ValueError):
        L.strip_task_line("x\ny\nYour task is to: z.")


# --- data -----------------------------------------------------------------------------------------------------


class FakeTok:
    bos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 250 + 2 for c in text]}


def _trajs(n=12):
    out = []
    objs = ["apple", "mug", "pen"]
    for k in range(n):
        o = objs[k % 3]
        line = f"Your task is to: put a {o} in desk."
        steps = [{"action": "go to desk 1", "obs": f"You arrive at desk 1. On the desk 1, you see a {o} {k}.",
                  "action_type": "go to", "fail": False, "context_determined": False},
                 {"action": f"take {o} 1 from desk 1", "obs": "Nothing happens." if k % 2 else f"You pick up the {o} 1 from the desk 1.",
                  "action_type": "take", "fail": bool(k % 2), "context_determined": True}]
        out.append({"id": f"t{k}", "game_id": f"train/{k}", "split": "train", "policy": "P_eps0.2", "k": 0,
                    "task_line": line, "first_obs": f"You are in a room. You see a desk 1.\n{line}", "goal_object": o,
                    "target": "desk", "steps": steps, "n_steps": 2})
    return out


def test_format_permutation():
    from wf.research.w2 import data as D

    tr = _trajs(30)
    src = D.format_permutation(tr, seed=3)
    slots = {(i, k) for i, e in enumerate(tr) for k in range(len(e["steps"]))}
    assert set(src) == slots and sorted(src.values()) == sorted(slots)  # a permutation
    for (i, k), (a, b) in src.items():
        assert tr[i]["steps"][k]["action_type"] == tr[a]["steps"][b]["action_type"]
    assert src != {s: s for s in slots}
    assert src == D.format_permutation(tr, seed=3) and src != D.format_permutation(tr, seed=4)


def test_arm_rows_and_plan():
    from wf.research.wmformat import Encoder
    from wf.research.w2 import data as D

    tr = _trajs(30)
    weights = {"take|det": {"fail": 2.0, "succ": 0.5}, "go to|undet": {"succ": 1.0}}
    enc = Encoder(FakeTok())
    nat = D.arm_rows(tr, "N", 1, tr, weights)
    budget = {"EPOCHS": 2, "TOKENS_PER_STEP": 400, "B_STEPS": 10}
    n, groups = D.step_plan(enc, tr, 1, tr, weights, budget)
    assert len(groups) == n and all(g for g in groups)
    obs_nat = Counter((t, w) for (s, ws) in nat for (kind, t), w in zip([x for x in s if x[0] == "obs"], ws))
    for arm in D.ARMS:
        rows = D.arm_rows(tr, arm, 1, tr, weights)
        for (s, w), (s0, w0), e in zip(rows, nat, tr):
            if arm == "F":
                assert [x for x in s if x[0] == "ctx"] == [x for x in s0 if x[0] == "ctx"]
            else:
                assert s[1:] == s0[1:] and w == w0
            first = s[0][1]
            if arm == "X":
                assert "Your task is to" not in first
            elif arm == "C":
                assert first.endswith(L.CONSTANT_LINE)
            elif arm == "O":
                assert "put a object in desk" in first
            elif arm == "Y":
                assert L.CODEBOOK[e["goal_object"]] in first and e["goal_object"] not in first.split("\n")[1]
            elif arm in ("N", "F"):
                assert first == e["first_obs"]
        if arm == "F":  # the same observation texts with their own weights
            got = Counter((t, w) for (s, ws) in rows for (kind, t), w in zip([x for x in s if x[0] == "obs"], ws))
            assert got == obs_nat
    # randomized lines: A's draw, reproducible
    r1 = D.arm_rows(tr, "R", 1, tr, weights)
    r2 = D.arm_rows(tr, "R", 1, tr, weights)
    assert [x[0][0] for x in r1] == [x[0][0] for x in r2]
    assert any(x[0][0] != y[0][0] for x, y in zip(r1, nat))


# --- checkpoints, plan ----------------------------------------------------------------------------------------


def test_ckpt_steps():
    s = K.ckpt_steps(174)
    assert s[0] == 2 and s[-1] == 174 and s == sorted(set(s))
    assert {round(174 * k / 7) for k in range(1, 7)} <= set(s)  # A2's curve steps
    assert set(K.EARLY_STEPS) <= set(s)
    assert K.saved_adapter_steps(174) == [6, 18, 87]
    assert K.ckpt_steps(4) == [1, 2, 3, 4]


def test_jobs_file():
    jobs = json.loads((ROOT / "pace" / "W2_jobs.json").read_text())
    from wf.research.w2 import data as D

    seen = []
    for j in jobs.values():
        assert j["hours"] > 0
        for r in j["runs"]:
            bb, arm, seed = r.split(":")
            assert bb in K.BACKBONES and arm in D.ARMS and int(seed) >= 1
            seen.append(r)
    assert len(seen) == len(set(seen))
    assert {f"olmo2-1b:{a}:{s}" for a in K.SCREEN_ARMS for s in K.SEEDS_SCREEN} <= set(seen)
    assert f"olmo2-7b:{K.ANCHOR_7B[0]}:{K.ANCHOR_7B[1]}" in seen
    assert {f"olmo2-1b:{a}:{s}" for a in K.E1_ARMS for s in K.SEEDS_E1} <= set(seen)


# --- statistics -----------------------------------------------------------------------------------------------


def test_fieller_matches_direct_inversion():
    num, den = [0.4, 0.55, 0.3, 0.5, 0.45], [4.0, 4.4, 3.7, 4.1, 3.9]
    iv = W.fieller(num, den, 0.95)
    assert iv["bounded"] and abs(iv["est"] - sum(num) / sum(den)) < 1e-12
    q = W.tq(0.975, 4)

    def t_of(c):
        z = [a - c * b for a, b in zip(num, den)]
        m = sum(z) / 5
        sd = (sum((x - m) ** 2 for x in z) / 4) ** 0.5
        return abs(m / (sd / 5 ** 0.5))

    for b in (iv["lo"], iv["hi"]):
        assert abs(t_of(b) - q) < 1e-6
    assert not W.fieller([0.1, -0.2, 0.3], [0.5, -0.6, 0.2], 0.95)["bounded"]


def test_readings():
    R = W.reading
    assert R({"bounded": True, "lo": -0.05, "hi": 0.08}) == "none"
    assert R({"bounded": True, "lo": 0.2, "hi": 0.6}) == "partial"
    assert R({"bounded": True, "lo": 0.95, "hi": 1.1}) == "near all"
    assert R({"bounded": True, "lo": 0.2, "hi": 1.2}) == "material, size not determined"
    assert R({"bounded": True, "lo": -0.1, "hi": 0.5}) == "at most partial"
    assert R({"bounded": True, "lo": -0.1, "hi": 1.2}) == "not determined"
    assert R({"bounded": False}) == "not determined"
    h = W.holm({"a": 0.01, "b": 0.04, "c": None})
    assert h["a"] == pytest.approx(0.02) and h["b"] == pytest.approx(0.04) and h["c"] is None


def test_planted_readings():
    import W2_analysis

    assert W2_analysis.planted() == 0


def test_report_runs_on_planted(tmp_path):
    import W2_analysis

    m = W2_analysis.plant(tmp_path, {"N": 4.0, "F": 0.1, "X": 1.0, "Y": 0.5}, {"Y": 2.0, "N": 0.0}, {"Y": 1.0},
                          {a: (1, 2, 3, 4) for a in ("N", "X", "Y", "F")})
    txt = W2_analysis.report(m)
    assert "Primary readings (confirmatory)" in txt and "absent task line" in txt
    assert math.isfinite(m["primary"]["X"]["interval"]["est"])
