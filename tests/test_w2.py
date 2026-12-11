"""W2 unit tests (run on ICE in the train environment by pace/W2_check.sbatch; no GPU, no model weights)."""
from __future__ import annotations

import json
import math
import sys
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


def test_blind_loss():
    """The format-only control's loss: first token of each observation scored as a group, everything else as A."""
    import torch
    import torch.nn.functional as F

    from wf.research.w2.run import blind_nll

    torch.manual_seed(0)
    z = torch.randn(5, 10, dtype=torch.float64, requires_grad=True)
    tgt = torch.tensor([3, 4, 5, 3, 7])
    first = torch.tensor([True, False, True, False, False])
    out = blind_nll(z, tgt, first, [3, 5], F)
    p = torch.softmax(z, -1)
    assert torch.allclose(out[1], -p[1, 4].log()) and torch.allclose(out[0], -(p[0, 3] + p[0, 5]).log())
    # blind to which of the valid openings occurred
    out2 = blind_nll(z, torch.tensor([5, 4, 3, 3, 7]), first, [3, 5], F)
    assert torch.allclose(out, out2)


def test_reply_openings():
    from wf.research.w2 import data as D

    assert D.reply_openings([([1, 9, 9, 5, 6, 8, 7], [-100, -100, -100, 5, 6, -100, 7], [0] * 7)]) == [5, 7]


def test_val_loss_restores_mode_and_scoring_refuses_train_mode(tmp_path):
    import torch

    from wf.research.w2 import run as R

    m = torch.nn.Linear(1, 1)
    m.eval()
    R.val_loss(m, [], 10)
    assert not m.training
    m.train()
    R.val_loss(m, [], 10)
    assert m.training
    with pytest.raises(SystemExit):
        R.score(m, None, {}, [], tmp_path / "x", 10)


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
    for arm in D.ARMS:
        rows = D.arm_rows(tr, arm, 1, tr, weights)
        for (s, w), (s0, w0), e in zip(rows, nat, tr):
            assert s[1:] == s0[1:] and w == w0
            if arm == "F":
                assert s == s0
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
    # randomized lines: A's draw, reproducible
    r1 = D.arm_rows(tr, "R", 1, tr, weights)
    r2 = D.arm_rows(tr, "R", 1, tr, weights)
    assert [x[0][0] for x in r1] == [x[0][0] for x in r2]
    assert any(x[0][0] != y[0][0] for x, y in zip(r1, nat))


# --- checkpoints, plan ----------------------------------------------------------------------------------------


def test_ckpts():
    for n in (172, 173, 174):
        c = K.ckpts(n)
        assert [l for l, _ in c] == ["2", "4", "6", "9", "13", "18", "25", "37", "3/7", "5/7", "end"]
        assert c[-1] == ("end", n) and [s for _, s in c] == sorted({s for _, s in c})
        assert {round(n * k / 7) for k in range(1, 7)} <= {s for _, s in K.ckpts(n, all_sevenths=True)}  # A2's curve
        assert set(K.SAVED_ADAPTERS_1B) <= {s for _, s in c}
    assert K.ckpts(4)[-1] == ("end", 4)
    assert W.MIN_PAIRS == K.MIN_SEEDS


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
    for lo, hi, want in ((0.3, 1.2, "above a quarter"), (0.05, 0.2, "small but present"), (-0.1, 0.2, "below a quarter, zero not excluded"),
                         (-0.4, -0.1, "reversed"), (0.1, 0.6, "present, size not determined"), (-0.1, 0.6, "not determined")):
        assert R({"bounded": True, "lo": lo, "hi": hi}) == want
    assert R({"bounded": False}) == "not determined"


def test_planted_readings():
    import W2_analysis

    assert W2_analysis.planted() == 0


def test_report_runs_on_planted(tmp_path):
    import W2_analysis

    m = W2_analysis.plant(tmp_path, {"N": 4.0, "F": 0.1, "X": 1.0, "Y": 0.5}, {"Y": 2.0, "N": 0.0}, {"Y": 1.0},
                          {a: (1, 2, 3, 4) for a in ("N", "X", "Y", "F")})
    txt = W2_analysis.report(m)
    assert "Primary readings (confirmatory)" in txt and "absent task line" in txt and "7B anchor error" in txt
    assert math.isfinite(m["primary"]["X"]["interval"]["est"])
