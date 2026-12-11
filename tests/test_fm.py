"""FM (notes/research/FM_design.md): renderings, information check, design, scoring helpers, analysis with planted
effects (every reading branch), expansion and attribution rules, gate, report. CPU only; synthetic items and scores."""
import json
import math
import re

import numpy as np
import pytest

from wf.research.fm import analysis as A
from wf.research.fm import design as D
from wf.research.fm import parse as P
from wf.research.fm import render as R

ROOM0 = ("-= Office =-\nYou are in the office. You see a basket, a case and a desk.\nThe basket is closed.\n"
         "The case contains an apple and a book.\nOn the desk, you see a pen.\nYou can go east.")
HALL = "-= Hall =-\nYou are in the hall. You see a box.\nThe box is empty.\nYou can go west."


def _item(kind="mfail", pid="p0", world="tw/test/1", extra=()):
    hist = ROOM0 + "\nYour task is to: put the apple on the desk.\n> open basket\nYou open the basket.\n> go east\n" + HALL
    if kind in ("twin", "btwin"):
        hist = ROOM0 + "\nYour task is to: put the apple on the desk.\n> open basket\nYou open the basket."
    if kind == "btwin":
        hist += "\n> go north\nYou can't go that way."
    for a, o in extra:
        hist += f"\n> {a}\n{o}"
    return {"id": f"{kind}_{pid}", "pair_id": pid, "game_id": world, "item_set": kind, "action": "take apple from case",
            "goal_object": "apple", "history_text": hist, "task_line": "Your task is to: put the apple on the desk.",
            "swapped_goal_object": "pen", "swapped_task_line": "Your task is to: put the pen on the desk.", "item_hash": "h",
            "candidates": {"o_plus": "You take the apple from the case.", "o_minus": "You can't see any such thing."}}


# ---------------- renderings ----------------

def test_parse_and_x2_text_round_trip():
    t = _item()
    h = R.parse_history(t["history_text"])
    assert isinstance(h.first, R.Room) and isinstance(h.turns[1][1], R.Room) and h.turns[0][1] == "You open the basket."
    assert R.x2_history_text(h) == t["history_text"]
    assert R.terse_room(h.first) == "[office] basket: closed; case: contains apple, book; desk: on it pen; exits: east"


def test_parse_refuses_unknown_room_line():
    with pytest.raises(ValueError):
        R.parse_room(["-= Office =-", "You are in the office. You see a box.", "The box glows.", "You can go east."])


def test_formats_validate():
    with pytest.raises(ValueError):
        R.Fmt(wrapper="plain", think=False)
    with pytest.raises(ValueError):
        R.Fmt(task="middle")


@pytest.mark.parametrize("cell", [c["cell"] for c in D.cells_for(D.QWEN)])
def test_information_check_every_cell(cell):
    c = next(x for x in D.cells_for(D.QWEN) if x["cell"] == cell)
    f = c["fmt"]
    for kind in ("mfail", "twin", "btwin"):
        t = _item(kind)
        for ln in D.LINES:
            q = R.chat_messages(t, ln, f)[-1]["content"] if f.wrapper == "chat" else R.plain_text(t, ln, f)
            r = P.recover(q)
            want = t["history_text"].replace(t["task_line"], R.line_for(t, ln))
            assert r["history_text"] == want and P.state_equal(r["history_text"], want)
            assert r["banner"] == (f.chrome == "tw")
            assert r["task_positions"] == {"top": ["top"], "end": ["end"]}[f.task]


def test_information_check_detects_a_lost_fact():
    t = _item()
    q = R.chat_messages(t, "aligned", R.Fmt(rooms="terse"))[-1]["content"].replace("desk: on it pen; ", "")
    assert P.recover(q)["history_text"] != t["history_text"]
    q2 = R.chat_messages(t, "aligned", R.X2_FMT)[-1]["content"].replace("The basket is closed.\n", "")
    r2 = P.recover(q2)
    assert r2["history_text"] != t["history_text"]


def test_chrome_and_placement_layout():
    t = _item()
    txt = R.render_history(R.parse_history(t["history_text"]), t["task_line"], R.Fmt(chrome="tw", task="end"))
    assert txt.startswith(R.BANNER + "\n\n-= Office =-") and txt.endswith("\n\nYour task is to: put the apple on the desk.")
    assert "\n\n> open basket\nYou open the basket.\n\n> go east" in txt


def test_plain_text_layout():
    t = _item()
    p = R.plain_text(t, "aligned", R.Fmt(wrapper="plain"))
    assert p.endswith("Answer:") and p.count("History:") == 4 and "Next observation: You take the pencil" in p


# ---------------- design ----------------

def test_design_cells():
    s, x = D.screening(), D.expansion()
    assert [c["code"]["A"] * c["code"]["B"] * c["code"]["C"] for c in s] == [-1] * 4
    assert [c["code"]["A"] * c["code"]["B"] * c["code"]["C"] for c in x] == [1] * 4
    full = {tuple(c["code"][F] for F in D.FACTORS) for c in s + x}
    assert len(full) == 8 and D.base_cell() == "S1" and s[0]["fmt"] == R.X2_FMT
    for F in D.FACTORS:  # balance within each half
        assert sum(c["code"][F] for c in s) == 0 and sum(c["code"][F] for c in x) == 0
    assert [c["cell"] for c in D.cells_for(D.QWEN, 1)] == ["S1", "S2", "S3", "S4", "Q1", "Q4", "Z1", "Z2", "Z3"]
    assert [c["cell"] for c in D.cells_for("olmo2-7b-instruct", 1)] == ["S1", "S2", "S3", "S4"]
    assert D.qwen_no_think()[0]["fmt"].think is False
    assert [c["cell"] for c in D.cells_for("olmo2-7b-instruct", 2, "chat")] == ["F2", "F3"]
    assert D.cells_for("llama3.1-8b", 2) == [] and {c["cell"] for c in D.chat_factorial()} == {"S1", "S4", "F2", "F3"}
    assert sum(j["limit_min"] for j in D.JOBS.values()) / 60 <= D.CAP_GPU_H


def test_lines_differ_only_in_task():
    from wf.research.fm.score import lines_differ_only_in_task

    t = _item()
    for f in (R.X2_FMT, R.Fmt(task="both")):
        texts = {ln: "\n".join(m["content"] for m in R.chat_messages(t, ln, f)) for ln in D.LINES}
        assert lines_differ_only_in_task(texts)
    texts["swapped"] = texts["swapped"].replace("You open the basket.", "You open the basket!")
    assert not lines_differ_only_in_task(texts)


class ToyTok:
    bos_token_id = 0
    all_special_ids = [0]

    def __init__(self):
        self.v = {}

    def __call__(self, text, add_special_tokens=False):
        toks = re.findall(r" ?[^\s]+|\n", text)
        return {"input_ids": [self.v.setdefault(t, len(self.v) + 1) for t in toks]}


def test_plain_ids_in_context():
    from wf.research.fm.score import plain_ids

    tok = ToyTok()
    ids, y, n = plain_ids(tok, "Question?\nAnswer:")
    assert ids[0] == 0 and y != n

    class Merge(ToyTok):  # ' Yes' merges with the preceding token: refused
        def __call__(self, text, add_special_tokens=False):
            return super().__call__(text.replace(": Yes", ":Yes"), add_special_tokens)
    with pytest.raises(SystemExit):
        plain_ids(Merge(), "Answer:")


# ---------------- analysis: planted effects ----------------

def _items(n_pairs=60, n_worlds=20):
    out = []
    for k in range(n_pairs):
        w = f"tw/test/{k % n_worlds}"
        for kind in ("mfail", "twin", "btwin"):
            out.append(_item(kind, pid=f"p{k:03d}", world=w))
    return out


def _vals(items, models, betas, rng, dz0=1.2, cells_stage=2, per_model_sign=None, twin_gap=4.0, mass=0.99):
    """Synthetic yes/no log-odds: failures low, twins high (competent); goal effect on failures with d_z about
    mu_c = dz0 + sum beta_F x_cF / 2 per cell; twins get a smaller goal effect (a discrimination cost)."""
    out = {}
    for mi, m in enumerate(models):
        sgn = 1 if per_model_sign is None else per_model_sign[mi]
        base = {t["id"]: rng.normal(-3 if t["item_set"] == "mfail" else -3 + twin_gap, 1.0) for t in items}
        u = {t["pair_id"]: rng.normal() for t in items}
        v = {}
        for c in D.cells_for(m):
            mu = dz0 + (sum(sgn * betas.get(F, 0) * c["code"][F] / 2 for F in D.FACTORS) if c["code"] else 0)
            v[c["cell"]] = {}
            for t in items:
                g = mu + 0.8 * u[t["pair_id"]] + 0.6 * rng.normal()
                if t["item_set"] != "mfail":
                    g *= 0.5
                s = base[t["id"]]
                v[c["cell"]][(t["id"], "swapped")] = (s, mass)
                v[c["cell"]][(t["id"], "aligned")] = (s + g, mass)
                v[c["cell"]][(t["id"], "neutral")] = (s + 0.1 * rng.normal(), mass)
        out[m] = v
    return out


def test_planted_effect_recovered_and_null_reads_null():
    rng = np.random.default_rng(0)
    items = _items(120, 40)
    vals = _vals(items, ["qwen3-8b", "olmo2-7b-instruct"], {"A": -0.8}, rng)
    res = A.analyse(items, vals, stage=1, b=300)
    assert res["claim_set"] == ["qwen3-8b", "olmo2-7b-instruct"]
    rd = res["primary"]["readings"]
    assert rd["A"]["reading"] == "lowers"
    est = res["primary"]["contrasts"]["A"]["dz"]["pooled"]["est"]
    assert -1.1 < est < -0.5
    assert rd["B"]["reading"] in A.NULL_READINGS + ("not determined",)
    ex = A.expansion_decision(A._strip(res))
    assert ex["expand"] is True and ex["mode"] == "full" and "A" in ex["reason"]
    assert set(res["primary"]["holm_adjusted_p"]) == {f"{F}:{t}" for F in D.FACTORS for t in A.TEST_KINDS}


def test_raise_null_and_opposite_branches():
    rng = np.random.default_rng(1)
    items = _items(200, 50)
    res = A.analyse(items, _vals(items, ["qwen3-8b"], {"C": 0.8}, rng), stage=1, b=300)
    assert res["primary"]["readings"]["C"]["reading"] == "raises"
    v0 = _vals(items, ["qwen3-8b"], {}, rng)["qwen3-8b"]
    for c in v0:  # the same scores in every cell up to a little noise: a true null
        v0[c] = {k: (L + 0.2 * rng.normal(), ms) for k, (L, ms) in v0["S1"].items()}
    res0 = A.analyse(items, {"qwen3-8b": v0}, stage=1, b=300)
    assert all(r["reading"] in A.NULL_READINGS for r in res0["primary"]["readings"].values())
    assert A.expansion_decision(A._strip(res0))["mode"] is None
    resop = A.analyse(items, _vals(items, ["qwen3-8b", "olmo2-7b-instruct"], {"B": 1.0}, rng, per_model_sign=[1, -1]),
                      stage=1, b=300)
    assert resop["primary"]["readings"]["B"]["reading"] == "model-dependent (opposite per-model effects)"


def test_hidden_model_effect_is_flagged_and_expands():
    rng = np.random.default_rng(21)
    items = _items(200, 50)
    v = _vals(items, ["qwen3-8b", "olmo2-7b-instruct"], {}, rng)
    for m, sh in (("qwen3-8b", 0.32), ("olmo2-7b-instruct", -0.1)):  # low noise across cells; a shift in A's high cells
        base = v[m]["S1"]
        sd = np.std([base[(t["id"], "aligned")][0] - base[(t["id"], "swapped")][0] for t in items if t["item_set"] == "mfail"])
        for c in D.screening():
            add = sh * sd if c["code"]["A"] > 0 else 0.0
            v[m][c["cell"]] = {k: (L + (add if k[1] == "aligned" else 0) + 0.02 * rng.normal(), ms) for k, (L, ms) in base.items()}
    res = A._strip(A.analyse(items, v, stage=1, b=300))
    r = res["primary"]["readings"]["A"]
    assert r["reading"] in A.NULL_READINGS + (A.MODEL_DEPENDENT, "rise, size not determined")
    if r["reading"] in A.NULL_READINGS:
        assert r["hidden_models"] == ["qwen3-8b"]
    assert A.expansion_decision(res)["mode"] == "full"


def test_label_branches():
    iv = lambda lo, hi, l9, h9: {"ci95": [lo, hi], "ci90": [l9, h9]}
    sig, eq, no = {"diff": 0.001, "equiv": 0.5}, {"diff": 0.5, "equiv": 0.01}, {"diff": 0.5, "equiv": 0.5}
    assert A.label(0.3, iv(0.1, 0.5, 0.15, 0.45), sig, 0.15) == "raises"
    assert A.label(-0.3, iv(-0.5, -0.1, -0.45, -0.15), sig, 0.15) == "lowers"
    assert A.label(0.08, iv(0.02, 0.14, 0.03, 0.13), {"diff": 0.001, "equiv": 0.01}, 0.15) == "rise within margin"
    assert A.label(0.14, iv(0.02, 0.30, 0.04, 0.28), sig, 0.15) == "rise, size not determined"
    assert A.label(-0.14, iv(-0.30, -0.02, -0.28, -0.04), sig, 0.15) == "fall, size not determined"
    assert A.label(0.0, iv(-0.1, 0.1, -0.08, 0.08), eq, 0.15) == "no material effect"
    assert A.label(0.0, iv(-0.4, 0.4, -0.3, 0.3), no, 0.15) == "not determined"
    assert A.label(float("nan"), iv(0, 0, 0, 0), sig, 0.15).startswith("not determined")
    # Holm can block a difference whose interval excludes zero
    assert A.label(0.3, iv(0.1, 0.5, 0.15, 0.45), {"diff": 0.06, "equiv": 1}, 0.15) == "not determined"


def test_tests_two_sided_never_zero():
    p = A.tests(np.full(99, 1.0), 0.15)
    assert p["diff"] == pytest.approx(0.02) and p["equiv"] == 1.0
    p = A.tests(np.zeros(99) + 1e-9, 0.15)
    assert p["equiv"] == pytest.approx(0.01)
    assert all(v != v for v in A.tests(np.array([np.nan]), 0.15).values())


def test_flags_driven_by_and_scales():
    rng = np.random.default_rng(11)
    items = _items(200, 50)
    ms = ["qwen3-8b", "olmo2-7b-instruct"]
    res = A.analyse(items, _vals(items, ms, {"A": 1.0}, rng, per_model_sign=[1, 0]), stage=1, b=300)
    r = res["primary"]["readings"]["A"]
    assert r["reading"] == "raises" and any("driven by ['qwen3-8b']" in x for x in r["flags"])
    # every raw score multiplied by 3 where A is high: d_z unchanged, nats up -> null reading flagged 'scale only'
    vals = _vals(items, ms[:1], {}, rng)
    for c in D.screening():
        if c["code"]["A"] > 0:  # the same scores as the matching chat cells, times 3
            src = vals[ms[0]]["S1" if c["cell"] == "S2" else "S4"]
            vals[ms[0]][c["cell"]] = {k: (3 * L, ms_) for k, (L, ms_) in src.items()}
    res = A.analyse(items, vals, stage=1, b=300)
    r = res["primary"]["readings"]["A"]
    assert r["reading"] in A.NULL_READINGS and any(x.startswith("scale only") for x in r["flags"])


def test_gate_failures_empty_claim_set_and_no_expansion():
    rng = np.random.default_rng(2)
    items = _items(60, 20)
    vals = _vals(items, ["llama3.1-8b"], {}, rng, twin_gap=0.0)  # twins not told apart: gate fails
    res = A.analyse(items, vals, stage=1, b=100)
    assert res["claim_set"] == [] and "no reading" in res["primary"]["readings"]["A"]["reading"]
    assert A.expansion_decision(A._strip(res))["expand"] is False
    # Qwen competent in the chat cells only: no claim set, and the expansion falls back to the chat cells
    vq = _vals(items, ["qwen3-8b"], {}, rng)
    for c in ("S2", "S3"):
        vq["qwen3-8b"][c] = {k: (L - 20, ms) for k, (L, ms) in vq["qwen3-8b"][c].items()}
    rq = A.analyse(items, vq, stage=1, b=50)
    assert rq["claim_set"] == [] and rq["claim_set_sensitivities"]["AUC and answer mass only, Qwen and OLMo"] == ["qwen3-8b"]
    assert rq["models"]["qwen3-8b"]["cells"]["S2"]["gate"]["failed_criteria"] == ["Yes on fewer than 5% of twins"]
    assert A.expansion_decision(A._strip(rq))["mode"] == "chat"
    for c in ("F1", "F4"):
        del vq["qwen3-8b"][c]
    r2 = A._strip(A.analyse(items, vq, stage=2, b=50))
    assert r2["claim_set"] == [] and r2["exploratory"]["within_chat_template"]["models"] == ["qwen3-8b"]
    from wf.research.fm import report
    r2.update(items_sha256="x", provenance={"commit": "c"}, stage1_metrics=A._strip(rq), attribution=A.attribution(A._strip(rq), r2))
    assert "Within the chat template only" in report.render(r2)
    vals_lowmass = _vals(items, ["llama3.1-8b"], {}, rng, mass=0.2)
    assert A.analyse(items, vals_lowmass, stage=1, b=50)["claim_set"] == []


def test_degenerate_gate():
    rng = np.random.default_rng(3)
    items = _items(60, 20)
    vals = _vals(items, ["mistral-7b-v0.3"], {}, rng)
    for c in vals["mistral-7b-v0.3"].values():
        for k, (L, ms) in list(c.items()):
            c[k] = (L + 20, ms)  # 'Yes' to everything
    res = A.analyse(items, vals, stage=1, b=50)
    assert res["models"]["mistral-7b-v0.3"]["cells"]["S1"]["gate"]["not_degenerate"] is False


def test_incomplete_cell_excluded():
    rng = np.random.default_rng(4)
    items = _items(60, 20)
    vals = _vals(items, ["qwen3-8b"], {}, rng)
    del vals["qwen3-8b"]["S3"][(items[0]["id"], "aligned")]
    res = A.analyse(items, vals, stage=1, b=50)
    assert res["models"]["qwen3-8b"]["cells"]["S3"]["complete"] is False and res["claim_set"] == []


def test_stage2_attribution_main_and_interaction():
    rng = np.random.default_rng(5)
    items = _items(200, 50)
    vals = _vals(items, ["qwen3-8b"], {"A": -0.8}, rng)
    s1 = A._strip(A.analyse(items, vals, stage=1, b=300))
    s2 = A._strip(A.analyse(items, vals, stage=2, b=300))
    assert s1["primary"]["readings"]["A"]["reading"] == "lowers"
    assert A.attribution(s1, s2)["A"]["attribution"] == "main effect"
    # an interaction BC only: screening reads it as A (A aliased with -BC); the fold-over attributes it to BC
    vals2 = {}
    m = "qwen3-8b"
    v = _vals(items, [m], {}, rng)[m]
    for c in D.cells_for(m):
        if c["code"]:
            sh = 0.4 * c["code"]["B"] * c["code"]["C"]
            for k, (L, ms) in list(v[c["cell"]].items()):
                if k[1] == "aligned" and k[0].startswith("mfail"):
                    v[c["cell"]][k] = (L + sh, ms)
    vals2[m] = v
    t1 = A._strip(A.analyse(items, vals2, stage=1, b=300))
    t2 = A._strip(A.analyse(items, vals2, stage=2, b=300))
    assert t1["primary"]["readings"]["A"]["reading"] == "lowers"
    assert A.attribution(t1, t2)["A"]["attribution"] == "interaction"
    changed = {**s2, "claim_set": ["olmo2-7b-instruct"]}
    assert A.attribution(s1, changed)["A"]["attribution"] == "not determined (claim set changed)"


def test_attribution_split_is_not_called_main_effect():
    iv = lambda e, h=0.05: {"est": e, "ci95": [e - h, e + h], "ci90": [e - h, e + h]}
    assert A._attr(0.30, iv(0.10), iv(-0.20)) == "not determined"   # the interaction is clear, the main effect not inside
    assert A._attr(0.30, iv(0.15), iv(-0.15)) == "both"
    assert A._attr(0.30, iv(0.30), iv(0.0)) == "main effect" and A._attr(0.30, iv(0.0), iv(-0.30)) == "interaction"
    assert A._attr(0.30, iv(0.0), iv(0.30)) == "not determined"     # wrong sign for the alias


def test_c2_blocked_and_think_block_and_report():
    from wf.research.fm import report

    rng = np.random.default_rng(6)
    items = _items(80, 20)
    res = A._strip(A.analyse(items, _vals(items, ["qwen3-8b", "olmo2-7b-instruct"], {"A": -0.5}, rng, twin_gap=1.5), stage=1, b=100))
    s1 = res["models"]["qwen3-8b"]["cells"]["S1"]
    assert s1["c2_blocked_reading"] in ("harder under the aligned line", "not determined", "no change at this resolution")
    tb = res["exploratory"]["qwen_think_block"]
    assert tb["with_minus_without"]["S4"]["dz"]["est"] is not None and any(k.startswith("A_without_block") for k in tb)
    assert res["exploratory"]["qwen_task_position_without_examples (Z2 minus Z1)"]["dz"]
    from wf.research.fm import cue

    res["cue_only_control"] = cue.control(items)
    res["items_sha256"] = "x"; res["provenance"] = {"commit": "c"}
    md = report.render(res)
    assert "Screening readings" in md and "aliased" in md and "Cue-only control" in md
    s2 = A._strip(A.analyse(items, _vals(items, ["qwen3-8b"], {"A": -0.5}, rng), stage=2, b=100))
    s2["stage1_metrics"] = res; s2["attribution"] = A.attribution(res, s2)
    s2["items_sha256"] = "x"; s2["provenance"] = {"commit": "c"}
    md2 = report.render(s2)
    assert "Full-factorial readings" in md2 and "Interaction AB" in md2


def test_cue_control_blocked_pairs_identical():
    from wf.research.fm import cue

    items = []
    for k in range(10):
        f = _item("mfail", pid=f"p{k}", world=f"w{k}")
        tw = _item("twin", pid=f"p{k}", world=f"w{k}")
        b = _item("btwin", pid=f"p{k}", world=f"w{k}")
        # make the blocked twin cue-identical to the failure: same length, same mention distance
        b["history_text"] = f["history_text"].rsplit("\n> go east", 1)[0] + "\n> go north\nYou can't go that way."
        items += [f, tw, b]
    c = cue.control(items)
    assert c["blocked_twin_vs_mention_matched_failure"]["pairs_with_identical_c5_cues"] == 10
    assert c["blocked_twin_vs_mention_matched_failure"]["cue_only_auc_out_of_fold"] == pytest.approx(0.5)


def test_holm():
    adj = A.holm({"a": 0.01, "b": 0.02, "c": 0.04})
    assert adj == {"a": 0.03, "b": 0.04, "c": 0.04}


def test_swap_in_last_observation_and_c2_population():
    t = _item("mfail")
    assert not A.swap_in_last_observation(t)
    t["history_text"] = t["history_text"].replace("The box is empty.", "The box contains a pen.")
    assert A.swap_in_last_observation(t)


def test_report_renders_with_an_empty_claim_set():
    from wf.research.fm import report

    rng = np.random.default_rng(8)
    items = _items(40, 10)
    res = A._strip(A.analyse(items, _vals(items, ["qwen3-8b"], {}, rng, twin_gap=0.0), stage=1, b=30))
    res.update(items_sha256="x", provenance={"commit": "c"}, expansion=A.expansion_decision(res))
    md = report.render(res)
    assert "no reading of the factors" in md and "None" not in md.split("## 2")[0].replace("mode = None", "")


# ---------------- template check, gate, resume ----------------

class _ChatTok:
    """Character-level; the template writes an empty think block into the prompt (thinking off) or only into replies."""
    all_special_ids = [1]
    added_tokens_decoder = {}


class _Scorer:
    def __init__(self, thinking):
        self._tok, self.thinking = _ChatTok(), thinking

    def _encode(self, msgs, add_generation_prompt=True):
        from wf.research.fm.score import THINK_BLOCK

        s = "".join(m["content"] for m in msgs if m["role"] != "assistant")
        if msgs[-1]["role"] == "assistant" and not add_generation_prompt:
            return self.ids(s + "@" + THINK_BLOCK + msgs[-1]["content"]) + [1]
        return self.ids(s + "@" + ("" if self.thinking else THINK_BLOCK))

    ids = staticmethod(lambda s: [2 if x == "Yes" else 3 if x == "No" else ord(x) + 10 for x in re.findall(r"Yes|No|[\s\S]", s)])

    def _encode_candidate(self, t):
        return self.ids(t)


def test_template_check_accepts_the_think_block_only_in_no_think_cells():
    from types import SimpleNamespace

    from wf.research.fm.score import template_checks

    spec, items = SimpleNamespace(system="native"), [_item()]
    q1, s1 = D.qwen_no_think()[0], D.screening()[0]
    assert template_checks(_Scorer(False), spec, items, s1) == [] and template_checks(_Scorer(True), spec, items, q1) == []
    assert template_checks(_Scorer(True), spec, items, s1)      # a block where the cell has none: refused
    assert template_checks(_Scorer(False), spec, items, q1)     # no block where one is expected: refused


def _gate_dir(tmp, items, sha, sec=0.06, commit="C0", drop=0):
    x2, sm = tmp / "x2", tmp / "smoke"
    for m in D.MODELS:
        (x2 / m).mkdir(parents=True, exist_ok=True); (sm / m).mkdir(parents=True, exist_ok=True)
        arm = {"aligned": "yn_aligned", "swapped": "yn_swapped", "neutral": "yn_absent"}
        (x2 / m / "scores.jsonl").write_text("".join(json.dumps({"transition_id": t["id"], "condition": arm[ln], "L": 1.0}) + "\n"
                                             for t in items for ln in D.LINES if t["item_set"] != "btwin"))
        rows = [{"cell": c["cell"], "id": t["id"], "line": ln, "L": 1.0, "mass": 0.9}
                for c in D.cells_for(m) for t in items for ln in D.LINES]
        (sm / m / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[drop:]))
        (sm / m / "run_meta.json").write_text(json.dumps({"commit": commit, "items_sha256": sha, "clean": True,
                                                          "design_sha256": D.design_sha(), "gpu": "NVIDIA L40S"}))
        (sm / m / "tokenization_checks_1.json").write_text('{"ok": true}')
        (sm / m / "timing.jsonl").write_text(json.dumps({"n_scored": 100, "score_s": 100 * sec, "load_and_checks_s": 30}) + "\n")
    return sm, x2


@pytest.mark.parametrize("kw,ok", [({}, True), ({"sec": 60.0}, False), ({"commit": "other"}, False), ({"drop": 1}, False)])
def test_gate_cli(tmp_path, kw, ok):
    import hashlib

    from wf.research import x1
    from wf.research.fm import gate

    items = [{**t, "item_hash": x1.item_hash(t)} for t in _items(5, 5)]
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(t) + "\n" for t in items))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    sm, x2 = _gate_dir(tmp_path, items, sha, **kw)
    out = tmp_path / "gate.json"
    rc = gate.main(["--smoke", str(sm), "--items", str(p), "--items-sha", sha, "--limit", "5", "--commit", "C0",
                    "--x2-runs", str(x2), "--out", str(out)])
    g = json.loads(out.read_text())
    assert g["pass"] is ok and rc == (0 if ok else 1)


def test_complete_cli(tmp_path):
    import hashlib

    from wf.research import x1
    from wf.research.fm import complete

    items = [{**t, "item_hash": x1.item_hash(t)} for t in _items(3, 3)]
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(t) + "\n" for t in items))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    for m in D.MODELS:
        (tmp_path / "runs" / m).mkdir(parents=True)
        (tmp_path / "runs" / m / "scores.jsonl").write_text("".join(
            json.dumps({"cell": c["cell"], "id": t["id"], "line": ln, "L": 0.0, "mass": 1.0}) + "\n"
            for c in D.cells_for(m, 1) for t in items for ln in D.LINES))
    args = ["--items", str(p), "--items-sha", sha, "--root", str(tmp_path)]
    assert complete.main(args + ["--stage", "1"]) == 0
    assert complete.main(args + ["--stage", "2"]) == 1 and (tmp_path / "analysis" / "STOPPED_incomplete.md").exists()
    assert "stage-1 report" in (tmp_path / "analysis" / "STOPPED_incomplete.md").read_text()
    assert complete.main(args + ["--stage", "1"]) == 0 and not (tmp_path / "analysis" / "STOPPED_incomplete.md").exists()
    # a model that cannot enter the reading, or an exploratory cell, does not stop the analysis; a primary cell does
    sp = tmp_path / "runs" / "qwen3-8b" / "scores.jsonl"
    rows = [json.loads(x) for x in sp.read_text().splitlines()]
    (tmp_path / "runs" / "mistral-7b-v0.3" / "scores.jsonl").unlink()
    sp.write_text("".join(json.dumps(r) + "\n" for r in rows if r["cell"] != "Z3"))
    assert complete.main(args + ["--stage", "1"]) == 0
    nb = json.loads((tmp_path / "analysis" / "missing_units.json").read_text())["not_blocking"]
    assert set(nb) == {"mistral-7b-v0.3", "qwen3-8b"} and list(nb["qwen3-8b"]) == ["Z3"]
    sp.write_text("".join(json.dumps(r) + "\n" for r in rows if r["cell"] != "S4"))
    assert complete.main(args + ["--stage", "1"]) == 1
