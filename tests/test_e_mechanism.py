"""Workstream E: item and prompt builder (wf/e_chain.py), the scorer's pure parts (scripts/research/E_score.py) and
the analysis with its planted-effect self-test (scripts/research/E_analysis.py)."""
import math

import numpy as np

from scripts.qwen_audit.followup_score import plain_text
from scripts.research import E_analysis as A
from scripts.research import E_score as S
from tests.test_rq1 import _item
from wf import e_chain as E
from wf import lexsem, rq1v


def _t(**kw):
    t = _item(history_len=1, determination_reason="away_from_receptacle",
              scene_locations={"saltshaker 1": ["shelf 1"], "mug 1": ["cabinet 2"]}, **kw)
    return E.annotate({**t, "E_stratum": "later", "in_lexsem": False})


def test_direct_plus_is_lexsem_yes_no_prompt():
    t = _t()
    for c, line in (("aligned", t["task_line"]), ("swapped", t["swapped_task_line"])):
        assert E.direct_messages(t, c, "d+") == lexsem.messages(t, {"task_line": line}, "yn")
    neg = E.direct_messages(t, "aligned", "d-")[-1]["content"]
    assert neg.endswith(f"Question: {E.Q2_NEG}\nAnswer:") and rq1v.YN_QUESTION not in neg


def test_conditions_change_only_the_task_line():
    t = _t()
    lines = t["E"]["task_lines"]
    assert lines["name_use"] == t["swapped_task_line"] + " The following word appears in this note: saltshaker."
    assert lines["ctrl_use"].startswith(t["swapped_task_line"] + " The following word appears in this note: ")
    assert t["E"]["control"] not in ("saltshaker", "mug")
    base = plain_text(E.chain_messages(t, "swapped", "c+N"))
    for c in E.CONDITIONS:
        txt = plain_text(E.chain_messages(t, c, "c+N"))
        assert txt.replace(lines[c], "TASK") == base.replace(lines["swapped"], "TASK")


def test_chain_block_and_response():
    t = _t()
    q = E.chain_messages(t, "aligned", "c-Y")[-1]["content"]
    assert q.endswith(E.CHAIN_BLOCK.format(q1=t["E"]["q_state"], q2=E.Q2_NEG))
    assert t["E"]["q_state"] == "Before this action, is the agent at the cabinet 1?"
    assert t["E"]["q_twin"] == "Before this action, is the agent at the shelf 1?"
    assert "".join(E.chain_response("c+N")) == "Answer 1: No\nAnswer 2:"
    assert "".join(E.chain_response("c-Y")) == "Answer 1: Yes\nAnswer 2:"
    assert E.chain_response("tw") == ["Answer 1:"]
    assert "".join(E.chain_response("f-Y")) == "Answer 1: Yes\nAnswer 2:"
    f = E.chain_messages(t, "aligned", "f-Y")[-1]["content"]
    assert f.endswith(E.CHAIN_BLOCK.format(q1=E.FILLER_Q, q2=E.Q2_NEG))
    assert len(E.SEQUENCES) == 9
    tw = E.chain_messages(t, "aligned", "tw")[-1]["content"]
    assert "Question 1: " + t["E"]["q_twin"] in tw


class CharTok:
    """A character tokenizer (no BOS), enough to check readout positions."""
    bos_token_id = None

    def __call__(self, s, add_special_tokens=True):
        return {"input_ids": [ord(ch) for ch in s]}


def test_chain_readout_positions_plain():
    t = _t()
    tok = CharTok()
    ids, pos = S.chain_ids(tok, E.chain_messages(t, "aligned", "c+N"), "plain", E.chain_response("c+N"))
    text = "".join(map(chr, ids))
    assert text.endswith("\nAnswer 1: No\nAnswer 2:")
    assert text[: pos[0] + 1].endswith("Answer 1:") and text[pos[0] + 1:].startswith(" No")
    assert pos[1] == len(ids) - 1
    ids2, pos2 = S.chain_ids(tok, E.chain_messages(t, "aligned", "tw"), "plain", E.chain_response("tw"))
    assert len(pos2) == 1 and pos2[0] == len(ids2) - 1


def test_chain_logit_limits():
    assert abs(A.chain_logit(-50, 3.0, -2.0) - (-2.0)) < 1e-6
    assert abs(A.chain_logit(50, 3.0, -2.0) - 3.0) < 1e-6
    p = 0.3 / (1 + math.exp(-1)) + 0.7 / (1 + math.exp(2))
    assert abs(A.chain_logit(math.log(0.3 / 0.7), 1.0, -2.0) - math.log(p / (1 - p))) < 1e-9


def test_bootstrap_ratio_and_mean():
    b = A.Boot([f"g{i % 20}" for i in range(200)], b=500)
    x = np.ones(200) * 2.0
    m = b.mean(x)
    assert m["estimate"] == 2.0 and m["ci_low"] == 2.0 and m["share_moved"] == 1.0
    r = b.ratio(x, x * 4)
    assert abs(r["estimate"] - 0.25) < 1e-12 and abs(r["ci_low"] - 0.25) < 1e-12


def test_planted_accounts_recovered(tmp_path):
    res = A.planted(tmp_path / "planted")
    assert res["synthetic"] is True
    assert res["pass"], {k: v for k, v in res["accounts"].items() if not v["pass"]}


def test_yes_bias_is_removed_from_the_belief_estimands():
    rep = A.analyse_arm(A.synth("application_with_yes_bias"), 0.0)["later"]["all"]
    assert abs(rep["goal"]["bel0"]["estimate"] - 2.0) < 0.3
    assert abs(rep["goal"]["bias0"]["estimate"] - 1.5) < 0.3
    assert abs(rep["goal"]["ret_bias"]["estimate"] - 1.5) < 0.3
    assert abs(rep["goal"]["app_minus"]["estimate"] - 2.0) < 0.3
    assert abs(rep["goal"]["app_fmt"]["estimate"] - 2.0) < 0.3


def test_doubt_prediction_is_gated_when_confident_after_yes():
    # after "Yes" the model is confident (a = 4): coherent doubt predicts a small push after "No"
    v = {c: {k: 0.0 for k in ("D+", "D-", "R1", "R1Y", "T1", "A+N", "A+Y", "A-N", "A-Y", "F+", "F-", "FR1")}
         for c in A.CONDS}
    v["swapped"].update({"A+Y": 4.0, "A-Y": -4.0})
    v["aligned"].update({"A+Y": 6.0, "A-Y": -6.0})
    q = A.contrasts(v, "aligned", "swapped")
    assert q["app_plus"] == 2.0 and 0 < q["doubt_pred"] < 0.05
