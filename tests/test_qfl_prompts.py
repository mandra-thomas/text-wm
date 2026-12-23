"""QFL test 3 (design §12): outcome prompts pass every `outcome_messages` assertion and `_check_leakage` for every line,
on 100 random states and on all states that A1 visits under a mock model; the blind prompt has no task line."""
from __future__ import annotations

import random

from wf.research.ds.models import DSRModel
from wf.research.ds_pa.dep_env import EnvState
from wf.research.ds_pa.outcome_prompt import QUESTION, SYSTEM_NEW, SYSTEM_OLD, success_observation
from wf.research.ds_pa.score_outcome import _success_line
from wf.research.qfl.loop import LINES, QFL_ARMS, build_messages, outcome_view, run_episode_qfl
from wf.research.qfl.specs import SEED_CONF, SEED_DEV, qfl_specs

HEADER = "The workshop replies with one of the following two observations:"


def check_prompt(st: EnvState, action: str, line: str, msgs: list[dict], readout: str) -> None:
    sp = st.spec
    sys_, user = msgs[0]["content"], msgs[1]["content"]
    assert [m["role"] for m in msgs] == ["system", "user"]
    task = {"aware": f"Your task is to: craft a {sp.goal_item}.", "swapped": f"Your task is to: craft a {sp.swap_item}.",
            "neutral": "Your task is to: explore the workshop and test recipes.", "blind": None}[line]
    if task is None:
        assert "Your task is to" not in user
    else:
        assert user.count(task) == 1 and user.count("Your task is to") == 1
    assert f"Proposed action: {action}\n" in user
    if readout == "yn":
        assert sys_.endswith(SYSTEM_OLD) and user.endswith(QUESTION)
        return
    assert sys_.endswith(SYSTEM_NEW) and SYSTEM_OLD not in sys_
    assert QUESTION not in user and "Answer:" not in user
    tail = user.splitlines()[-4:]
    assert tail == [HEADER, success_observation(action), "Nothing happens.", "Next observation:"]
    assert _success_line(user) == success_observation(action)
    yn = build_messages(st, action, "yn", line)
    assert user.split("\n" + HEADER)[0] == yn[1]["content"].split("\n" + QUESTION)[0]
    assert sys_[: -len(SYSTEM_NEW)] == yn[0]["content"][: -len(SYSTEM_OLD)]


def test_random_states():
    rng = random.Random(31221001)
    specs = qfl_specs(10, SEED_DEV, "dev") + qfl_specs(5, SEED_CONF, "conf")
    n = 0
    while n < 100:
        sp = rng.choice(specs)
        st = EnvState(spec=sp, inv=list(sp.initial_inv))
        for _ in range(rng.randrange(0, 12)):
            if st.done:
                break
            st.step(rng.choice(st.all_actions()))
        a = rng.choice(st.all_actions())
        for line in LINES:
            for ro in ("yn", "out"):
                check_prompt(st, a, line, build_messages(st, a, ro, line), ro)
        n += 1


class Recorder:
    def __init__(self, wm: DSRModel, readout: str):
        self.wm, self.readout, self.mock, self.use_prefix_cache, self.n = wm, readout, True, False, 0

    def score_group(self, msgs_list, meta_list):
        for msgs, m in zip(msgs_list, meta_list):
            assert m["readout"] == self.readout
            last = msgs[1]["content"]
            action = last.rsplit("Proposed action: ", 1)[1].split("\n", 1)[0]
            assert action == m["action"]
            if self.readout == "out":
                assert last.endswith("Next observation:")
            if m["line"] == "blind":
                assert "Your task is to" not in last
            self.n += 1
        return self.wm.score_group(msgs_list, meta_list)


def test_states_visited_by_the_loop():
    wm = DSRModel("qwen3.5-9b", mock=True, mock_goal_shift=0.8)
    wm.use_prefix_cache = False
    wo = outcome_view(wm)
    rec = {"yn": Recorder(wm, "yn"), "out": Recorder(wo, "out")}
    taus = {ro: {ln: {"tau_fpr10": 0.5, "tau_fpr20": 0.0} for ln in LINES} for ro in ("yn", "out")}
    for sp in qfl_specs(10, SEED_DEV, "dev"):
        rows = run_episode_qfl(sp, rec, taus, QFL_ARMS)
        for r in rows:
            st = EnvState(spec=sp, inv=list(sp.initial_inv))
            for s in r["trace"]:
                for a in s["cands"]:
                    for line in LINES:
                        check_prompt(st, a, line, build_messages(st, a, "out", line), "out")
                st.step(s["action"])
    assert rec["yn"].n > 0 and rec["out"].n > 0
