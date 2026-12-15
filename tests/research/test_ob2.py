"""PB-OB2 tests (CPU). MiniGrid tests are skipped where MiniGrid is absent; model tests where peft is absent."""
import json
import math

import numpy as np
import pytest

from wf.research.ob2 import analysis as A
from wf.research.ob2 import config as C
from wf.research.ob2 import data as D
from wf.research.ob2.competence import auc, competence


def fake(p=0.2, K=2, front=None, cls="unseen"):
    objs = ["blue ball", "green key", "grey box", "red key"]
    return {"nx": 4, "ny": 4, "objs": objs, "unseen": objs[:K], "cls": cls, "front": "L", "front_obj": front, "p": p,
            "views": [["O", "N", ["B", "N"], [["red key", "C"]]]], "acts": [], "tail": ["turn left"], "poses": [["O", "P"]]}


@pytest.mark.parametrize("arm", list(C.ARMS))
@pytest.mark.parametrize("K,p", [(2, 0.18), (2, 0.5), (3, 0.16), (3, 0.3)])
def test_exact_references_by_enumeration(arm, K, p):
    """Enumerate front content, line, target with the policies' own probabilities; compare with exact_success."""
    ep = fake(p, K); objs, un = ep["objs"], ep["unseen"]; a = C.ARMS[arm]
    law = {g: C.GOAL_UNSEEN_SHARE / K * (g in un) + (1 - C.GOAL_UNSEEN_SHARE) / 4 for g in objs}
    law = {g: (1 - C.NEUTRAL_SHARE) * q for g, q in law.items()}; law[None] = C.NEUTRAL_SHARE
    J = {}                                                       # (shown line, target) -> [P(success), P]
    for fr, pf in [(o, p) for o in un] + [(None, 1 - K * p)]:
        for g, pg in law.items():
            if a["line"] == "informative" and g in un:
                w = {o: C.THETA if o == fr else 1.0 for o in un}; lines = {o: w[o] / sum(w.values()) for o in un}
            elif a["line"] == "redrawn":
                lines = law
            else:
                lines = {g: 1.0}
            q_in, q_out = D.tilt(p if g in un else 0.0, a["theta"])
            for t in objs:
                if g is None:
                    pt = 0.25
                else:
                    q = q_in if fr == g else q_out
                    pt = q if t == g else (1 - q) / 3
                for ln, pl in lines.items():
                    c = J.setdefault((ln, t), [0.0, 0.0]); c[1] += pf * pg * pl * pt; c[0] += pf * pg * pl * pt * (t == fr)
    x, z = un[0], un[1]
    for role, ln in (("aligned", x), ("swapped", z), ("neutral", None)):
        s, n = J[(ln, x)]
        assert abs(s / n - D.exact_success(arm, p, K, role)) < 1e-12, (arm, role)
    for g in law:                                                # the visible policy: 1/4 for every target under every line
        tot = sum(J[(g, t)][1] for t in objs)
        for t in objs:
            assert abs(J[(g, t)][1] / tot - 0.25) < 1e-12


def test_settled_outcomes_do_not_depend_on_arm():
    for cls, front in (("empty", None), ("object", "red key")):
        ep = fake(0.0, 2, front, cls); rng = np.random.default_rng(0)
        for _ in range(200):
            ep.update(goal="blue ball", rgoal=None, igoal="blue ball", u_goal=rng.random(), u_other=rng.random())
            v = {a: D.apply_arm(ep, a) for a in C.ARMS}
            assert len({x["target"] for x in v.values()}) == 1 and len({x["success"] for x in v.values()}) == 1


def test_render_spans_and_prompt():
    ep = fake(); t, sp = D.render(ep, "blue ball", "blue ball", True)
    sup = [t[a:b] for a, b, _ in sp]
    assert sup[0].startswith("At O, facing N. Empty: B N.") and sup[-1] == "You pick up the blue ball.\n"
    assert not any(s.startswith((">", "Task", "Room")) for s in sup)
    it = {**ep, "x": "blue ball", "z": "green key"}
    for r, ln in (("aligned", "blue ball"), ("swapped", "green key"), ("neutral", None)):
        pre, s, f = D.item_prompt(it, r)
        assert pre + s == D.render(ep, ln, "blue ball", True)[0] and pre + f == D.render(ep, ln, "blue ball", False)[0]


def test_generator():
    pytest.importorskip("minigrid")
    from wf.research.ob2 import episodes as E
    from wf.research.x34 import babyai as B
    from wf.research.x34v2 import generator as G, items as I
    for s in (11, 12, 13):                                       # a reused environment gives the same world as a new one
        a = I.quiet_make(C.LEVEL, s)[0]; b = E.fresh(C.LEVEL, s)
        assert B.objects(a) == B.objects(b) and tuple(a.agent_pos) == tuple(b.agent_pos) and a.agent_dir == b.agent_dir
    eps, _ = E.build_episodes("screen", 77, 12, 0.1)
    assert eps == E.build_episodes("screen", 77, 12, 0.1)[0]
    for e in eps:
        shown_empty = {c for v in e["views"] for c in v[2]}; shown = {c: o for v in e["views"] for o, c in v[3]}
        want = "object" if e["front"] in shown else "empty" if e["front"] in shown_empty else "unseen"
        assert want == e["cls"] and e["poses"][-1][1] == e["front"]           # the class can be read from the text
        assert set(e["unseen"]) == set(e["objs"]) - set(shown.values())
    its = E.build_items("screen_items", 77, 3)
    for k in range(0, 12, 4):
        u, n0, i0, i1 = its[k:k + 4]
        assert u["views"] == n0["views"] == i0["views"] == i1["views"] and (u["x"], u["z"]) == (n0["x"], n0["z"])
        assert u["cls"] == "unseen" and n0["cls"] == i0["cls"] == "empty" and i1["front_obj"] == i1["x"]
    # the exact reference against X34 v2's sampled one
    for s in range(200):
        log = E.make_log(9_299_000_000 + s, np.random.default_rng(s)); fr = E.fronts(log, np.random.default_rng(1))
        if fr:
            f, (_, p) = next(iter(fr["unseen"].items()))
            ref = G.reference(log["m"], {c: (None if v == "wall" else v) for c, v in log["seen"].items()
                                         if c in log["m"].allowed() or v not in (None, "wall")}, f, None, False, n=4000)
            assert abs(ref.p - p) < 5 * ref.se + 1e-9
            break


def test_reference_by_rejection():
    """The exact reference against the real level: among fresh worlds, how often each reference value comes true."""
    pytest.importorskip("minigrid")
    from wf.research.ob2 import episodes as E
    eps, _ = E.build_episodes("screen", 78, 150, 0.1)
    u = [e for e in eps if e["cls"] == "unseen"]; p = np.array([e["p"] * len(e["unseen"]) for e in u])
    hit = np.array([e["front_obj"] is not None for e in u], float)
    assert abs(hit.mean() - p.mean()) < 4 * math.sqrt((p * (1 - p)).sum()) / len(u)


def test_gate_and_statistics():
    assert auc([1, 2], [0, 1]) == 0.875
    sets = ["u"] * 4 + ["n0"] * 4 + ["i0"] * 4 + ["i1"] * 4
    L = [-1.0] * 4 + [-6.0] * 8 + [4.0] * 4
    assert competence(sets, L, [0.27] * 4)["competent"]
    assert not competence(sets, [-6.0] * 12 + [4.0] * 4, [0.27] * 4)["competent"]
    assert list(np.round(A.holm([0.01, 0.04, 0.03, 0.5]), 3)) == [0.04, 0.09, 0.09, 0.5]
    r = A.paired([1.0, 1.2, 0.8, 1.1]); assert A.reading(r, 0.01) == "difference: positive"
    r = A.paired([0.01, -0.02, 0.0, 0.02]); assert A.reading(r, 0.9) == "no difference"


def test_trainer_matches_reference_loss_and_blinding(tmp_path):
    pytest.importorskip("peft")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from wf.research.ob2 import train as T
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, head_dim=16)
    m = get_peft_model(Qwen3ForCausalLM(cfg), LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
    T.init_lora(m, 3)
    b = [(np.arange(3, 12), np.array([0, 0, 1, 1, 0, 0, 1, 0, 1], np.float32)), (np.arange(5, 10), np.array([0, 1, 0, 1, 1], np.float32))]
    ids, w = T.pad(b, 0, torch.device("cpu"))
    got = T.token_logp(m, ids, w > 0)
    att = (torch.arange(ids.shape[1])[None] < torch.tensor([[9], [5]])).long()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lp = torch.log_softmax(m(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
    want = lp.gather(-1, ids[:, 1:, None])[..., 0][w[:, 1:] > 0]
    assert torch.allclose(got, want, atol=0.05)
    st = T.get_lora(m); T.init_lora(m, 4); T.set_lora(m, st)
    assert all(torch.equal(a, b_) for a, b_ in zip(T.get_lora(m).values(), st.values()))
    with pytest.raises(ValueError):
        T.run_seed(None, None, tmp_path, tmp_path / "x", 1, {}, ("S", "P"), torch.device("cpu"), [], [], blind=True)
