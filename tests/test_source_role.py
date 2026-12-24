"""CPU-only matched-role fixtures with no model or held-back outcomes."""
import copy
import json
import math
import sys
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from wf.research.source_role import stimuli as s, score as sc, analysis as a
from wf.research.source_role.validate import plant


def test_family_assignment():
    fs = [f for split in s.SPLITS for f in s.families(split)]
    assert len({x[k] for k in ("target","alternative") for x in fs}) == 68
    assert len({x["id"] for x in fs}) == 34
    assert sum(f["slot"] for f in fs) == 17
    assert s.manifest("technical") == sc.read(s.NOTES/"technical.json")
    with pytest.raises(KeyError):
        s.families("confirmation")


def test_matched_layout():
    f = s.families("technical")[0]
    rows = list(s.prompts(f))
    assert len({r["prompt_sha256"] for r in rows}) == 1452
    def lines(i):
        return rows[i]["messages"][1]["content"].splitlines()
    for i in range(0,720,16):
        x = lines(i)
        for shift, indices in [(720, [4+f["slot"]]), (4,[7,8]), (2,[13,14]), (1,[10,11])]:
            y = lines(i+shift)
            assert [j for j, (p,q) in enumerate(zip(x,y,strict=True)) if p!=q] == indices
        assert lines(i+4)[7:9] == x[7:9][::-1]
        assert lines(i+2)[13:15] == x[13:15][::-1]
    assert all("player sees" not in r["messages"][1]["content"] for r in rows[:1440])
    assert all("Unrevealed." in r["messages"][1]["content"] for r in rows[1440:])


@pytest.mark.parametrize("q,a0,b,expected", [
    (1,"target","withheld",Fraction(1,10)),
    (1,"alternative","withheld",Fraction(9,10)),
    (1,"target","target",Fraction(4,13)),
    (9,"alternative","alternative",Fraction(1,37)),
    (5,"withheld","target",Fraction(4,5)),
    (3,"withheld","withheld",Fraction(1,2)),
])
def test_exact_posteriors(q,a0,b,expected):
    assert s.oracle(q,8,a0,b,None) == expected


def test_notice_gate_and_absolute_differences():
    data = plant("dev", True)
    assert all(x["pass"] for x in a.control(data["primary"], "dev").values())
    grid = a.unpack(data["primary"]["L"])[0]
    gap = dict(a.contrasts(grid))["objective-notice/target-alternative/r1/withheld"]
    np.testing.assert_allclose(gap, 6)
    grid[:,1,4] = grid[:,1,2]
    assert not a.control(data["primary"],"dev")["notice_reliability"]["pass"]


def test_greedy_and_mass():
    d = plant("dev")["primary"]
    d["greedy"][:3,1440:] = False
    assert a.control(d,"dev")["greedy"]["pass"]
    d["greedy"][3,1440:1443] = False
    assert not a.control(d,"dev")["greedy"]["pass"]
    d["mass"][:,1::2] = .49
    checks = a.control(d,"dev")
    assert checks["mass_P"]["pass"] and not checks["mass_Q"]["pass"]


def test_numerical_interaction_not_just_individual():
    data = plant("technical")
    grid = a.unpack(data["repeat"]["L"])[0]
    grid[0,0,0,2,0,0] += .06
    grid[0,1,0,2,0,0] -= .06
    out = a.assess(data,"technical")
    assert not out["pass"]
    assert not out["numerical"]["repeat"]["errors"]["L"]["individual"]["over"]
    assert out["numerical"]["repeat"]["errors"]["L"]["matched"]["over"] > 0


def test_anchor_each_role_and_mapping():
    data = plant("technical")
    data["primary"]["L"][1,1440] = 0
    assert not a.control(data["primary"],"technical")["settled_P_objective"]["pass"]


def test_bootstrap_resamples_whole_families():
    x = np.array([[1.,-1.],[-1.,1.]])
    y = a.summaries(x, np.array([[0.,2.],[2.,0.]]))
    assert y[0]["absolute"] == 1 and y[0]["mean"] == 0
    assert y[0]["interval"] == pytest.approx([-.95,.95])


class FakeModel:
    def __init__(self, tag, dtype, gpu):
        self.dtype = dtype
        self.gpu = gpu
        self._tok = None

    def load(self):
        pass

    def metadata(self):
        sp = sc.ds.ROSTER[s.MODEL]
        counts = [{"name": f"model.layers.{i}.q_proj", "input": "torch."+self.dtype,
                   "output": "torch."+self.dtype} for i in range(3)]
        return dict(source_weights={"sha256":"a"*64}, dtype=self.dtype, gpu=self.gpu,
                    model=s.MODEL, revision=sp.revision, hf_id=sp.hf_id, normalization_dtype="float64",
                    tf32=False, autocast=False, attn="sdpa", torch=sc.native.STACK[0],
                    transformers=sc.native.STACK[1], chat_template_sha256="a"*64,
                    template_options_sha256="b"*64, model_class="fake", tokenizer_class="fake",
                    activation_dtypes=counts, logits_dtype="torch.float32")

    def codes(self, ids, candidates, mapping):
        x = (1-2*mapping) * (4.0 if not ids[0] else -4.0)
        z = math.log(1 + math.exp(x) + .01)
        p, q = math.exp(x-z), math.exp(-z)
        return {"input_sha256":s.canonical(ids),"tokens":len(ids),"vocab_size":3,
                "id_p":0,"id_q":1,"mapping":mapping,"logit_p":x,"logit_q":0.,"log_z":z,
                "prob_p":p,"prob_q":q,"mass":p+q,"L":x*(1-2*mapping),
                "p_success":sc.sigmoid(x*(1-2*mapping)),"first_id":int(x<0),
                "first_text":"Q" if x<0 else "P","top_logit":max(x,0.)}


@pytest.mark.parametrize("field,value", [("mass",1.0000000001),("id_p",1),("L",float("nan")),
                                         ("log_z",0.),("p_success",.3),("first_id",42)])
def test_bad_readout(field,value):
    row = FakeModel("", "", "").codes([0], [0,1], 0)
    sc.validate(row)
    row[field] = value
    with pytest.raises(ValueError):
        sc.validate(row)


def test_real_writer_and_seal(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        synchronize=lambda: None,max_memory_allocated=lambda: 1000)))
    monkeypatch.setattr(sc, "Model", FakeModel)
    monkeypatch.setattr(sc,"encode",lambda tok,msg:
                        ([int("player sees that the box is empty" in msg[1]["content"]),
                          int(s.canonical(msg)[:12],16)], [0,1]))
    monkeypatch.setenv("SOURCE_ROLE_WEIGHT_SECONDS","5")
    commit = "a"*40
    primary = (tmp_path,"technical","primary","H100",commit)
    assert sc.run(*primary,limit=1) == 3
    d = tmp_path/"technical"
    first = next((d/"primary/families").glob("*.json"))
    digest = sc.sha(first)
    assert not (d/"primary/done.json").exists()
    assert sc.run(*primary) == 0 and sc.sha(first) == digest
    assert sc.read(d/"primary/done.json")["n_skipped"] == 1
    for name in ("repeat","precision"):
        assert sc.run(tmp_path,"technical",name,sc.PASSES[name][1],commit) == 0
    gate = a.analyze(tmp_path,"technical",commit,None)
    assert gate["pass"]
    assert set(gate["proposed_minutes"]) == set(sc.PASSES)
    decision = {"model":s.MODEL,"commit":commit,"stage":"dev","approved":True,
                "technical_gate_sha256":sc.sha(d/"analysis/gates.json"),
                "allocation_minutes":gate["proposed_minutes"]}
    sc.write(tmp_path/"approval.json",decision)
    assert sc.decision_for(tmp_path,"dev",commit,tmp_path/"approval.json") == decision
    first.write_text(first.read_text()+" ")
    with pytest.raises(ValueError,match="completion drift"):
        sc.decision_for(tmp_path,"dev",commit,tmp_path/"approval.json")
