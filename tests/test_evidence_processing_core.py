"""Exact-oracle, matching, checkpoint and gate tests. No model or GPU is needed."""
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import product
import json
import math

import pytest

from wf.evidence_processing import run
from wf.evidence_processing.stimuli import (BASE, CHANCES, LEVELS, PANEL_COUNTS, PRIORS,
                                           SEQUENCES, TASKS, canonical_hash, families,
                                           oracle, prompts, sensor)


def test_exact_sensor_and_all_posteriors():
    assert tuple(map(sum, zip(*CHANCES.values()))) == (100, 100)
    assert [oracle(50, [k])["posterior"] for k in LEVELS] == [.1, .25, .5, .75, .9]
    assert len(SEQUENCES) == len(set(SEQUENCES)) == 20
    for prior, history in product(PRIORS, BASE + SEQUENCES):
        independent = [k for k in history if k != "copy"]
        odds = Fraction(prior, 100-prior)*Fraction(3)**sum(independent)
        ref = odds / (1+odds)
        answer = oracle(prior, history)
        assert answer["posterior"] == float(ref)
        assert (answer["numerator"], answer["denominator"]) == (ref.numerator, ref.denominator)
        assert answer["log_odds"] == pytest.approx(math.log(odds))
        assert answer["last_evidence"] == pytest.approx(
            0 if not history or history[-1] == "copy" else math.log(3)*history[-1])
        assert answer["total_evidence"] == pytest.approx(math.log(3)*sum(independent))
    assert oracle(50, (1, "copy"))["posterior"] == .75
    assert oracle(50, (1, 1))["posterior"] == .9


@pytest.mark.parametrize("p,h", [(0, ()), (50, ("copy",)), (50, (1, "copy", 1)),
                                  (10, (3,)), (50, (True,)), (75, (1, "1"))])
def test_invalid_oracle(p, h):
    with pytest.raises(ValueError):
        oracle(p, h)


def test_split_uniqueness_fixed_prefix_and_balance():
    smoke, dev, confirm = families("smoke"), families("dev"), families("confirm", 20)
    assert len(smoke) == 2 and len(dev) == 48
    assert families("confirm", 5) == confirm[:5]
    with pytest.raises(ValueError):
        families("confirm")
    all_f = smoke + dev + confirm
    assert len({f["box"] for f in all_f}) == len(all_f)
    for f in all_f:
        assert f["target"] != f["other"]
        pairs = [(code, pos, k) for m in range(5) for pos, (code, k) in enumerate(sensor(f, m))]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            assert len({(x[a], x[b]) for x in pairs}) == 25
    with pytest.raises(ValueError):
        prompts(dict(dev[0], symbols=["K"]*5))


def test_prompt_table_and_only_intended_differences():
    f = families("dev")[0]
    panels = {panel: prompts(f, panel) for panel in PANEL_COUNTS}
    assert {k: len(v) for k,v in panels.items()} == PANEL_COUNTS
    rows = [r for panel in panels.values() for r in panel]
    assert len({r["key"] for r in rows}) == len(rows)
    assert len({r["prompt_sha256"] for r in rows}) == len(rows)
    ab = {}
    for r in rows:
        text = r["messages"][0]["content"]
        assert canonical_hash(r["messages"]) == r["prompt_sha256"]
        assert f["family_id"] not in text
        assert r["polarity"] == (1 if r["question"] in ("success", "new") else -1)
        lines = text.splitlines()
        codes = {k: code for code, k in sensor(f, r["mapping"])}
        for k, code in codes.items():
            u, v = CHANCES[k]
            assert f"{code} | {u} | {v}" in lines
        reports = [s.split("Report code: ")[1][0] for s in lines if "Report code:" in s]
        assert reports == [codes[r["history"][0] if k == "copy" else k] for k in r["history"]]
        if r["kind"] == "source":
            assert r["truth"] == int(r["history"][-1] != "copy")
        if r["kind"] == "curve":
            assert r["truth"] is None and "Verified inventory" not in text
            index = (r["mapping"], r["task"], r["question"])
            if r["panel"] == "ab":
                ab[index + (tuple(r["history"]),)] = lines
            if r["panel"] == "d":
                # Prefix stripping must reproduce the original single-report prompt exactly.
                assert lines[:-4] + lines[-3:] == ab[index + ((r["history"][0],),)]
    for (mapping, task, q, history), lines in ab.items():
        for t in TASKS:
            partner = ab[mapping, t, q, history]
            diff = [a for a,b in zip(lines, partner, strict=True) if a != b]
            assert len(diff) == int(t != task)
            assert all(s.startswith("Selected task:") for s in diff)
        if history:
            sham = ab[mapping, task, q, (0,)]
            assert sum(a != b for a,b in zip("\n".join(lines), "\n".join(sham), strict=True)) == int(history != (0,))
        else:
            assert not any("Report code:" in line for line in lines)


def test_manifest_counts_and_disjoint_subsets():
    smoke, s = run.manifest("smoke")
    dev, d = run.manifest("dev")
    repeat, r = run.manifest("dev", "repeat")
    assert (s["key_count"], d["key_count"], r["key_count"]) == (368, 8832, 368)
    assert repeat == dev[:2] and smoke != repeat
    assert not {x["prompt_sha256"] for g in smoke for x in g} & {x["prompt_sha256"] for g in dev for x in g}
    assert Counter(row["kind"] for g in dev for row in g) == {"curve": 8640, "settled": 192}
    with pytest.raises(ValueError):
        run.manifest("confirm")


TAG = "qwen3-8b"


class Device:
    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def max_memory_allocated():
        return 42


class Fake:
    calls = 0

    def __init__(self, tag, dtype, gpu):
        self.spec = run._spec(tag)
        self.dtype = dtype
        self.gpu = gpu
        self.scored = False

    def load(self):
        pass

    def metadata(self):
        files = {k: {"bytes": 1, "sha256": canonical_hash(k)}
                 for k in ("model.safetensors.index.json", "mock.safetensors")}
        return {"source_weights": {"files": files, "sha256": canonical_hash(files)},
                "tf32": False, "autocast": False, "attn": "sdpa",
                "parameter_counts_by_dtype": {"torch."+self.dtype: 200},
                "activation_dtypes": [{"name": f"model.layers.{i}.down_proj",
                                       "input": "torch."+self.dtype, "output": "torch."+self.dtype}
                                      for i in range(3)] if self.scored else None,
                "model": TAG, "dtype": self.dtype, "hf_id": self.spec.hf_id,
                "torch": run.STACK[0], "transformers": run.STACK[1], "gpu": self.gpu,
                "revision": self.spec.revision, "model_config_sha256": canonical_hash(self.dtype),
                "chat_template_sha256": canonical_hash("fixed"),
                "template_options_sha256": hashlib.sha256(json.dumps(self.spec.record(), sort_keys=True).encode()).hexdigest(),
                "yes_id": 4 if self.scored else None, "no_id": 5 if self.scored else None,
                "logits_dtype": "torch."+self.dtype if self.scored else None}

    def score(self, messages):
        Fake.calls += 1
        self.scored = True
        return {"raw_logit_yes": 2., "raw_logit_no": 1., "L_raw": 1.,
                "mass": math.exp(-1)+math.exp(-2), "logp_yes": -1., "logp_no": -2.,
                "n_tokens": 300, "yes_id": 4, "no_id": 5, "input_sha256": canonical_hash(messages)}


def preflight(adapter, rows):
    return {r["key"]: (r["prompt_sha256"], 300, 4, 5) for r in rows}


def execute(p, stage="smoke", pass_id="primary", dtype="bfloat16", gpu="test", **kwargs):
    return run.execute(p, TAG, stage, pass_id, dtype, gpu, factory=Fake,
                       cuda=Device, preflight=preflight, **kwargs)


def test_interrupted_resumed_and_independent_repeat(tmp_path):
    p = tmp_path / TAG / "smoke" / "primary"
    Fake.calls = 0
    assert execute(tmp_path, limit_families=1) == 3
    assert not (p / "done.json").exists() and Fake.calls == 184
    first = (p / "families/smoke-000000.json").read_bytes()
    with pytest.raises(ValueError, match="identity drift"):
        execute(tmp_path, gpu="changed")
    assert execute(tmp_path) == 0 and Fake.calls == 368
    assert first == (p / "families/smoke-000000.json").read_bytes()
    rows, identity, done = run.read_pass(tmp_path, TAG, "smoke")
    assert len(rows) == 368 and done["n_scored"] == done["n_skipped"] == 1
    assert execute(tmp_path) == 0 and Fake.calls == 368
    assert execute(tmp_path, pass_id="repeat") == 0 and Fake.calls == 736
    assert run.read_pass(tmp_path, TAG, "smoke", "repeat")[0] == rows
    assert execute(tmp_path, pass_id="precision", dtype="float32", gpu="larger") == 0
    assert Fake.calls == 1104
    assert canonical_hash(identity) == done["identity_sha256"]


@pytest.mark.parametrize("mode", ["seal", "metadata", "score", "duplicate", "missing", "extra"])
def test_refuse_bad_unit_before_skip(tmp_path, mode):
    assert execute(tmp_path, limit_families=1) == 3
    path = tmp_path / TAG / "smoke/primary/families/smoke-000000.json"
    unit = json.loads(path.read_text())
    if mode == "metadata":
        unit["records"][0]["task"] = "N"
    if mode == "score":
        unit["records"][0]["score"]["mass"] = 1.5
    if mode == "duplicate":
        unit["records"][1] = unit["records"][0]
    if mode == "missing":
        unit["records"].pop()
    if mode == "extra":
        path.with_name("bad.json").write_bytes(path.read_bytes())
    unit.pop("sha256")
    unit["sha256"] = "wrong" if mode == "seal" else canonical_hash(unit)
    path.write_text(json.dumps(unit))
    with pytest.raises(ValueError):
        execute(tmp_path)


def test_command_refusals(tmp_path):
    with pytest.raises(ValueError, match="invalid scoring"):
        execute(tmp_path, pass_id="precision")
    with pytest.raises(ValueError, match="missing stage decision"):
        execute(tmp_path, stage="dev")
    with pytest.raises(ValueError, match="missing stage decision"):
        execute(tmp_path, stage="d")
    with pytest.raises(ValueError, match="missing or linked"):
        execute(tmp_path, pass_id="repeat")
    with pytest.raises(ValueError):
        execute(tmp_path, stage="confirm")
    assert execute(tmp_path, requested_stop=lambda: True) == 3


def test_gate_decision_attaches_to_exact_completed_stage(tmp_path):
    assert execute(tmp_path) == 0
    assert execute(tmp_path, pass_id="repeat") == 0
    assert execute(tmp_path, pass_id="precision", dtype="float32") == 0
    _, identity, _ = run.read_pass(tmp_path, TAG, "smoke")
    gate = tmp_path / TAG / "smoke/gates.json"
    decision = tmp_path / "decision.json"
    for status in (True, False):
        gate.write_text(json.dumps({"pass": status, "model": TAG, "stage": "smoke",
                                    "repeat_status": "pass", "precision_status": "pass",
                                    "pass_done_sha256": pass_hashes(tmp_path, "smoke"),
                                    "primary_identity_sha256": canonical_hash(identity)}))
        rec = {"model": TAG, "stages": ["dev"], "authorized": True,
               "gate_sha256": {"smoke": run._digest(gate)}}
        decision.write_text(json.dumps(rec))
        if status:
            assert run._decision(tmp_path, TAG, "dev", decision) == rec
            gate.write_text(gate.read_text()+"\n")
        with pytest.raises(ValueError, match="prerequisite"):
            run._decision(tmp_path, TAG, "dev", decision)


def test_corruption_after_completion_is_refused(tmp_path):
    assert execute(tmp_path) == 0
    p = tmp_path / TAG / "smoke/primary"
    checkpoint = p / "families/smoke-000001.json"
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="seal"):
        run.read_pass(tmp_path, TAG, "smoke")
    checkpoint.write_bytes(original)
    done = json.loads((p / "done.json").read_text())
    done["timings"][0]["seconds"] += 1
    (p / "done.json").write_text(json.dumps(done))
    with pytest.raises(ValueError, match="timing"):
        execute(tmp_path)


def test_stale_stage_cannot_be_used_for_admission(tmp_path):
    gate = tmp_path / TAG / "dev" / "gates.json"
    gate.parent.mkdir(parents=True)
    decision = tmp_path / "decision.json"
    for precision in ("pending", "fail", "infeasible", "pass"):
        gate.write_text(json.dumps({"model": TAG, "stage": "dev", "pass": True,
                                    "repeat_status": "pass", "precision_status": precision}))
        decision.write_text(json.dumps({"authorized": True, "model": TAG, "stages": ["c"],
                                        "gate_sha256": {"dev": run._digest(gate)}}))
        with pytest.raises(ValueError, match="extension trigger" if precision == "pass" else "numerical admission"):
            run._decision(tmp_path, TAG, "c", decision)

def pass_hashes(root, stage):
    return {name: run._digest(root/TAG/stage/name/"done.json") for name in run.PASSES
            if (root/TAG/stage/name/"done.json").exists()}


def authorize_dev(root, precision=True):
    assert execute(root, limit_families=1) == 3
    assert execute(root) == execute(root, pass_id="repeat") == 0
    if precision:
        assert execute(root, pass_id="precision", dtype="float32") == 0
    _, identity, _ = run.read_pass(root, TAG, "smoke")
    gate = root/TAG/"smoke/gates.json"
    gate.write_text(json.dumps({"pass": True, "model": TAG, "stage": "smoke",
                                "repeat_status": "pass",
                                "precision_status": "pass" if precision else "infeasible",
                                "precision_reason": "" if precision else "memory, test GPU, allocation failed",
                                "pass_done_sha256": pass_hashes(root, "smoke"),
                                "primary_identity_sha256": canonical_hash(identity)}))
    path = root/"decision.json"
    path.write_text(json.dumps({"model": TAG, "stages": ["dev"], "authorized": True,
                                "gate_sha256": {"smoke": run._digest(gate)}}))
    return path


def test_stale_gate_rejects_validly_resealed_changed_precision_pass(tmp_path):
    decision = authorize_dev(tmp_path)
    assert run._decision(tmp_path, TAG, "dev", decision)["authorized"]
    folder = tmp_path/TAG/"smoke/precision"
    checkpoint = folder/"families/smoke-000000.json"
    unit = run._read(checkpoint)
    score = unit["records"][6]["score"]
    score.update(raw_logit_yes=8., L_raw=7., logp_no=-8., mass=math.exp(-1)+math.exp(-8))
    unit.pop("sha256")
    unit["sha256"] = canonical_hash(unit)
    checkpoint.write_text(json.dumps(unit))
    done = run._read(folder/"done.json")
    done["hashes"]["families/"+checkpoint.name] = run._digest(checkpoint)
    (folder/"done.json").write_text(json.dumps(done))
    assert run.read_pass(tmp_path, TAG, "smoke", "precision")[0][6]["score"]["L_raw"] == 7.
    with pytest.raises(ValueError, match="completion changed"):
        run._decision(tmp_path, TAG, "dev", decision)


def test_late_completed_precision_pass_invalidates_infeasibility(tmp_path):
    decision = authorize_dev(tmp_path, precision=False)
    assert run._decision(tmp_path, TAG, "dev", decision)["authorized"]
    assert execute(tmp_path, pass_id="precision", dtype="float32") == 0
    with pytest.raises(ValueError, match="completed pass set"):
        run._decision(tmp_path, TAG, "dev", decision)


def test_primary_path_bound_to_smoke_before_scoring(tmp_path):
    decision = authorize_dev(tmp_path)
    before = Fake.calls
    with pytest.raises(ValueError, match="approved primary configuration drift"):
        execute(tmp_path, stage="dev", decision=decision, gpu="different")
    assert Fake.calls == before


def test_attempt_receipts_cover_partial_load_checkpoint_and_resume(tmp_path):
    assert execute(tmp_path, limit_families=1) == 3
    assert execute(tmp_path) == 0
    records = [run._read(path) for path in (tmp_path/TAG/"smoke/primary/attempts").glob("*.json")]
    assert len(records) == 2
    partial, final = sorted(records, key=lambda r: r["n_skipped"])
    assert partial["status"] == "clean_stop" and final["status"] == "complete"
    assert partial["n_scored"] == final["n_scored"] == 1
    assert final["resume_validation_seconds"] > 0
    for r in records:
        assert r["peak_memory_bytes"] == 42 and r["checkpoint_seconds"] > 0
        assert r["wall_seconds"] >= r["load_seconds"] + r["checkpoint_seconds"]


def test_prior_record_must_explain_exclusion_and_match_across_stages(tmp_path):
    dev = {"triggers": {"c": False}}
    record = {"disposition": "skipped", "reason": "No prior trigger", "trigger": False, "model": TAG}
    decision = {"prior_stage_decision": record}
    run._prior_disposition(tmp_path, TAG, "d_check", decision, dev)
    for bad in ({"reason": ""}, {"model": "wrong"}, {"trigger": True}, {"disposition": "ran"}):
        with pytest.raises(ValueError):
            run._prior_disposition(tmp_path, TAG, "d_check", {"prior_stage_decision": {**record, **bad}}, dev)
    path = tmp_path/TAG/"d_check/primary/identity.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"decision": decision}))
    run._prior_disposition(tmp_path, TAG, "d", decision, dev)
    with pytest.raises(ValueError, match="different prior decisions"):
        run._prior_disposition(tmp_path, TAG, "d", {"prior_stage_decision": {**record, "reason": "changed"}}, dev)


def test_new_weight_bytes_block_paired_precision_before_scoring(tmp_path, monkeypatch):
    assert execute(tmp_path) == 0
    before = Fake.calls
    original = Fake.metadata

    def changed(self):
        meta = original(self)
        source = meta["source_weights"]
        source["files"]["mock.safetensors"]["sha256"] = canonical_hash("replacement")
        source["sha256"] = canonical_hash(source["files"])
        return meta

    monkeypatch.setattr(Fake, "metadata", changed)
    with pytest.raises(ValueError, match="configuration mismatch: source_weights"):
        execute(tmp_path, pass_id="precision", dtype="float32")
    assert Fake.calls == before


def test_prior_disposition_binds_completed_failed_gate(tmp_path, monkeypatch):
    gate_path = tmp_path/TAG/"c/gates.json"
    gate_path.parent.mkdir(parents=True)
    gate_path.write_text(json.dumps({"model": TAG, "stage": "c", "pass": False}))
    dev = {"triggers": {"c": True}}
    record = {"disposition": "failed", "reason": "No registered prior response", "trigger": True,
              "model": TAG, "gate_sha256": {"c": run._digest(gate_path)}}
    decision = {"prior_stage_decision": record, "gate_sha256": {"dev": "dev_gate"}}
    monkeypatch.setattr(run, "_gate_files", lambda *a, **kw: {"decision": decision})
    run._prior_disposition(tmp_path, TAG, "d_check", decision, dev)
    record["disposition"] = "ran"
    with pytest.raises(ValueError, match="contradicts"):
        run._prior_disposition(tmp_path, TAG, "d_check", decision, dev)
    record["disposition"] = "failed"
    gate_path.write_text(gate_path.read_text()+"\n")
    with pytest.raises(ValueError, match="unbound"):
        run._prior_disposition(tmp_path, TAG, "d_check", decision, dev)


@pytest.mark.parametrize("invalid", ["false", "true", 0, 1, None])
def test_inherited_precision_flag_must_be_boolean(tmp_path, invalid):
    from wf.evidence_processing.run import _gate_files
    with pytest.raises(ValueError, match="must be boolean"):
        _gate_files(tmp_path, "qwen3-8b", "smoke", {"pass_done_sha256": {},
                    "precision_inherited": invalid}, False)
