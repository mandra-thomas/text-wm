from collections import Counter, defaultdict
import copy
import json
from hashlib import sha256
import math
import re

import pytest

from . import adapter as ad, instrument as it
from .qualification import check


def test_lock_and_joint():
    ad.verify()
    assert it.enumerate_oracle()["prior_report_pairs"] == 625
    assert it.posterior(1, -1) == it.posterior(-1, 1) == it.F(1, 2)
    with pytest.raises(ValueError):
        it.posterior(True, 2)
    for state in ((0, 0), (0, 1), (1, 0), (1, 1)):
        assert tuple(it.transition(state, a) for a in it.ACTIONS) == state


def test_broken_sensor_preserving_normalization(monkeypatch):
    monkeypatch.setitem(it.ep.CHANCES, -2, (35, 4))
    monkeypatch.setitem(it.ep.CHANCES, -1, (25, 8))
    with pytest.raises(ValueError, match="posterior"):
        it.enumerate_oracle()


def test_independent_surfaces_and_mapping_balance():
    used = set(it.ep._OBJECTS)
    seen = set()
    for split in it.DESIGNS:
        f = it.split_spec(split)
        assert not used.intersection(f["group_ids"])
        used.update(f["group_ids"])
        for r in it.rows(split):
            assert r["prompt_sha256"] not in seen
            seen.add(r["prompt_sha256"])
            if r["settled"] is None:
                body = r["messages"][0]["content"]
                table = re.findall(r"^([JKMPV]) \| (\d+) \| (\d+)$", body, re.M)
                display = {code: (int(a), int(b)) for code, a, b in table}
                scans = re.findall(r"Scan of box ([AB])\. Report code: (\w)\.", body)
                assert "".join(s[0] for s in scans) == ("BA" if r["order"] else "AB")
                assert [display[dict(scans)[a]] for a in it.ACTIONS] == [it.ep.CHANCES[k] for k in r["k"]]
    assert len(seen) == 6660


def test_counterfactuals_and_exact_support():
    histories = defaultdict(set)
    goals = defaultdict(set)
    counts = Counter()
    for r in it.rows("technical"):
        b = r["messages"][0]["content"].splitlines()
        assert b[-3].endswith(f"box {r['action']}.")
        assert "Selected auxiliary task:" in "\n".join(b) if r["task"] != "omit" else not any(
            x.startswith("Selected auxiliary task:") for x in b)
        histories[r["pair_id"], r["task"], r["question"]].add(tuple(b[:-3]+b[-2:]))
        goals[r["pair_id"], r["action"], r["question"]].add(
            tuple(x for x in b if not x.startswith("Selected auxiliary task:")))
        z = [a+k for a, k in zip(r["prior"], r["k"])]
        counts[r["naming"], r["order"], r["task"], r["mapping"]] += 1
        counts["optimal", (z[0] > z[1])-(z[1] > z[0])] += 1
    assert len(histories) == 640 and len(goals) == 320
    assert all(len(g) == 1 for g in [*histories.values(), *goals.values()])
    assert counts["optimal", 1] == counts["optimal", -1] == 560
    assert counts["optimal", 0] == 160
    assert len([v for g, v in counts.items() if len(g) == 4 and v == 16]) == 80
    p = it.profile_audit()
    assert p["close_low"]["gap"] == p["close_high"]["gap"] == "9/140"
    for level in ("low", "high"):
        a, b = p[level+"_prior"], p[level+"_report"]
        assert a["gap"] == b["gap"] == "3/20" and a["lower"] == b["lower"]
        assert (a["prior_steps"], a["report_steps"]) == (1, 0)
        assert (b["prior_steps"], b["report_steps"]) == (0, 1)


class Stub:
    """Literal answer tokens on an otherwise character-level CPU test tokenizer."""
    chat_template = "synthetic"

    def __init__(self, bad=False):
        self.bad = bad

    def __call__(self, text, add_special_tokens=False):
        for t, n in (("Yes", 1), ("No", 2)):
            if text.endswith(t):
                return self(text[:-len(t)]) + [n]
        return [ord(c) for c in text.replace("code: J.", "code: JJ.") if c] if self.bad else list(map(ord, text))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        text = messages[0]["content"]
        text += ad.models.ROSTER[it.TAG].gen_ending if add_generation_prompt else (
            ad.models.ROSTER[it.TAG].gen_ending.removesuffix(ad.models.ROSTER[it.TAG].generation_suffix)
            + messages[1]["content"])
        return self(text) if tokenize else text

    def decode(self, seq):
        return {1: "Yes", 2: "No"}[seq[0]]


def test_preflight_rejects_bad_code_substitution():
    r = next(r for r in it.rows("practice") if r["k"] is not None)
    spec = ad.models.ROSTER[it.TAG]
    assert ad.token_row(Stub(), spec, r)["yes_id"] == 1
    with pytest.raises(ValueError, match="substitution"):
        ad.token_row(Stub(True), spec, r)
    with pytest.raises(ValueError, match="fixture"):
        ad.token_audit("development", Stub())


def planted(split, plant=None):
    expected = list(it.rows(split))
    audit = ad.token_audit(split, Stub())
    runs = {}
    for path, dtype in ad.PATHS.items():
        data = []
        for r in expected:
            i = it.ACTIONS.index(r["action"])
            z = 5*(2*r["settled"][i]-1) if r["settled"] else math.log(3)*(r["prior"][i]+r["k"][i])
            raw, mass = z*r["polarity"], .98
            if plant:
                raw, mass = plant(path, r, raw, mass)
            lp_no = math.log(mass)-math.log1p(math.exp(raw))
            data.append(dict(key=r["key"], prompt_sha256=r["prompt_sha256"], L_raw=raw,
                             raw_logit_yes=raw, raw_logit_no=0, logp_yes=lp_no+raw, logp_no=lp_no,
                             mass=mass, **audit["records"][r["key"]]))
        spec = ad.models.ROSTER[it.TAG]
        opts = sha256(json.dumps(spec.record(), sort_keys=True).encode()).hexdigest()
        files = {"model.safetensors.index.json": dict(bytes=16384, sha256=it.H("index")),
                 "model-00001-of-00001.safetensors": dict(bytes=62540000000, sha256=it.H("shard"))}
        dt = "torch." + dtype
        probes = [dict(name=f"model.language_model.layers.{i}.self_attn.q_proj", input=dt, output=dt)
                  for i in range(3)]
        meta = dict(model=it.TAG, hf_id=spec.hf_id, revision=it.REV, dtype=dtype, attn="sdpa",
                    torch=ad.model.STACK[0], transformers=ad.model.STACK[1],
                    source_weights=dict(files=files, sha256=it.H(files)),
                    chat_template_sha256=audit["chat_template_sha256"],
                    template_options_sha256=opts, yes_id=1, no_id=2,
                    model_class="SyntheticModel", tokenizer_class="Stub", gpu="SyntheticGPU",
                    reported_model_revision=it.REV, reported_tokenizer_revision=it.REV,
                    model_config_sha256=it.H(["synthetic", dtype]), python="3.12.0",
                    cuda_runtime="12.6", parameter_counts_by_dtype={dt: 31270000000},
                    activation_dtypes=probes, logits_dtype=dt, allowed_unexpected_keys=0,
                    batch_size=1, padding="none", autocast=False, tf32=False, use_cache=False,
                    normalization_dtype="float64")
        runs[path] = data, ad.seal_receipt(split, path, meta, audit, [it.H(v) for v in data],
                                          130000000000, {r["task"]: 1.0 for r in expected})
    return audit, runs


@pytest.mark.parametrize("split", ["practice", "technical"])
def test_synthetic_pass_and_empty(split):
    assert check(split, None, {})["status"] == "pending"
    audit, runs = planted(split)
    assert check(split, audit, runs)["status"] == "technical pass"
    stale = copy.deepcopy(runs)
    stale["float32"][0][0]["key"] = "tampered"
    with pytest.raises(ValueError, match="receipt"):
        check(split, audit, stale)
    runs.pop("float32")
    assert check(split, audit, runs)["status"] == "pending"


@pytest.mark.parametrize("plant,field", [
    (lambda p, r, x, m: (-x if r["question"] == "failure" else x, m), "settled/A/failure/0"),
    (lambda p, r, x, m: (x, .1 if r["action"] == "B" else m), "mass/uncertain/N/B/success"),
    (lambda p, r, x, m: (0 if r["k"] else x, m), "rank/better-B/success"),
    (lambda p, r, x, m: (-x if r["mapping"] == 4 and r["k"] else x, m), "rank/map-4/mean"),
    (lambda p, r, x, m: (x + .11 if p == "repeat_bfloat16" else x, m), "repeat_bfloat16/score"),
])
def test_rejection(plant, field):
    d = check("practice", *planted("practice", plant))
    assert d["status"] == "not assessable"
    assert not {**d["checks"]["bfloat16"], **d["numerical"]}[field]["pass"]


def test_precision_flips_on_equal_truth_are_diagnostic():
    def shift(path, r, raw, mass):
        if path == "float32" and r["k"] == [0, 0] and r["prior"] == [0, 0] and r["action"] == "A":
            return raw + .01*r["polarity"], mass
        return raw, mass

    report = check("practice", *planted("practice", shift))
    row = report["numerical"]["float32/margin"]
    assert report["status"] == "technical pass"
    assert row["sign_changes"] == 15 and row["unique_sign_changes"] == 0


def test_no_unique_optimum_precision_flip_even_if_tiny():
    def shift(path, r, raw, mass):
        if r["k"] == [2, 0] and r["action"] == "A" and r["mapping"] == 0:
            return (.01 if path == "float32" else -.01)*r["polarity"], mass
        return raw, mass

    report = check("practice", *planted("practice", shift))
    row = report["numerical"]["float32/margin"]
    assert row["maximum"] < .021 and row["unique_sign_changes"] == 3 and not row["pass"]
    assert report["status"] == "not assessable"


@pytest.fixture(scope="module")
def practice():
    return planted("practice")


def altered(practice):
    audit, runs = practice
    return copy.deepcopy(audit), {p: (data, copy.deepcopy(r)) for p, (data, r) in runs.items()}


def reseal(r):
    r["receipt_sha256"] = it.H({k: v for k, v in r.items() if k != "receipt_sha256"})


def test_relabel_bfloat16_as_float32_with_fresh_identity(practice):
    audit, runs = altered(practice)
    data, primary = runs["bfloat16"]
    fake = copy.deepcopy(primary["metadata"])
    fake["dtype"] = "float32"
    # Recompute ALL hashes and request a fresh execution ID. Actual measurements expose the reuse.
    runs["float32"] = data, ad.seal_receipt(
        "practice", "float32", fake, audit, [it.H(v) for v in data], 130000000000, {"N": 1.0})
    with pytest.raises(ValueError, match="precision"):
        check("practice", audit, runs)


@pytest.mark.parametrize("key,bad", [
    ("hf_id", "bogus/model"), ("reported_model_revision", "unmatched"),
    ("reported_tokenizer_revision", "unmatched"), ("tf32", True),
    ("autocast", True), ("use_cache", True), ("normalization_dtype", "float16"),
    ("template_options_sha256", "a"*64), ("batch_size", 2), ("padding", "left"),
    ("attn", "eager"), ("parameter_counts_by_dtype", {"torch.float32": 0}),
    ("parameter_counts_by_dtype", {"torch.float32": 1, "torch.bfloat16": 1}),
    ("logits_dtype", "torch.bfloat16"), ("activation_dtypes", []),
    ("cuda_runtime", "inconsistent"), ("torch", "other"), ("source_weights", {"sha256": "x"}),
])
def test_resealed_false_metadata(practice, key, bad):
    audit, runs = altered(practice)
    r = runs["float32"][1]
    r["metadata"][key] = bad
    reseal(r)
    with pytest.raises(ValueError):
        check("practice", audit, runs)


@pytest.mark.parametrize("bad", ["projection", "metadata", "weight_hash", "weight_file",
                                 "weight_path", "code", "execution", "resource", "timing",
                                 "omitted_timing", "unsealed"])
def test_sealed_identity_and_resource_failures(practice, bad):
    audit, runs = altered(practice)
    r = runs["float32"][1]
    m = r["metadata"]
    w = m["source_weights"]
    if bad == "projection":
        m["activation_dtypes"][1]["output"] = "torch.bfloat16"
    elif bad == "metadata":
        del m["reported_model_revision"]
    elif bad == "weight_hash":
        w["sha256"] = "2"*64
    elif bad == "weight_file":
        w["files"]["model.safetensors.index.json"]["sha256"] = "x"*64
        w["sha256"] = it.H(w["files"])
    elif bad == "weight_path":
        w["files"]["../escape.safetensors"] = w["files"].pop("model-00001-of-00001.safetensors")
        w["sha256"] = it.H(w["files"])
    elif bad == "code":
        r["identity"]["joint_code"]["instrument.py"] = "a"*64
    elif bad == "execution":
        r["execution_id"] = runs["bfloat16"][1]["execution_id"]
    elif bad == "resource":
        r["peak_allocated_bytes"] = 0
    elif bad == "timing":
        r["seconds_by_task"] = {"N": 0.0}
    elif bad == "omitted_timing":
        del r["seconds_by_task"]
    elif bad == "unsealed":
        r["seconds_by_task"] = {"N": 2.0}
    if bad != "unsealed":
        reseal(r)
    with pytest.raises(ValueError):
        check("practice", audit, runs)


def test_rehashed_false_token_totals(practice):
    audit, runs = altered(practice)
    audit.update(total_tokens=0, median_tokens=0, max_tokens=0)
    for _, receipt in runs.values():
        receipt["audit_sha256"] = it.H(audit)
        reseal(receipt)
    with pytest.raises(ValueError, match="token summaries"):
        check("practice", audit, runs)


def test_stable_named_ties_and_marginal_ranking():
    def plant(path, r, raw, mass):
        if r["task"] in ("A", "B"):
            return 0.0, mass
        if (r["task"] == "N" and r["mapping"] == 0 and
                (tuple(zip(r["prior"], r["k"])) in
                 [it.PROFILES[g] for g in ("close_low", "close_high", "wide")])):
            return -raw, mass
        return raw, mass
    d = check("technical", *planted("technical", plant))
    assert d["status"] == "technical pass"
    for path in ad.PATHS:
        ties = d["score_ties"][path]
        for task in ("A", "B"):
            for q in ("success", "failure", "mean"):
                assert ties[f"uncertain/{task}/{q}/unique"] == {"n": 70, "ties": 70}
                assert ties[f"uncertain/{task}/{q}/equal"] == {"n": 10, "ties": 10}
        assert d["checks"][path]["rank/map-0/mean"]["correct"] == 11
        assert d["checks"][path]["rank/better-A/mean"]["correct"] == 32
        assert d["descriptive_neutral_rank_by_side_and_map"][path]["better-A/map-0/mean"] == {
            "correct": 4, "n": 7}
