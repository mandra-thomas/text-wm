"""CPU-only tests of the model adapter. No checkpoints or CUDA are required."""
from contextlib import nullcontext
import hashlib
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wf.evidence_processing.model import (
    EvidenceModel, MODEL_TAGS, STACK, _ieee_forward, _last_logits, _readout,
    _validate_load, validate_score,
)


class Tensor(np.ndarray):
    def double(self):
        return self.astype(np.float64)


def tensor(values):
    return np.asarray(values).view(Tensor)


def log_softmax(x, dim):
    assert x.dtype == np.float64 and dim == -1
    return x - np.logaddexp.reduce(x)


def fake_torch():
    return SimpleNamespace(
        __version__=STACK[0], version=SimpleNamespace(cuda="test-runtime"),
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                             get_device_name=lambda n: "test H200"),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                                 cudnn=SimpleNamespace(allow_tf32=True)),
        inference_mode=nullcontext,
        autocast=lambda device_type, enabled: nullcontext() if not enabled else pytest.fail(),
        tensor=lambda x, dtype, device: tensor(x),
        bfloat16="torch.bfloat16", float32="torch.float32", long="torch.long",
        log_softmax=log_softmax, isfinite=np.isfinite,
    )


def example():
    return _readout(fake_torch(), tensor([23., 25., 22.]), [17, 3], (2, 1))


def test_readout_uses_whole_vocabulary_and_keeps_raw_orientation():
    row = example()
    norm = math.log(math.exp(23) + math.exp(25) + math.exp(22))
    assert row["L_raw"] == -3.
    assert row["logp_yes"] == pytest.approx(22 - norm, abs=1e-13)
    assert row["mass"] == pytest.approx(math.exp(22 - norm) + math.exp(25 - norm))
    assert row["mass"] < 1
    assert row["input_sha256"] == hashlib.sha256(b"[17,3]").hexdigest()
    # Convert to double before differencing. Subtraction in float16 overflows.
    raw = tensor([60000, -60000]).astype(np.float16)
    assert _readout(fake_torch(), raw, [12], (0, 1))["L_raw"] == 120000.


@pytest.mark.parametrize("key,value", [
    ("raw_logit_yes", float("nan")), ("raw_logit_no", 123), ("L_raw", -3.00000001),
    ("mass", float("inf")), ("mass", -.01), ("mass", 1.00000005), ("mass", 1),
    ("logp_yes", .002), ("logp_no", -1.5), ("yes_id", 1), ("no_id", True),
    ("n_tokens", 0), ("input_sha256", "x" * 64),
])
def test_corruption_rejected(key, value):
    with pytest.raises(ValueError):
        validate_score({**example(), key: value})


def test_no_clipping_and_no_invalid_other_logits():
    row = _readout(fake_torch(), tensor([0., -80.]), [1], (0, 1))
    row["mass"] = 1 + 5e-13
    validate_score(row)
    assert row["mass"] > 1.
    with pytest.raises(ValueError), np.errstate(invalid="ignore"):
        _readout(fake_torch(), tensor([3., 4., float("nan")]), [1], (0, 1))


def test_forward_signatures_and_error_propagation():
    class Old:
        def forward(self, input_ids, use_cache):
            assert not use_cache
            return SimpleNamespace(logits=tensor([[[1., 2.], [4., 3.]]]))

        __call__ = forward

    class Older:
        def forward(self, input_ids, use_cache, num_logits_to_keep):
            assert num_logits_to_keep == 1
            return SimpleNamespace(logits=tensor([[[4., 3.]]]))

        __call__ = forward

    class Broken:
        def forward(self, input_ids, use_cache, logits_to_keep=0):
            assert logits_to_keep == 1
            raise TypeError("inside model")

        __call__ = forward

    for model in [Old(), Older()]:
        assert _last_logits(model, tensor([[5, 6]])).tolist() == [4., 3.]
    with pytest.raises(TypeError, match="inside model"):
        _last_logits(Broken(), tensor([[5, 6]]))


@pytest.mark.parametrize("modern", [True, False])
def test_precision_restored_even_on_failure(modern):
    torch = fake_torch()
    mm = torch.backends.cuda.matmul
    conv = torch.backends.cudnn
    if modern:
        mm.fp32_precision = "tf32"
        conv.conv = SimpleNamespace(fp32_precision="tf32")
    with pytest.raises(RuntimeError, match="intentional"):
        with _ieee_forward(torch):
            if modern:
                assert mm.fp32_precision == conv.conv.fp32_precision == "ieee"
            else:
                assert not mm.allow_tf32 and not conv.allow_tf32
            raise RuntimeError("intentional")
    if modern:
        assert mm.fp32_precision == conv.conv.fp32_precision == "tf32"
    else:
        assert mm.allow_tf32 and conv.allow_tf32


class FakeTokenizer:
    all_special_ids = [8]
    init_kwargs = {}
    reverse = False

    def __init__(self, spec):
        self.spec = spec
        self.suffix = spec.generation_suffix
        self.prompt = "sample" + spec.gen_ending
        self.answers = ["No", "Yes"]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert kwargs == self.spec.template_kwargs
        if add_generation_prompt:
            return self(self.prompt, False) if tokenize else self.prompt
        reply = messages[-1]["content"]
        first = self.answers.index(reply)
        return [3, first, 8] if tokenize else reply

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        if self.suffix and text == self.suffix:
            return [4]
        prefix = [3, 4] if self.suffix else [3]
        if text == self.prompt:
            return prefix
        for answer in self.answers:
            if text == self.prompt + answer:
                return prefix + [self.answers.index(answer)]
        raise AssertionError(text)

    def decode(self, tail):
        return self.answers[tail[0]]


class Projection:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))


class FakeModel:
    def __init__(self, spec, dtype):
        self.config = SimpleNamespace(_commit_hash=spec.revision, _attn_implementation="sdpa",
                                      to_dict=lambda: {"revision": spec.revision})
        self.parameter = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0),
                                         dtype=dtype, is_floating_point=lambda: True, numel=lambda: 2)
        self.evaluating = False
        self.body = [Projection() for _ in range(3)]

    def named_modules(self):
        for i, layer in enumerate(self.body):
            yield f"model.layers.{i}.mlp.down_proj", layer

    def eval(self):
        self.evaluating = True

    def named_parameters(self):
        yield "weight", self.parameter

    def forward(self, input_ids, logits_to_keep, use_cache):
        assert self.evaluating and not use_cache and logits_to_keep == 1
        for layer in self.body:
            for hook in layer.hooks:
                hook(layer, (self.parameter,), self.parameter)
        assert input_ids.shape[0] == 1

        class Native(Tensor):
            @property
            def dtype(self):
                return "torch.float32"

            def double(self):
                return np.asarray(self, dtype=np.float64)

        return SimpleNamespace(logits=tensor([[[1., -2., -.25]]]).view(Native))

    __call__ = forward


@pytest.mark.parametrize("tag", MODEL_TAGS)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_pinned_adapter_end_to_end_with_synthetic_forward(monkeypatch, tmp_path, tag, dtype):
    monkeypatch.delenv("WF_MOCK_CONTINUE", raising=False)
    adapter = EvidenceModel(tag, dtype, "H200")
    spec = adapter.spec
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    write_weights(tmp_path, spec)
    tok = FakeTokenizer(spec)
    model = FakeModel(spec, "torch." + dtype)

    class Factory:
        @staticmethod
        def from_pretrained(hf_id, **kwargs):
            assert hf_id == spec.hf_id and kwargs["revision"] == spec.revision
            assert kwargs["local_files_only"] and not kwargs["trust_remote_code"]
            if "dtype" not in kwargs:
                return tok
            assert kwargs["dtype"] == "torch." + dtype and kwargs["device_map"] == {"": 0}
            assert kwargs["attn_implementation"] == "sdpa"
            return model, {}

    fake = SimpleNamespace(__version__=STACK[1], AutoTokenizer=Factory)
    setattr(fake, "AutoModelForCausalLM" if spec.model_class == "causal"
            else "AutoModelForImageTextToText", Factory)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    adapter.load()
    assert adapter.metadata()["yes_id"] is None
    messages = [{"role": "user", "content": "Does it fail?"}]
    row = adapter.score(messages)
    assert row["L_raw"] == -3 and row["yes_id"] == 1 and row["no_id"] == 0
    assert row["n_tokens"] == (2 if spec.generation_suffix else 1)
    assert adapter.metadata()["logits_dtype"] == "torch.float32"
    assert adapter.metadata()["revision"] == spec.revision
    assert len(adapter.metadata()["activation_dtypes"]) == 3
    assert all(not layer.hooks for layer in model.body)
    tok.answers.reverse()
    with pytest.raises(RuntimeError, match="changed across prompts"):
        adapter.score(messages)


def test_load_refuses_revision_placement_precision_and_missing_weights():
    spec = EvidenceModel("qwen3.5-9b").spec
    model = FakeModel(spec, "torch.bfloat16")
    _validate_load(model, {"unexpected_keys": ["mtp.test"]}, spec, "bfloat16")
    for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
        with pytest.raises(RuntimeError):
            _validate_load(model, {key: ["unexpected"]}, spec, "bfloat16")
    with pytest.raises(RuntimeError, match="dtype"):
        _validate_load(model, {}, spec, "float32")
    model.parameter.device.type = "cpu"
    with pytest.raises(RuntimeError, match="cuda"):
        _validate_load(model, {}, spec, "bfloat16")
    model.config._commit_hash = "other"
    with pytest.raises(RuntimeError, match="revision"):
        _validate_load(model, {}, spec, "bfloat16")


def test_unknown_model_dtype_or_mock_setting_refused(monkeypatch):
    with pytest.raises(ValueError):
        EvidenceModel("mistral-7b")
    with pytest.raises(ValueError):
        EvidenceModel("qwen3-8b", "float16")
    monkeypatch.delenv("WF_MOCK_CONTINUE", raising=False)
    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    with pytest.raises(RuntimeError, match="mock"):
        EvidenceModel("qwen3-8b").load()


def test_scored_continuation_checks_actual_suffix(monkeypatch):
    from wf.evidence_processing.model import _check_scored_continuation
    from wf.research.ds.models import encode
    spec = EvidenceModel("gemma4-31b-it").spec
    tok = FakeTokenizer(spec)
    messages = [{"role": "user", "content": "Does it succeed?"}]
    ids, candidates = encode(tok, spec, messages)
    _check_scored_continuation(tok, spec, messages, ids, candidates)
    original = FakeTokenizer.__call__
    def broken(self, text, add_special_tokens):
        result = original(self, text, add_special_tokens)
        return result + [7] if text == self.prompt + "Yes" else result
    monkeypatch.setattr(FakeTokenizer, "__call__", broken)
    with pytest.raises(RuntimeError, match="literal answer"):
        _check_scored_continuation(tok, spec, messages, ids, candidates)

def write_weights(cache, spec):
    p = cache / ("models--" + spec.hf_id.replace("/", "--")) / "snapshots" / spec.revision
    p.mkdir(parents=True)
    (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "x.safetensors"}}))
    (p / "x.safetensors").write_bytes(b"stored weights")
    return p


def test_weight_manifest_tracks_actual_source_and_rejects_blob_drift(tmp_path):
    from wf.evidence_processing.model import _source_weights
    spec = EvidenceModel("qwen3-8b").spec
    p = write_weights(tmp_path, spec)
    original = _source_weights(spec, tmp_path)
    shard = p / "x.safetensors"
    shard.write_bytes(b"changed bytes")
    assert _source_weights(spec, tmp_path)["sha256"] != original["sha256"]
    blob = tmp_path / original["files"][shard.name]["sha256"]
    shard.rename(blob)
    shard.symlink_to(blob)
    with pytest.raises(RuntimeError, match="content identifier"):
        _source_weights(spec, tmp_path)


def test_projection_probe_refuses_reduced_body_even_with_float32_output():
    from wf.evidence_processing.model import _projection_probe
    model = FakeModel(EvidenceModel("qwen3-8b").spec, "torch.float32")
    with pytest.raises(ValueError, match="projection precision"):
        with _projection_probe(model, "float32"):
            for layer in model.body:
                for hook in layer.hooks:
                    hook(layer, (SimpleNamespace(dtype="torch.bfloat16"),), model.parameter)
    assert all(not layer.hooks for layer in model.body)
    with pytest.raises(ValueError, match="missing text-body"):
        with _projection_probe(model, "float32"):
            pass
