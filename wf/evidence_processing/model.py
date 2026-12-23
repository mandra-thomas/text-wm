"""Pinned first-reply scoring for the evidence-processing experiments.

Every forward receives one complete, unpadded prompt. The raw contrast is
Yes minus No, including on failure questions. The analysis orients the forms.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import platform
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from wf.research.ds.models import ROSTER, encode, render, _ids

MODEL_TAGS = ("gemma4-31b-it", "qwen3-8b", "olmo2-7b-instruct", "qwen3.5-9b")
STACK = ("2.14.1+cu126", "5.23.0")
TOL = 1e-12


def _source_weights(spec, cache):
    """Hash the actual pinned safetensors index and every named weight shard before loading."""
    snapshot = Path(cache) / ("models--" + spec.hf_id.replace("/", "--")) / "snapshots" / spec.revision
    index = snapshot / "model.safetensors.index.json"
    if (snapshot / "model.safetensors").exists() or not index.is_file():
        raise RuntimeError("expected a single indexed safetensors checkpoint")
    files = {}
    names = set(json.loads(index.read_text())["weight_map"].values())
    if not names or any(Path(n).name != n or not n.endswith(".safetensors") for n in names):
        raise RuntimeError("invalid shard names in pinned weight index")
    for name in [index.name, *sorted(names)]:
        path = snapshot / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # The Hub cache normally names LFS blobs by their SHA-256.
        blob = path.resolve(strict=True).name
        if re.fullmatch(r"[0-9a-f]{64}", blob) and digest != blob:
            raise RuntimeError("weight bytes differ from cache content identifier")
        files[name] = {"bytes": path.stat().st_size, "sha256": digest}
    return {"files": files, "sha256": hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def validate_projection_dtypes(records, dtype):
    """Attest selected, observed text-body boundaries. This cannot inspect every kernel."""
    allowed = {"torch." + dtype, "torch.float32"}
    if not isinstance(records, list) or not records:
        raise ValueError("missing text-body projection measurements")
    layers = set()
    for rec in records:
        layer = re.search(r"(?:^|\.)layers\.(\d+)\.", rec["name"])
        if not layer or rec["input"] not in allowed or rec["output"] not in allowed:
            raise ValueError("unexpected text-body projection precision")
        layers.add(int(layer.group(1)))
    if len(layers) < 3:
        raise ValueError("insufficient text-body projection coverage")


@contextmanager
def _projection_probe(model, dtype):
    """Inspect projection inputs and outputs during the first real forward in each process."""
    records, handles = [], []
    def hook(name):
        def read(_module, inputs, output):
            records.append({"name": name, "input": str(inputs[0].dtype), "output": str(output.dtype)})
        return read
    try:
        for name, module in model.named_modules():
            if (re.search(r"(?:^|\.)layers\.\d+\.", name)
                    and name.endswith((".q_proj", ".o_proj", ".down_proj"))
                    and not any(x in name for x in ("vision", "visual", "audio"))):
                handles.append(module.register_forward_hook(hook(name)))
        yield records
        validate_projection_dtypes(records, dtype)
    finally:
        for handle in handles:
            handle.remove()


def validate_score(row: dict) -> None:
    """Apply the same unrounded double-precision checks on write and reload."""
    for key in ("raw_logit_yes", "raw_logit_no", "logp_yes", "logp_no", "L_raw", "mass"):
        value = row.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid or missing {key}")
    for key in ("yes_id", "no_id", "n_tokens"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"invalid or missing {key}")
    if row["n_tokens"] == 0 or row["yes_id"] == row["no_id"]:
        raise ValueError("empty prompt or coincident candidate IDs")
    digest = row.get("input_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid token digest")

    yes, no, mass = row["logp_yes"], row["logp_no"], row["mass"]
    if max(yes, no) > TOL or not 0 <= mass <= 1 + TOL:
        raise ValueError("log probability or candidate mass out of range")
    if abs(mass - (math.exp(yes) + math.exp(no))) > TOL:
        raise ValueError("candidate mass disagrees with log probabilities")
    if (row["L_raw"] != row["raw_logit_yes"] - row["raw_logit_no"]
            or abs(row["L_raw"] - (yes - no)) > TOL):
        raise ValueError("contrast disagrees with logits or log probabilities")


def _validate_load(model, info: dict, spec, dtype: str) -> dict:
    """Refuse unintended revisions, placement, loading failures and precision."""
    loaded = getattr(model.config, "_commit_hash", None)
    if loaded is not None and loaded != spec.revision:
        raise RuntimeError(f"model revision mismatch: {loaded}")
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"{key}: {list(info[key])[:5]}")
    unexpected = info.get("unexpected_keys") or []
    for key in unexpected:
        if not spec.unexpected_keys_allowed or not re.search(spec.unexpected_keys_allowed, key):
            raise RuntimeError(f"unexpected model parameter: {key}")

    text_config = getattr(model.config, "text_config", model.config)
    attention = getattr(text_config, "_attn_implementation", None)
    if attention != "sdpa":
        raise RuntimeError(f"unexpected text attention implementation: {attention!r}")
    counts = Counter()
    for name, param in model.named_parameters():
        if param.device.type != "cuda" or param.device.index != 0:
            raise RuntimeError(f"{name} is not on cuda:0")
        if not param.is_floating_point():
            raise RuntimeError(f"non-floating parameter {name}: {param.dtype}")
        counts[str(param.dtype)] += param.numel()
    requested = f"torch.{dtype}"
    # Some native model classes preserve individual layers in float32.
    if (not counts or counts.most_common(1)[0][0] != requested
            or set(counts) - {requested, "torch.float32"}):
        raise RuntimeError(f"parameter dtype mismatch for {dtype}: {dict(counts)}")
    return {"parameter_counts_by_dtype": dict(counts), "attn": attention,
            "reported_model_revision": loaded, "allowed_unexpected_keys": len(unexpected)}


@contextmanager
def _ieee_forward(torch):
    """Disable TF32 for this forward and restore the caller's backend settings."""
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    if hasattr(matmul, "fp32_precision") and hasattr(cudnn, "conv"):
        backends, attr, value = (matmul, cudnn.conv), "fp32_precision", "ieee"
    else:
        backends, attr, value = (matmul, cudnn), "allow_tf32", False
    saved = [(backend, getattr(backend, attr)) for backend in backends]
    try:
        for backend, _ in saved:
            setattr(backend, attr, value)
            if getattr(backend, attr) != value:
                raise RuntimeError("could not disable TF32")
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            yield
    finally:
        for backend, previous in saved:
            setattr(backend, attr, previous)


def _last_logits(model, ids):
    """Use explicit forward parameters and never retry an internal type error."""
    params = inspect.signature(model.forward).parameters
    opts = {"use_cache": False}
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in params:
            opts[key] = 1
            break
    logits = model(input_ids=ids, **opts).logits
    if len(logits.shape) != 3 or logits.shape[0] != 1 or logits.shape[1] not in (1, ids.shape[1]):
        raise RuntimeError(f"invalid batch or sequence shape: {tuple(logits.shape)}")
    return logits[0, -1]


def _check_scored_continuation(tok, spec, messages, ids, candidates):
    """Check literal answers against the actual scored suffix, without stripping it."""
    rendered_ids, text = render(tok, spec, messages)
    if rendered_ids != ids:
        raise RuntimeError("rendered scoring prefix changed")
    for answer, candidate in zip(("Yes", "No"), candidates):
        full = _ids(tok(text + answer, add_special_tokens=False))
        if full != ids + [candidate]:
            raise RuntimeError("literal answer does not extend scored prefix by its single token")


def _readout(torch, logits, ids: list[int], candidates: tuple[int, int]) -> dict:
    if not all(0 <= index < logits.shape[0] for index in candidates):
        raise ValueError("candidate outside vocabulary")
    native = logits.double()
    logp = torch.log_softmax(native, dim=-1)
    # Check the entire vocabulary, even when an invalid value is outside the pair.
    if not torch.isfinite(logp).all().item():
        raise ValueError("non-finite vocabulary log probabilities")
    yes_id, no_id = candidates
    yes, no = native[[yes_id, no_id]].tolist()
    lp_yes, lp_no = logp[[yes_id, no_id]].tolist()
    row = {
        "raw_logit_yes": yes, "raw_logit_no": no,
        "logp_yes": lp_yes, "logp_no": lp_no,
        "L_raw": yes - no, "mass": math.exp(lp_yes) + math.exp(lp_no),
        "yes_id": yes_id, "no_id": no_id, "n_tokens": len(ids),
        "input_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
    }
    validate_score(row)
    return row


class EvidenceModel:
    """A single offline, revision-pinned model on one visible CUDA device."""

    def __init__(self, tag: str, dtype: str = "bfloat16", expected_gpu: str | None = None):
        if tag not in MODEL_TAGS or dtype not in ("bfloat16", "float32"):
            raise ValueError(f"unsupported model or dtype: {tag}, {dtype}")
        self.tag, self.dtype, self.expected_gpu = tag, dtype, expected_gpu
        self.spec = ROSTER["olmo2-7b" if tag == "olmo2-7b-instruct" else tag]
        self._model = self._tok = None
        self._candidates: tuple[int, int] | None = None
        self._meta: dict[str, Any] = {}

    def load(self) -> None:
        if any(name.startswith("WF_") and ("MOCK" in name or name.endswith("_TEST"))
               and value.lower() not in ("", "0", "false") for name, value in os.environ.items()):
            raise RuntimeError("test or mock environment flag set for real scoring")
        if self._model is not None:
            return
        import torch
        import transformers

        stack = (str(torch.__version__), str(transformers.__version__))
        if stack != STACK:
            raise RuntimeError(f"expected torch and transformers {STACK}, received {stack}")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("one visible CUDA device required")
        gpu = torch.cuda.get_device_name(0)
        if self.expected_gpu and self.expected_gpu.upper() not in gpu.upper():
            raise RuntimeError(f"unexpected GPU: {gpu}")
        spec = self.spec
        cache = os.environ["HF_HUB_CACHE"]
        source_weights = _source_weights(spec, cache)
        kwargs = {"revision": spec.revision, "local_files_only": True, "trust_remote_code": False,
                  "cache_dir": cache}
        tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, **kwargs)
        tok_revision = getattr(tok, "init_kwargs", {}).get("_commit_hash")
        if tok_revision is not None and tok_revision != spec.revision:
            raise RuntimeError(f"tokenizer revision mismatch: {tok_revision}")
        cls = (transformers.AutoModelForCausalLM if spec.model_class == "causal"
               else transformers.AutoModelForImageTextToText)
        model, info = cls.from_pretrained(
            spec.hf_id, **kwargs, device_map={"": 0}, dtype=getattr(torch, self.dtype),
            output_loading_info=True, attn_implementation="sdpa", use_safetensors=True,
        )
        model.eval()
        config_bytes = json.dumps(model.config.to_dict(), sort_keys=True, default=str).encode()
        template_bytes = json.dumps(getattr(tok, "chat_template", None), sort_keys=True).encode()
        self._meta = {
            "source_weights": source_weights, "activation_dtypes": None,
            "model_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "chat_template_sha256": hashlib.sha256(template_bytes).hexdigest(),
            "template_options_sha256": hashlib.sha256(json.dumps(spec.record(), sort_keys=True).encode()).hexdigest(),
            "model": self.tag, "hf_id": spec.hf_id, "revision": spec.revision,
            "model_class": type(model).__name__, "tokenizer_class": type(tok).__name__,
            "reported_tokenizer_revision": tok_revision,
            "torch": stack[0], "transformers": stack[1], "python": platform.python_version(),
            "cuda_runtime": torch.version.cuda, "gpu": gpu, "dtype": self.dtype,
            "batch_size": 1, "padding": "none", "use_cache": False,
            "autocast": False, "tf32": False, "normalization_dtype": "float64",
            "logits_dtype": None, "yes_id": None, "no_id": None,
            **_validate_load(model, info, spec, self.dtype),
        }
        self._tok, self._model = tok, model

    def metadata(self) -> dict:
        if self._model is None:
            raise RuntimeError("load the model before collecting metadata")
        return json.loads(json.dumps(self._meta))

    def score(self, messages: list[dict]) -> dict:
        if self._model is None:
            raise RuntimeError("load the model before scoring")
        import torch

        # Always rederive reply IDs, including when scoring a resumed family.
        ids, candidates = encode(self._tok, self.spec, messages)
        _check_scored_continuation(self._tok, self.spec, messages, ids, candidates)
        if self._candidates is not None and self._candidates != candidates:
            raise RuntimeError("Yes/No token IDs changed across prompts")
        with _ieee_forward(torch):
            x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            if self._meta["activation_dtypes"] is None:
                with _projection_probe(self._model, self.dtype) as seen:
                    logits = _last_logits(self._model, x)
                self._meta["activation_dtypes"] = seen
            else:
                logits = _last_logits(self._model, x)
            actual = str(logits.dtype)
            if actual not in {f"torch.{self.dtype}", "torch.float32"}:
                raise RuntimeError(f"unexpected logit dtype {actual}")
            if self._meta["logits_dtype"] not in (None, actual):
                raise RuntimeError("logit dtype changed across prompts")
            row = _readout(torch, logits, ids, candidates)
        self._meta.update(logits_dtype=actual, yes_id=candidates[0], no_id=candidates[1])
        self._candidates = candidates
        return row
