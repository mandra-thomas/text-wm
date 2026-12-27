"""Use the same singleton tensor for a prompt regardless of loader padding.

The caller loads the verified checkpoint and tokenizer with the pinned study
backend. Its mask is authoritative. Internal masked tokens or pad substitutions
violate this protocol and must be investigated at the input source.
"""
import hashlib
import json
import math
from pathlib import Path

INFERENCE_SHA = "2b6bc9c05d4149f5874b9d5f6f7c769b06ec14b01bc39dc3fafb998f6430c362"
REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"


def canonical_tokens(tokens, mask, pad_id):
    """Reject holes or right padding. Keep every unmasked ID, even a pad ID."""
    if len(tokens) != len(mask) or not tokens or any(bit not in (0,1) for bit in mask):
        raise ValueError("Missing or invalid singleton mask")
    try:
        offset = mask.index(1)
    except ValueError:
        raise ValueError("Fully masked prompt") from None
    if not all(mask[offset:]) or any(token != pad_id for token in tokens[:offset]):
        raise ValueError("Expected only a masked prefix of known pad IDs")
    return list(tokens[offset:])


def paired_sign_range(before, after):
    """Exact sensitivity of a strict positive ranking to two conventions."""
    if not all(math.isfinite(x) for x in (before, after)):
        raise ValueError("Nonfinite comparison")
    return (min(before, after) > 0, max(before, after) > 0)


def measure(backend, model, tokenizer, messages, tokens, mask, precision):
    """Score the primary convention, its repeat and a separate padding stress."""
    if hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest() != INFERENCE_SHA:
        raise ValueError("Unrecognized inference implementation")
    if backend.MODELS["gemma"][1] != REVISION or backend.CANDIDATES["gemma"] != (10784,3771):
        raise ValueError("Unexpected model or answer tokens")
    if precision not in ("bf16", "fp32") or model.training:
        raise ValueError("Expected a supported evaluation model")
    expected_dtype = "torch.bfloat16" if precision == "bf16" else "torch.float32"
    if str(model.dtype) != expected_dtype:
        raise ValueError("Precision mismatch")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Missing padding token")
    clean = canonical_tokens(tokens, mask, pad_id)
    encoded, _ = backend.encode(tokenizer, "gemma", messages)
    if clean != encoded:
        raise ValueError("The physical prompt differs from the sealed message")
    def single(extra):
        arrays = backend.left_pad([clean], pad_id, extra)
        value, = backend.forward(model, *arrays, backend.CANDIDATES["gemma"])
        yes, no, log_yes, log_no = value
        if not all(math.isfinite(x) for x in value):
            raise ValueError("Nonfinite answer")
        return dict(logits=[yes,no], logprobs=[log_yes,log_no], score=yes-no)

    primary = single(0)
    repeat = single(0)
    if primary != repeat:
        raise ValueError("Singleton repeat failed exact reproduction")
    stress = single(7)
    return dict(primary=primary, repeat=repeat, stress=stress, precision=precision,
                candidate_ids=list(backend.CANDIDATES["gemma"]), revision=REVISION,
                backend_sha256=INFERENCE_SHA, n_tokens=len(clean),
                n_masked_input=len(tokens)-len(clean),
                token_sha256=hashlib.sha256(json.dumps(clean).encode()).hexdigest())
