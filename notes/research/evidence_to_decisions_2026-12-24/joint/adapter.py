"""CPU rendering, tokenizer audit and fail-closed scoring primitives. No job launcher."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time
import uuid

from wf.evidence_processing import model, stimuli, run as native
from wf.research.ds import models
from .instrument import H, TAG, REV, inventory, manifest, rows

PIN = {
    native: "c70242e0a775b7d067181cb91fb1d2cd68014b26f270fc65958f76a51e643d60",
    model: "eb3819499edb66ef06588db5c06cbe6147a5fd6762eaf63212daf5285b599984",
    stimuli: "bcce6f000d310d9bf491262b814923cc007ffb10fbfbe2e0ae0368a9c7a3e5f9",
    models: "3e2904b1733cbb9a21db015c6659a34918783a64bdfcc9ffc66e38c0b051c15f",
}
PATHS = {"bfloat16": "bfloat16", "repeat_bfloat16": "bfloat16", "float32": "float32"}
TOKEN_FIELDS = ("yes_id", "no_id", "input_sha256", "n_tokens")


def verify_sources():
    for module, digest in PIN.items():
        if sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected native dependency: " + module.__name__)
    if models.ROSTER[TAG].revision != REV:
        raise ValueError("unexpected model revision")


def verify():
    verify_sources()
    frozen = json.loads(Path(__file__).with_name("manifest.json").read_text())
    if H(frozen) != H(manifest()):
        raise ValueError("instrument drift")


def token_row(tok, spec, r):
    ids, answer = models.encode(tok, spec, r["messages"])
    model._check_scored_continuation(tok, spec, r["messages"], ids, answer)
    if not ids or len(set(answer)) != 2 or any(type(t) is not int or t < 0 for t in answer):
        raise ValueError("invalid prompt or answer IDs")
    # Probe every individual code substitution, even in the reduced profile design.
    lines = r["messages"][0]["content"].splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Scan of box "):
            for code in "JKMPV":
                altered = lines.copy()
                altered[i] = line[:-2] + code + "."
                alt, _ = models.render(tok, spec, [{"role": "user", "content": "\n".join(altered)}])
                if len(alt) != len(ids):
                    raise ValueError("report substitution changes rendered length")
    return dict(input_sha256=H(ids), yes_id=answer[0], no_id=answer[1], n_tokens=len(ids))


def token_audit(split, tok):
    if split not in ("practice", "technical"):
        raise ValueError("fixture only")
    spec = models.ROSTER[TAG]
    revision = getattr(tok, "init_kwargs", {}).get("_commit_hash")
    if revision not in (None, REV):
        raise ValueError("tokenizer revision mismatch")
    records = {r["key"]: token_row(tok, spec, r) for r in rows(split)}
    if len({(v["yes_id"], v["no_id"]) for v in records.values()}) != 1:
        raise ValueError("answer mapping drift")
    if len({v["input_sha256"] for v in records.values()}) != len(records):
        raise ValueError("tokenized prompt collision")
    counts = [v["n_tokens"] for v in records.values()]
    template = sha256(json.dumps(tok.chat_template, sort_keys=True).encode()).hexdigest()
    return dict(split=split, revision=REV, model=TAG, chat_template_sha256=template,
                ordered_keys_sha256=H(list(records)), total_tokens=sum(counts),
                median_tokens=statistics.median(counts), max_tokens=max(counts), records=records)


def code_hashes():
    here = Path(__file__).parent
    return {name: sha256((here/name).read_bytes()).hexdigest()
            for name in ("instrument.py", "adapter.py", "qualification.py", "manifest.json")}


def seal_receipt(split, path, meta, audit, digests, peak, seconds):
    """Detect accidental drift. An external custodian must retain the original seal."""
    identity = dict(model=TAG, dtype=PATHS[path], stage=split, pass_id=path,
                    code=native._code(), joint_code=code_hashes(),
                    spec_sha256=H(models.ROSTER[TAG].record()), tokenizer_revision=REV,
                    template_sha256=audit["chat_template_sha256"],
                    model_config_sha256=meta["model_config_sha256"],
                    manifest=audit["ordered_keys_sha256"])
    payload = dict(split=split, path=path, execution_id=uuid.uuid4().hex, identity=identity,
                   metadata=meta, audit_sha256=H(audit), scores_sha256=H(digests),
                   peak_allocated_bytes=peak, seconds_by_task=seconds)
    return dict(**payload, receipt_sha256=H(payload))


def score_path(split, path, backend, audit, sink):
    """Adapter for an externally admitted, already loaded native model.

    sink receives each completed row immediately. A custodian must retain the
    final receipt and run admission, retries, persistence and release separately.
    """
    verify()
    if split not in ("practice", "technical") or path not in PATHS:
        raise ValueError("unknown stage or path")
    if type(backend) is not model.EvidenceModel or backend.tag != TAG or backend.dtype != PATHS[path]:
        raise ValueError("unexpected model")
    if H(token_audit(split, backend._tok)) != H(audit):
        raise ValueError("token audit changed")
    import torch
    torch.cuda.reset_peak_memory_stats()
    times, digests = defaultdict(list), []
    for r in rows(split):
        start = time.perf_counter()
        values = backend.score(r["messages"])
        times[r["task"]].append(time.perf_counter()-start)
        model.validate_score(values)
        if audit["records"][r["key"]] != {k: values[k] for k in TOKEN_FIELDS}:
            raise ValueError("token disagreement")
        scored = dict(key=r["key"], prompt_sha256=r["prompt_sha256"], **values)
        digests.append(H(scored))
        sink(scored)
    return seal_receipt(split, path, backend.metadata(), audit, digests,
                        torch.cuda.max_memory_allocated(), {k: sum(v) for k, v in times.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("verify", "render", "tokenize"))
    p.add_argument("--split", choices=("practice", "technical", "development"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    verify()
    if a.mode == "verify":
        print("Verified design, oracle and native dependencies.")
        return
    if not a.split or not a.out:
        p.error("--split and --out required")
    if a.mode == "render":
        with a.out.open("x") as f:
            for r in rows(a.split):
                print(json.dumps(r, sort_keys=True), file=f)
        print(inventory(a.split)["ordered_keys_sha256"])
        return
    if not a.cache or not a.cache.is_dir() or a.split == "development":
        p.error("external local cache and practice/technical split required")
    import transformers
    if transformers.__version__ != model.STACK[1]:
        raise ValueError("native transformers version required")
    tok = transformers.AutoTokenizer.from_pretrained(
        models.ROSTER[TAG].hf_id, revision=REV, local_files_only=True,
        trust_remote_code=False, cache_dir=str(a.cache))
    audit = token_audit(a.split, tok)
    with a.out.open("x") as f:
        json.dump(audit, f, sort_keys=True)
    print({k: v for k, v in audit.items() if k != "records"})


if __name__ == "__main__":
    main()
