"""Resumable scoring and sealed, partition-local reading for one native model."""
from __future__ import annotations

import fcntl
import json
import math
from pathlib import Path
import time

from wf.evidence_processing import run as base
from wf.evidence_processing.model import EvidenceModel, validate_projection_dtypes
from wf.evidence_processing.stimuli import canonical_hash
from .design import TAG, NOTES, SPLITS, partition, verify_frozen

PASSES = ("primary", "repeat", "precision")


def settings(stage, path, pin):
    if (stage not in ("technical", "development") or path not in PASSES
            or (stage == "technical") != (pin is None)):
        raise ValueError("invalid stage, path or technical pin")
    fp = path == "precision"
    return {"model": TAG, "stage": stage, "pass_id": path, "dtype": "float32" if fp else "bfloat16",
            "expected_gpu": "H200" if fp else "H100", "technical_sha256": pin}


def _sources():
    files = sorted(Path(__file__).parent.glob("*.py"))
    files += [NOTES / s for s in ("PROTOCOL.md", "manifest.json", "prompts.jsonl.gz", "upstream.json")]
    return {p.name: base._digest(p) for p in files}


def _summary(split, path):
    groups = partition(split, path)
    return {"split": split, "family_ids": [g[0]["family_id"] for g in groups],
            "key_count": sum(map(len, groups)), "literal_rows_sha256": verify_frozen(),
            "keys_sha256": canonical_hash([r["key"] for g in groups for r in g])}


def _validate(identity, cfg, summary):
    base._verify_identity(identity, cfg, summary)
    m = identity["metadata"]
    counts = m["parameter_counts_by_dtype"]
    if (identity["sgu_sources"] != _sources() or cfg["expected_gpu"] not in m["gpu"].upper()
            or max(counts, key=counts.get) != "torch."+cfg["dtype"]
            or set(counts)-{"torch.float32", "torch."+cfg["dtype"]}
            or any(n <= 0 for n in counts.values())
            or (m["tf32"], m["autocast"], m["attn"], m["use_cache"], m["normalization_dtype"],
                m["padding"], m["batch_size"]) != (False, False, "sdpa", False, "float64", "none", 1)):
        raise ValueError("source, GPU or forward identity drift")


def _paired(a, b, precision=False):
    allowed = {"dtype", "parameter_counts_by_dtype", "model_config_sha256", "gpu"} if precision else set()
    if ({k: v for k, v in a["metadata"].items() if k not in allowed}
            != {k: v for k, v in b["metadata"].items() if k not in allowed}):
        raise ValueError("paired path configuration mismatch")


def _oriented(rows):
    return [r["score"]["L_raw"] * (1 if r["polarity"] == "y" else -1) for r in rows]


def _check(unit, expected, identity, checks=None):
    rows = base._check_unit(unit, expected, canonical_hash(identity), checks)
    if unit["oriented_log_odds"] != _oriented(rows):
        raise ValueError("oriented log odds disagree with raw records")
    runtime = unit["runtime"]
    validate_projection_dtypes(runtime["activation_dtypes"], identity["dtype"])
    if runtime["logits_dtype"] not in {"torch.float32", "torch."+identity["dtype"]}:
        raise ValueError("logit dtype drift")
    components = unit["components"]
    if (set(components) != {r["split"] for r in rows}
            or any(not math.isfinite(x) or x <= 0 for x in components.values())
            or sum(components.values()) != unit["seconds"]):
        raise ValueError("invalid component timing")
    return rows


def folder(root, split, path):
    stage = "technical" if split == "technical" else "development"
    return root / "scores" / stage / path / split


def read(root, split, path, pin=None):
    """Validate one partition. There is no sibling-directory scan or shared done file."""
    directory = folder(root, split, path)
    cfg = settings("technical" if split == "technical" else "development", path, pin)
    summary = _summary(split, path)
    identity = base._read(directory / "identity.json")
    _validate(identity, cfg, summary)
    done = base._read(directory / "done.json")
    files = base._unit_files(directory, summary)
    rows, timings, hashes = [], [], {"identity.json": base._digest(directory / "identity.json")}
    for group in partition(split, path):
        fid = group[0]["family_id"]
        file = files[fid]
        unit = base._read(file)
        rows.extend(_check(unit, group, identity))
        if unit["runtime"] != done["runtime"]:
            raise ValueError("inconsistent runtime")
        hashes["families/"+file.name] = base._digest(file)
        timings.append({"family_id": fid, "seconds": unit["seconds"],
                        **{k+"_seconds": v for k, v in unit["components"].items()}})
    if (done["hashes"] != hashes or done["identity_sha256"] != canonical_hash(identity)
            or done["n_prompts"] != len(rows) or done["families"] != timings
            or done["peak_memory_bytes"] <= 0 or not math.isfinite(done["load_seconds"])
            or done["load_seconds"] <= 0 or len({r["score"]["input_sha256"] for r in rows}) != len(rows)):
        raise ValueError("partition seal or token uniqueness failed")
    return rows, identity, done


def _binding(records):
    return {r["key"]: base._score_signature(r["score"]) for r in records}


def panel(root, split, pin=None):
    data = {p: read(root, split, p, pin) for p in PASSES}
    primary, identity, done = data["primary"]
    binding = _binding(primary)
    paths = {}
    for path, (rows, ident, info) in data.items():
        _paired(identity, ident, path == "precision")
        if any(binding[k] != v for k, v in _binding(rows).items()):
            raise ValueError("paired token sequence changed")
        if path == "repeat" and info["runtime"] != done["runtime"]:
            raise ValueError("repeated runtime changed")
        if split != "technical":
            _, approved, old = read(root, "technical", path)
            _paired(approved, ident)
            if info["runtime"] != old["runtime"]:
                raise ValueError("technical runtime changed")
        paths[path] = {"done_sha256": base._digest(folder(root, split, path) / "done.json"),
                       "gpu": ident["metadata"]["gpu"], "families": info["families"],
                       "load_seconds": info["load_seconds"], "peak_memory_bytes": info["peak_memory_bytes"],
                       "n_prompts": len(rows)}
    return {p: data[p][0] for p in PASSES}, paths


def _score_group(group, adapter, cuda, preflight, binding, directory, identity, receipt):
    fid = group[0]["family_id"]
    file = directory / "families" / (fid+".json")
    start = time.perf_counter()
    checks, preflight_times = {}, {}
    for split in SPLITS:
        subset = [r for r in group if r["split"] == split]
        if not subset:
            continue
        before = time.perf_counter()
        tokens = preflight(adapter, subset)
        if binding is not None and any(binding[k] != v for k, v in tokens.items()):
            raise ValueError("paired token sequence changed")
        checks.update(tokens)
        preflight_times[split] = time.perf_counter()-before
    if len({v[2:] for v in checks.values()}) != 1 or len(checks) != len(group):
        raise ValueError("incomplete preflight or candidate drift")
    if file.exists():
        unit = base._read(file)
        _check(unit, group, identity, checks)
        receipt["resume_validation_seconds"] += time.perf_counter()-start
        receipt["n_skipped"] += 1
        return unit
    records, components = [], {}
    start = time.perf_counter()
    for split in SPLITS:
        subset = [r for r in group if r["split"] == split]
        if not subset:
            continue
        for row in subset:
            score = adapter.score(row["messages"])
            records.append({**{k: v for k, v in row.items() if k != "messages"}, "score": score})
        cuda.synchronize()
        end = time.perf_counter()
        components[split] = end-start+preflight_times[split]
        start = end
    meta = adapter.metadata()
    unit = {"family_id": fid, "identity_sha256": canonical_hash(identity), "records": records,
            "runtime": {k: meta[k] for k in base.DYNAMIC}, "n_prompts": len(records),
            "oriented_log_odds": _oriented(records), "components": components, "seconds": sum(components.values())}
    unit["sha256"] = canonical_hash(unit)
    _check(unit, group, identity, checks)
    base._save(file, unit)
    receipt["checkpoint_seconds"] += time.perf_counter()-start
    receipt["peak_memory_bytes"] = cuda.max_memory_allocated()
    receipt["n_scored"] += 1
    print(json.dumps({"saved": fid, "seconds": unit["seconds"], "prompts": len(records)}), flush=True)
    return unit


def _score_partition(root, cfg, split, adapter, cuda, preflight, receipt, stop, interrupt):
    path, pin = cfg["pass_id"], cfg["technical_sha256"]
    directory = folder(root, split, path)
    directory.mkdir(parents=True, exist_ok=True)
    summary = _summary(split, path)
    identity = {**cfg, **base._runtime_identity(adapter), "manifest": summary, "code": base._code(),
                "sgu_sources": _sources()}
    _validate(identity, cfg, summary)
    reference = None
    if split != "technical":
        _, approved, old = read(root, "technical", path)
        _paired(approved, identity)
        reference = old["runtime"]
    binding = None
    if path != "primary":
        primary, other, _ = read(root, split, "primary", pin)
        _paired(other, identity, path == "precision")
        binding = _binding(primary)
    name = directory / "identity.json"
    complete = (directory / "done.json").exists()
    if name.exists():
        if base._read(name) != identity:
            raise ValueError("identity drift on resume")
    elif complete or (directory / "families").exists():
        raise ValueError("unbound prior outputs")
    else:
        base._save(name, identity)
    (directory / "families").mkdir(exist_ok=True)
    files = base._unit_files(directory, summary)
    if complete:
        read(root, split, path, pin)
    deliberate = split == "technical" and path == "primary"
    marker = directory / "first.json"
    first = next(iter(files.values()))
    if deliberate and not stop:
        if base._read(marker) != {"first_sha256": base._digest(first), "identity_sha256": canonical_hash(identity)}:
            raise ValueError("missing or changed interrupted family")
    if stop and (complete or marker.exists() or list(files.values())[1].exists()):
        raise ValueError("technical interruption already completed")
    timing = []
    for group in partition(split, path):
        if interrupt():
            return 3
        unit = _score_group(group, adapter, cuda, preflight, binding, directory, identity, receipt)
        if reference is not None and unit["runtime"] != reference:
            raise ValueError("runtime drift")
        reference = unit["runtime"]
        timing.append({"family_id": unit["family_id"], "seconds": unit["seconds"],
                       **{k+"_seconds": v for k, v in unit["components"].items()}})
        if stop:
            base._save(marker, {"first_sha256": base._digest(first), "identity_sha256": canonical_hash(identity)})
            receipt["deliberate_stop"] = True
            return 3
    if not complete:
        hashes = {"families/"+p.name: base._digest(p) for p in files.values()}
        hashes["identity.json"] = base._digest(name)
        base._save(directory / "done.json", {"hashes": hashes, "identity_sha256": canonical_hash(identity),
                   "runtime": reference, "n_prompts": summary["key_count"], "families": timing,
                   "peak_memory_bytes": receipt["peak_memory_bytes"], "load_seconds": receipt["load_seconds"]})
    read(root, split, path, pin)
    return 0


def score(root, stage, path, gpu, pin=None, stop=False, *, factory=EvidenceModel, preflight=base._preflight,
          cuda=None, interrupt=lambda: False):
    """Only CPU tests supply doubles. CLI uses the original unmodified EvidenceModel."""
    cfg = settings(stage, path, pin)
    if gpu != cfg["expected_gpu"] or (stop and (stage, path) != ("technical", "primary")):
        raise ValueError("unexpected device or stop")
    verify_frozen()
    if stage == "development":
        from .release import require_technical
        require_technical(root, pin)
    directory = root / "scores" / stage / path
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as lock, base._attempt(directory, cfg) as receipt:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.perf_counter()
        if cuda is None:
            from torch import cuda
        adapter = factory(TAG, cfg["dtype"], gpu)
        adapter.load()
        cuda.synchronize()
        receipt.update(load_seconds=time.perf_counter()-start, peak_memory_bytes=cuda.max_memory_allocated())
        print(json.dumps({"event": "loaded", **cfg, "seconds": receipt["load_seconds"]}), flush=True)
        for split in (("technical",) if stage == "technical" else SPLITS):
            rc = _score_partition(root, cfg, split, adapter, cuda, preflight, receipt, stop, interrupt)
            if rc:
                receipt["status"] = "clean_stop"
                return rc
        receipt["status"] = "complete"
        return 0
