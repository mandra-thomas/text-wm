"""Score the frozen panels, atomically retaining and validating complete families."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
from pathlib import Path
import signal
import tempfile
import time
import uuid
from contextlib import contextmanager

from wf.research.ds import models as ds
from .model import EvidenceModel, MODEL_TAGS, STACK, validate_score, validate_projection_dtypes
from .stimuli import canonical_hash, families, prompts

STAGES = ("smoke", "dev", "c", "explicit", "d_check", "d")
PASSES = ("primary", "repeat", "precision")
PREREQS = {"smoke": (), "dev": ("smoke",), "c": ("dev",), "explicit": ("dev", "c"),
           "d_check": ("dev",), "d": ("dev", "d_check")}
DYNAMIC = ("yes_id", "no_id", "logits_dtype", "activation_dtypes")
_REQUIRED_SCORE = {"raw_logit_yes", "raw_logit_no", "logp_yes", "logp_no", "L_raw",
                   "mass", "yes_id", "no_id", "n_tokens", "input_sha256"}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code():
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py"))
    return {**{f.name: _digest(f) for f in files}, "ds/models.py": _digest(Path(ds.__file__)),
            "DESIGN.md": _digest(here.parents[1] / "notes/research/evidence_processing_2026-12-23/DESIGN.md")}


def _save(path, payload):
    if path.exists() or path.is_symlink():
        raise ValueError(f"refusing to overwrite {path.name}")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", mode="w", delete=False) as f:
        json.dump(payload, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked {path.name}")
    return json.loads(path.read_text())


def _static(model, stage, pass_id):
    if model not in MODEL_TAGS or stage not in STAGES or pass_id not in PASSES:
        raise ValueError("unknown model, stage or pass")
    return {"model": model, "stage": stage, "pass_id": pass_id,
            "dtype": "float32" if pass_id == "precision" else "bfloat16"}


def manifest(stage, pass_id="primary"):
    """Recreate planned inputs without a model. Reduced repeats never shrink primary."""
    _static(MODEL_TAGS[0], stage, pass_id)
    split = "smoke" if stage == "smoke" else "dev"
    panel = "ab" if stage in ("smoke", "dev") else stage
    fs = families(split)
    if {f["box"] for f in families("smoke")} & {f["box"] for f in families("dev")}:
        raise ValueError("shared box identifier across splits")
    if pass_id != "primary":
        fs = fs[:2]
    units = [prompts(f, panel) for f in fs]
    pairs = [(r["key"], r["prompt_sha256"]) for rows in units for r in rows]
    if any(len({pair[k] for pair in pairs}) != len(pairs) for k in (0, 1)):
        raise ValueError("duplicate key or prompt across families")
    summary = {"split": split, "panel": panel, "family_ids": [f["family_id"] for f in fs],
               "families_sha256": canonical_hash(fs), "manifest_sha256": canonical_hash(pairs),
               "key_count": len(pairs),
               "surface_counts": {k: dict(Counter(f[k] for f in fs))
                                  for k in ("target", "other", "room", "wording")}}
    return units, summary


def _spec(model):
    return ds.ROSTER["olmo2-7b" if model == "olmo2-7b-instruct" else model]


def _runtime_identity(adapter):
    meta = adapter.metadata()
    spec = adapter.spec
    return {"metadata": {k: v for k, v in meta.items() if k not in DYNAMIC},
            "model_config_sha256": meta["model_config_sha256"],
            "spec_sha256": canonical_hash(spec.record()),
            "template_sha256": meta["chat_template_sha256"],
            "tokenizer_revision": spec.revision}


def _preflight(adapter, rows):
    """Before scoring this family validate prompts and report lengths with the loaded tokenizer."""
    lengths, checks = {}, {}
    for row in rows:
        ids, candidates = ds.encode(adapter._tok, adapter.spec, row["messages"])
        if row["kind"] == "curve" and row["history"]:
            group = (row["prior"], row["mapping"], row["task"], row["question"],
                     len(row["history"]), row["history"][-1] == "copy")
            if lengths.setdefault(group, len(ids)) != len(ids):
                raise ValueError("unequal report token lengths")
        checks[row["key"]] = (canonical_hash(ids), len(ids), *candidates)
    if len({c[2:] for c in checks.values()}) != 1:
        raise ValueError("inconsistent candidates during token preflight")
    return checks


def _score_signature(s):
    return tuple(s[k] for k in ("input_sha256", "n_tokens", "yes_id", "no_id"))


def _check_unit(unit, expected, identity_hash, checks=None):
    body = {k: v for k, v in unit.items() if k != "sha256"}
    if (unit.get("sha256") != canonical_hash(body) or unit["identity_sha256"] != identity_hash
            or unit["family_id"] != expected[0]["family_id"] or unit["n_prompts"] != len(expected)
            or not math.isfinite(unit["seconds"]) or unit["seconds"] <= 0):
        raise ValueError("invalid family checksum, identity or timing")
    records = unit["records"]
    if len(records) != len(expected):
        raise ValueError("incomplete family")
    lengths = {}
    for row, ref in zip(records, expected, strict=True):
        if canonical_hash({k: v for k, v in row.items() if k != "score"}) != canonical_hash(
                {k: v for k, v in ref.items() if k != "messages"}):
            raise ValueError("family key or metadata mismatch")
        s = row["score"]
        if set(s) != _REQUIRED_SCORE:
            raise ValueError("unexpected score schema")
        validate_score(s)
        if checks is not None and _score_signature(s) != checks[row["key"]]:
            raise ValueError("score disagrees with rendered prompt or candidate IDs")
        if row["kind"] == "curve" and row["history"]:
            group = (row["prior"], row["mapping"], row["task"], row["question"],
                     len(row["history"]), row["history"][-1] == "copy")
            if lengths.setdefault(group, s["n_tokens"]) != s["n_tokens"]:
                raise ValueError("unequal report token lengths")
        if (s["yes_id"], s["no_id"]) != (unit["runtime"]["yes_id"], unit["runtime"]["no_id"]):
            raise ValueError("candidate mismatch")
    return records


def _verify_identity(identity, settings, summary):
    spec = _spec(settings["model"])
    meta = identity["metadata"]
    source = meta["source_weights"]
    if (canonical_hash(source["files"]) != source["sha256"]
            or "model.safetensors.index.json" not in source["files"]
            or len(source["files"]) < 2
            or any(Path(name).name != name or record["bytes"] <= 0 or len(record["sha256"]) != 64
                   for name, record in source["files"].items())):
        raise ValueError("invalid source weight manifest")
    if (any(identity[k] != v for k, v in settings.items()) or identity["manifest"] != summary
            or identity["template_sha256"] != meta["chat_template_sha256"]
            or identity["model_config_sha256"] != meta["model_config_sha256"]
            or meta["template_options_sha256"] != hashlib.sha256(json.dumps(spec.record(), sort_keys=True).encode()).hexdigest()
            or identity["code"] != _code() or identity["spec_sha256"] != canonical_hash(spec.record())
            or identity["tokenizer_revision"] != spec.revision or meta["revision"] != spec.revision
            or meta["hf_id"] != spec.hf_id or meta["dtype"] != settings["dtype"]
            or meta["model"] != settings["model"] or (meta["torch"], meta["transformers"]) != STACK):
        raise ValueError("stale or invalid scoring identity")


def _unit_files(folder, summary):
    paths = {fid: folder / "families" / f"{fid}.json" for fid in summary["family_ids"]}
    if (folder / "families").is_symlink() or set((folder / "families").glob("*.json")) - set(paths.values()):
        raise ValueError("unexpected family file")
    return paths


def read_pass(root, model, stage, pass_id="primary"):
    """CPU reader validates complete units, their seals, and current input/code bindings."""
    settings = _static(model, stage, pass_id)
    folder = Path(root) / model / stage / pass_id
    expected, summary = manifest(stage, pass_id)
    identity, done = _read(folder / "identity.json"), _read(folder / "done.json")
    _verify_identity(identity, settings, summary)
    digest = canonical_hash(identity)
    _validate_decision(root, model, stage, identity["decision"], verify_units=False)
    _compare_approved_path(root, model, stage, pass_id, identity)
    validate_projection_dtypes(done["runtime"]["activation_dtypes"], settings["dtype"])
    paths = _unit_files(folder, summary)
    if any(not f.is_file() or f.is_symlink() for f in paths.values()):
        raise ValueError("missing or linked family checkpoint")
    hashes = {f"families/{f.name}": _digest(f) for f in paths.values()}
    hashes["identity.json"] = _digest(folder / "identity.json")
    if (hashes != done["hashes"] or done["identity_sha256"] != digest
            or done["key_count"] != summary["key_count"]
            or done["n_scored"] + done["n_skipped"] != len(expected)
            or min(done["n_scored"], done["n_skipped"]) < 0
            or done["gpu"] != identity["metadata"]["gpu"]
            or done["runtime"]["logits_dtype"] not in ("torch."+settings["dtype"], "torch.float32")
            or len(done["timings"]) != len(expected)):
        raise ValueError("failed completion seal or count")
    rows = []
    for group, timing in zip(expected, done["timings"], strict=True):
        unit = _read(paths[group[0]["family_id"]])
        if (timing["family_id"] != unit["family_id"] or timing["seconds"] != unit["seconds"]
                or timing["prompts_per_second"] != unit["n_prompts"] / unit["seconds"]):
            raise ValueError("timing record disagrees with family")
        if unit["runtime"] != done["runtime"]:
            raise ValueError("inconsistent runtime")
        rows.extend(_check_unit(unit, group, digest))
    return rows, identity, done


def _gate_files(root, model, prior, gate, verify_units):
    """Each verdict binds the exact completed passes, including numerical sensitivities."""
    folder = Path(root) / model / prior
    hashes = gate.get("pass_done_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("missing prerequisite completion hashes")
    inherited = gate.get("precision_inherited", False)
    if type(inherited) is not bool:
        raise ValueError("inherited precision flag must be boolean")
    if inherited:
        # No panel currently depends on D. Only D can inherit an unavailable prefix.
        if prior != "d" or gate["precision_status"] != "infeasible":
            raise ValueError("invalid inherited precision status")
        base = _read(Path(root) / model / "dev" / "gates.json")
        if base["precision_status"] != "infeasible":
            raise ValueError("missing inherited prefix constraint")
    present = {name for name in PASSES if (folder / name / "done.json").exists()}
    if set(hashes) != present or "primary" not in present:
        raise ValueError("prerequisite completed pass set changed")
    if gate["pass"] is True:
        wanted = {"primary", "repeat"}
        if gate["precision_status"] == "pass" or inherited:
            wanted.add("precision")
        if wanted != present:
            raise ValueError("prerequisite precision availability contradicts gate")
    for name in sorted(present):
        path = folder / name / "done.json"
        if path.is_symlink() or _digest(path) != hashes[name]:
            raise ValueError("prerequisite completion changed")
        if verify_units:
            read_pass(root, model, prior, name)
        else:
            # Each digest in the bound completion is itself a digest of a measured unit.
            done = _read(path)
            for filename, expected in done["hashes"].items():
                artifact = path.parent / filename
                if artifact.is_symlink() or _digest(artifact) != expected:
                    raise ValueError("prerequisite unit changed")
    identity = _read(folder / "primary" / "identity.json")
    if canonical_hash(identity) != gate.get("primary_identity_sha256"):
        raise ValueError("prerequisite identity mismatch")
    return identity


def _prior_disposition(root, model, stage, decision, dev_gate):
    record = decision.get("prior_stage_decision")
    if (not isinstance(record, dict) or record.get("model") != model
            or record.get("disposition") not in ("ran", "skipped", "failed")
            or not isinstance(record.get("reason"), str) or not record["reason"].strip()
            or type(record.get("trigger")) is not bool
            or record["trigger"] != dev_gate["triggers"]["c"]):
        raise ValueError("missing or inconsistent decision on prior stage")
    chosen = record["disposition"]
    stages = record.get("gate_sha256", {})
    observed = {}
    for panel in ("c", "explicit"):
        folder = Path(root) / model / panel
        if (folder / "gates.json").exists():
            gate = _read(folder / "gates.json")
            if (gate["model"] != model or gate["stage"] != panel
                    or stages.get(panel) != _digest(folder / "gates.json")):
                raise ValueError("unbound prior-stage disposition")
            primary = _gate_files(root, model, panel, gate, verify_units=False)
            if primary["decision"]["gate_sha256"]["dev"] != decision["gate_sha256"]["dev"]:
                raise ValueError("prior stage evaluated different development gate")
            observed[panel] = gate["pass"]
        elif (folder / "primary" / "done.json").exists():
            raise ValueError("completed prior panel lacks disposition")
    if (set(stages) != set(observed)
            or (chosen == "skipped" and observed)
            or (chosen != "skipped" and ("c" not in observed or not record["trigger"]))
            or (chosen == "ran" and not all(observed.values()))
            or (chosen == "failed" and not any(v is False for v in observed.values()))):
        raise ValueError("prior disposition contradicts observed panels")
    if stage == "d":
        first = _read(Path(root) / model / "d_check" / "primary" / "identity.json")
        if record != first["decision"]["prior_stage_decision"]:
            raise ValueError("sequential panels reference different prior decisions")


def _validate_decision(root, model, stage, decision, verify_units):
    if stage == "smoke":
        if decision is not None:
            raise ValueError("unexpected smoke decision")
        return
    if (not isinstance(decision, dict) or decision.get("model") != model or decision.get("authorized") is not True
            or not isinstance(decision.get("stages"), list) or stage not in decision["stages"]):
        raise ValueError("decision does not authorize stage and model")
    prior_gates = {}
    for prior in PREREQS[stage]:
        gate_file = Path(root) / model / prior / "gates.json"
        gate = prior_gates[prior] = _read(gate_file)
        if (decision["gate_sha256"].get(prior) != _digest(gate_file)
                or gate.get("pass") is not True or gate.get("model") != model
                or gate.get("stage") != prior):
            raise ValueError("missing or failed prerequisite gate")
        if (gate.get("repeat_status") != "pass" or gate.get("precision_status") not in ("pass", "infeasible")
                or (gate["precision_status"] == "infeasible" and not str(gate.get("precision_reason") or "").strip())):
            raise ValueError("missing numerical admission")
        if prior == "dev":
            trigger = "c" if stage in ("c", "explicit") else "d_check"
            if gate.get("triggers", {}).get(trigger) is not True:
                raise ValueError("missing extension trigger")
        _gate_files(root, model, prior, gate, verify_units)
    if stage in ("d_check", "d"):
        _prior_disposition(root, model, stage, decision, prior_gates["dev"])


def _decision(root, model, stage, path):
    if stage == "smoke" and path is not None:
        raise ValueError("smoke cannot consume an extension decision")
    if stage != "smoke" and path is None:
        raise ValueError("missing stage decision")
    decision = None if path is None else _read(Path(path))
    _validate_decision(root, model, stage, decision, verify_units=True)
    return decision


def _compare_approved_path(root, model, stage, pass_id, identity):
    # The corresponding smoke path is the basis for timing. Every shared prefix
    # must use the same device and parameters as the new cells on its own path.
    for prior in PREREQS[stage]:
        folder = Path(root) / model / prior
        if pass_id == "precision" and not (folder / "precision/done.json").exists():
            # Infeasible precision can be followed by a feasible comparison on
            # an unrelated device. The stage's own primary still binds the source.
            continue
        earlier = _read(folder / pass_id / "identity.json")
        for key in ("metadata", "model_config_sha256", "template_sha256",
                    "tokenizer_revision", "spec_sha256", "code"):
            if earlier[key] != identity[key]:
                raise ValueError(f"approved {pass_id} configuration drift: {key}")


def _paired_primary(root, model, stage, pass_id, identity):
    if pass_id == "primary":
        return None
    rows, base, _ = read_pass(root, model, stage)
    if any(base[k] != identity[k] for k in ("code", "template_sha256", "spec_sha256", "decision")):
        raise ValueError("paired input implementation changed")
    for key, value in base["metadata"].items():
        if pass_id == "precision" and key in ("dtype", "parameter_counts_by_dtype", "model_config_sha256", "gpu"):
            continue
        if identity["metadata"].get(key) != value:
            raise ValueError(f"paired configuration mismatch: {key}")
    return {r["key"]: _score_signature(r["score"]) for r in rows}


@contextmanager
def _attempt(folder, settings):
    """One immutable receipt per process, separate from the scientific output seal."""
    attempts = folder / "attempts"
    attempts.mkdir(exist_ok=True)
    start = time.perf_counter()
    record = {**settings, "status": "failed", "load_seconds": None,
              "checkpoint_seconds": 0., "resume_validation_seconds": 0.,
              "peak_memory_bytes": None, "n_scored": 0, "n_skipped": 0}
    try:
        yield record
    finally:
        record["wall_seconds"] = time.perf_counter() - start
        _save(attempts / (uuid.uuid4().hex + ".json"), record)


def execute(root, model, stage, pass_id, dtype, expected_gpu, *, decision=None, limit_families=None,
            factory=EvidenceModel, preflight=_preflight, cuda=None, requested_stop=lambda: False):
    """Test doubles may be injected by unit tests only. The command line always uses CUDA."""
    settings = _static(model, stage, pass_id)
    if dtype != settings["dtype"] or not expected_gpu:
        raise ValueError("invalid scoring configuration")
    if limit_families is not None and (stage != "smoke" or limit_families != 1):
        raise ValueError("only one-family smoke interruption is supported")
    decision_data = _decision(root, model, stage, decision)
    groups, summary = manifest(stage, pass_id)
    folder = Path(root) / model / stage / pass_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock, _attempt(folder, settings) as receipt:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.perf_counter()
        if cuda is None:
            from torch import cuda
        adapter = factory(model, dtype, expected_gpu)
        adapter.load()
        cuda.synchronize()
        loaded = time.perf_counter()
        receipt["load_seconds"] = loaded - start
        receipt["peak_memory_bytes"] = cuda.max_memory_allocated()
        print(json.dumps({"event": "model_loaded", "load_seconds": loaded - start,
                          "model": model, "stage": stage, "pass_id": pass_id}), flush=True)
        identity = {**settings, **_runtime_identity(adapter), "manifest": summary,
                    "code": _code(), "decision": decision_data}
        _verify_identity(identity, settings, summary)
        _compare_approved_path(root, model, stage, pass_id, identity)
        primary = _paired_primary(root, model, stage, pass_id, identity)
        identity_path = folder / "identity.json"
        if identity_path.exists():
            if canonical_hash(_read(identity_path)) != canonical_hash(identity):
                raise ValueError("identity drift on resume")
        else:
            if (folder / "done.json").exists() or (folder / "families").exists():
                raise ValueError("unbound existing output")
            _save(identity_path, identity)
        (folder / "families").mkdir(exist_ok=True)
        paths = _unit_files(folder, summary)
        digest = canonical_hash(identity)
        runtime, timings, skipped, scored = None, [], 0, 0
        completed = (folder / "done.json").exists()
        if completed:
            checked = time.perf_counter()
            read_pass(root, model, stage, pass_id)
            receipt["resume_validation_seconds"] += time.perf_counter() - checked
        for expected in groups:
            if requested_stop():
                receipt["status"] = "clean_stop"
                return 3
            family_id = expected[0]["family_id"]
            path = paths[family_id]
            t0 = time.perf_counter()
            checks = preflight(adapter, expected)
            if primary is not None and any(primary[k] != v for k, v in checks.items()):
                raise ValueError("paired token sequence changed")
            if path.exists():
                unit = _read(path)
                _check_unit(unit, expected, digest, checks)
                skipped += 1
                receipt["n_skipped"] += 1
                receipt["resume_validation_seconds"] += time.perf_counter() - t0
            else:
                if limit_families and scored >= limit_families:
                    receipt["status"] = "clean_stop"
                    return 3
                records = []
                for row in expected:
                    score = adapter.score(row["messages"])
                    records.append({**{k: v for k, v in row.items() if k != "messages"}, "score": score})
                cuda.synchronize()
                meta = adapter.metadata()
                unit = {"family_id": family_id, "identity_sha256": digest, "records": records,
                        "runtime": {k: meta[k] for k in DYNAMIC}, "n_prompts": len(records),
                        "seconds": time.perf_counter() - t0}
                checkpoint_start = time.perf_counter()
                validate_projection_dtypes(unit["runtime"]["activation_dtypes"], settings["dtype"])
                unit["sha256"] = canonical_hash(unit)
                _check_unit(unit, expected, digest, checks)
                if runtime is not None and runtime != unit["runtime"]:
                    raise ValueError("observed dtype or candidate IDs changed on resume")
                _save(path, unit)
                receipt["checkpoint_seconds"] += time.perf_counter() - checkpoint_start
                receipt["n_scored"] += 1
                receipt["peak_memory_bytes"] = cuda.max_memory_allocated()
                scored += 1
                print(f"Saved {family_id}, {len(records)} prompts in {unit['seconds']:.3f} s", flush=True)
            if runtime is not None and runtime != unit["runtime"]:
                raise ValueError("inconsistent family runtime")
            runtime = unit["runtime"]
            timings.append({"family_id": family_id, "seconds": unit["seconds"],
                            "prompts_per_second": unit["n_prompts"] / unit["seconds"]})
        if not completed:
            hashes = {f"families/{p.name}": _digest(p) for p in paths.values()}
            hashes["identity.json"] = _digest(identity_path)
            _save(folder / "done.json", {
                "identity_sha256": digest, "runtime": runtime, "hashes": hashes, "key_count": summary["key_count"],
                "load_seconds": loaded - start, "wall_seconds": time.perf_counter() - start,
                "gpu": identity["metadata"]["gpu"], "peak_memory_bytes": cuda.max_memory_allocated(),
                "n_scored": scored, "n_skipped": skipped, "timings": timings,
            })
        read_pass(root, model, stage, pass_id)
        receipt["status"] = "complete"
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_TAGS)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--pass-id", choices=PASSES, default="primary")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--expected-gpu", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--limit-families", type=int)
    args = parser.parse_args()
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, request_stop)
    return execute(args.out, args.model, args.stage, args.pass_id, args.dtype, args.expected_gpu,
                   decision=args.decision, limit_families=args.limit_families, requested_stop=lambda: stop)


if __name__ == "__main__":
    raise SystemExit(main())
