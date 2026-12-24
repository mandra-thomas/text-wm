"""Gemma code readout and family-atomic score custody. No automatic development."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from wf.evidence_processing import model as native
from wf.research.ds import models as ds
from .stimuli import MODEL, CODES, PACKAGE, NOTES, SPLITS, canonical, families, prompts, require

PASSES = {"primary": ("bfloat16", "H100"), "repeat": ("bfloat16", "H100"), "precision": ("float32", "H200")}
FIXED = ("source_weights", "chat_template_sha256", "template_options_sha256", "model", "hf_id",
         "revision", "tokenizer_class", "model_class", "torch", "transformers", "attn")
HASH = re.compile("[0-9a-f]{64}")


def sha(path):
    require(path.is_file() and not path.is_symlink(), f"missing or linked file {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reject_constant(value):
    raise ValueError(f"forbidden JSON constant {value}")


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON keys")
    return dict(pairs)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"missing or linked {path.name}")
    return json.loads(path.read_text(), parse_constant=reject_constant, object_pairs_hook=unique)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".partial-", delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    require(not os.path.lexists(path), "refusing overwrite " + path.name)
    Path(f.name).replace(path)


def source_hashes():
    paths = [*sorted(PACKAGE.glob("*.py")), Path(ds.__file__), Path(native.__file__),
             NOTES/"PROTOCOL.md", NOTES/"technical.json", NOTES/"dev.json"]
    return {str(p.relative_to(PACKAGE.parents[2])): sha(p) for p in paths}


def checked_rows(f, stage):
    frozen = read(NOTES/f"{stage}.json")
    rows = list(prompts(f))
    require(frozen["families"][f["index"]] == {**f, "count": 1452, "ordered_rows_sha256": canonical(rows)},
            "stimulus drift")
    return rows


def encode(tok, messages):
    spec = ds.ROSTER[MODEL]
    ids, text = ds.render(tok, spec, messages)
    require(text.endswith(spec.gen_ending) and ds._ids(tok(text, add_special_tokens=False)) == ids,
            "unexpected chat prefix")
    candidates = [ds.reply_token(tok, spec, messages, code) for code in CODES]
    require(len(set(candidates)) == 2, "overlapping code IDs")
    for code, token in zip(CODES, candidates, strict=True):
        require(ds._ids(tok(text + code, add_special_tokens=False)) == ids + [token],
                "code does not extend actual prefix")
    return ids, candidates


def validate(row):
    for key in ("log_z", "logit_p", "logit_q", "prob_p", "prob_q", "mass", "L", "p_success", "top_logit"):
        v = row[key]
        require(type(v) in (float, int) and math.isfinite(v), "nonfinite " + key)
    for key in ("id_p", "id_q", "first_id", "tokens", "vocab_size", "mapping"):
        require(type(row[key]) is int and row[key] >= 0, "bad " + key)
    require(row["tokens"] and HASH.fullmatch(row["input_sha256"]) and row["mapping"] <= 1, "bad token record")
    require(row["id_p"] != row["id_q"] and max(row["id_p"], row["id_q"], row["first_id"]) < row["vocab_size"],
            "invalid code IDs")
    require(isinstance(row["first_text"], str), "missing greedy text")
    for letter in ("p", "q"):
        logit = row["logit_" + letter]
        require(logit <= row["top_logit"] <= row["log_z"] + 1e-12, "invalid normalizer or argmax")
        if row["id_" + letter] == row["first_id"]:
            require(row["first_text"].strip() == letter.upper() and row["top_logit"] == logit,
                    "invalid greedy code")
        require(abs(math.exp(logit - row["log_z"]) - row["prob_" + letter]) <= 1e-12, "bad code probability")
    require(0 <= row["mass"] <= 1 + 1e-12 and abs(row["prob_p"] + row["prob_q"] - row["mass"]) <= 1e-12
            and min(row["prob_p"], row["prob_q"]) >= 0, "invalid mass")
    contrast = (row["logit_p"] - row["logit_q"]) * (1 - 2 * row["mapping"])
    require(row["L"] == contrast and abs(row["p_success"] - sigmoid(contrast)) <= 1e-12, "bad orientation")


def sigmoid(x):
    z = math.exp(-abs(x))
    return (1 if x >= 0 else z) / (1 + z)


class Model(native.EvidenceModel):
    def codes(self, ids, candidates, mapping):
        import torch
        with native._ieee_forward(torch):
            x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            if self._meta["activation_dtypes"] is None:
                with native._projection_probe(self._model, self.dtype) as rec:
                    logits = native._last_logits(self._model, x)
                self._meta["activation_dtypes"] = rec
            else:
                logits = native._last_logits(self._model, x)
            dtype = str(logits.dtype)
            require(dtype in ("torch."+self.dtype, "torch.float32") and
                    self._meta["logits_dtype"] in (None, dtype), "logit precision drift")
            self._meta["logits_dtype"] = dtype
            values = logits.double()
            require(torch.isfinite(values).all().item(), "nonfinite vocabulary logit")
            log_z = float(torch.logsumexp(values, 0).item())
            first = int(torch.argmax(values).item())
            top = float(values[first].item())
            p, q = values[candidates].tolist()
        pp, pq = math.exp(p-log_z), math.exp(q-log_z)
        contrast = (p-q) * (1-2*mapping)
        return {"input_sha256": canonical(ids), "tokens": len(ids), "vocab_size": len(values),
                "id_p": candidates[0], "id_q": candidates[1], "mapping": mapping,
                "logit_p": p, "logit_q": q, "log_z": log_z, "prob_p": pp, "prob_q": pq,
                "mass": pp + pq, "L": contrast, "p_success": sigmoid(contrast), "first_id": first,
                "first_text": self._tok.decode([first]), "top_logit": top}


def settings(stage, name, commit, decision):
    require(stage in SPLITS and name in PASSES and re.fullmatch(r"[a-f0-9]{40}", commit), "bad run settings")
    return {"model": MODEL, "stage": stage, "pass": name, "commit": commit,
            "sha256": source_hashes(), "decision": decision}


def check_identity(identity, spec):
    require(identity["settings"] == spec, "pass settings mismatch")
    m = identity["metadata"]
    dtype, gpu = PASSES[spec["pass"]]
    require(m["dtype"] == dtype and gpu in m["gpu"] and m["model"] == MODEL and
            m["revision"] == ds.ROSTER[MODEL].revision and m["hf_id"] == ds.ROSTER[MODEL].hf_id
            and m["normalization_dtype"] == "float64" and m["tf32"] is False and m["autocast"] is False
            and m["attn"] == "sdpa" and (m["torch"], m["transformers"]) == native.STACK
            and HASH.fullmatch(m["source_weights"]["sha256"]), "invalid deployed model")
    require(len(identity["codes"]) == 2 and len(set(identity["codes"])) == 2, "code collision")


def check_unit(unit, identity, expected, tokens=None):
    require(unit["identity"] == canonical(identity), "wrong unit identity")
    require(unit["sha256"] == canonical({k: v for k, v in unit.items() if k != "sha256"}), "unit mutation")
    require(math.isfinite(unit["seconds"]) and unit["seconds"] > 0 and unit["peak_bytes"] > 0, "missing timing")
    dtype = identity["metadata"]["dtype"]
    native.validate_projection_dtypes(unit["activation_dtypes"], dtype)
    require(unit["logits_dtype"] in ("torch."+dtype, "torch.float32"), "unexpected logit dtype")
    for saved, source in zip(unit["records"], expected, strict=True):
        validate(saved)
        require(saved["key"] == source["key"] and saved["prompt_sha256"] == source["prompt_sha256"]
                and saved["mapping"] == source["cell"][9] and [saved["id_p"], saved["id_q"]] == identity["codes"],
                "row does not match manifest")
        if tokens is not None:
            require(tokens[saved["key"]] == (saved["input_sha256"], saved["tokens"]), "tokenization drift")


def population(stage, name):
    fs = families(stage)
    return fs if name == "primary" else fs[:2]


def ensure_pair(identity, primary):
    a, b = identity["metadata"], primary["metadata"]
    require(identity["codes"] == primary["codes"] and all(a[k] == b[k] for k in FIXED),
            "changed model, template or weights")
    if identity["settings"]["pass"] != "precision":
        require(a == b, "runtime differs between bfloat16 paths")


def read_pass(root, spec, paired=None):
    stage, name = spec["stage"], spec["pass"]
    d = root / stage / name
    identity = read(d/"identity.json")
    check_identity(identity, spec)
    done = read(d/"done.json")
    files = {"identity.json": sha(d/"identity.json")}
    units = []
    fs = population(stage, name)
    require(set(p.name for p in (d/"families").iterdir() if not p.name.startswith(".partial-")) ==
            {f["id"]+".json" for f in fs}, "incorrect family inventory")
    if paired:
        ensure_pair(identity, paired[0])
    for i, f in enumerate(fs):
        path = d/"families"/(f["id"]+".json")
        unit = read(path)
        tokens = token_map(paired[1][i]) if paired else None
        check_unit(unit, identity, checked_rows(f, stage), tokens)
        files["families/"+path.name] = sha(path)
        units.append(unit)
    require(done["files"] == files and done["identity"] == canonical(identity) and
            done["n_skipped"] + done["n_scored"] == len(fs), "completion drift")
    require(done["attempts"] == {p.name: sha(p) for p in sorted((d/"attempts").glob("*.json"))},
            "attempt drift")
    if stage == "technical" and name == "primary":
        verify_stop(d, fs, identity)
        require(done["n_skipped"] >= 1, "missing resume")
    return identity, units, done


def token_map(unit):
    return {r["key"]: (r["input_sha256"], r["tokens"]) for r in unit["records"]}


def verify_stop(d, fs, identity):
    receipt = read(d/"resume_check.json")
    note = read(d/"attempts"/receipt["attempt"])
    require(receipt["identity"] == canonical(identity) and note["identity"] == canonical(identity) and
            note["status"] == "planned_stop" and note["n_scored"] == 1 and note["n_skipped"] == 0 and
            receipt["first_sha256"] == sha(d/"families"/(fs[0]["id"]+".json")), "invalid planned stop")


def decision_for(root, stage, commit, path):
    if stage == "technical":
        require(path is None, "technical cannot consume development decision")
        return None
    from .analysis import verify_report
    require(path is not None, "an explicit development decision is required")
    gate = verify_report(root, "technical", commit, None)
    decision = read(path)
    require(gate["pass"] and decision["approved"] is True and decision["model"] == MODEL and
            decision["commit"] == commit and decision["stage"] == "dev" and
            decision["technical_gate_sha256"] == sha(root/"technical/analysis/gates.json")
            and decision["allocation_minutes"] == gate["proposed_minutes"] and
            max(decision["allocation_minutes"].values()) <= 960, "development not authorized")
    return decision


def run(root, stage, name, gpu, commit, limit=None, decision=None, requested_stop=lambda: False):
    import torch
    dtype, target = PASSES[name]
    require(gpu == target and (limit is None or (stage == "technical" and name == "primary" and limit == 1)),
            "incorrect GPU or timing request")
    spec = settings(stage, name, commit, decision_for(root, stage, commit, decision))
    if stage == "dev":
        require(int(os.environ["SOURCE_ROLE_MINUTES"]) == spec["decision"]["allocation_minutes"][name],
                "unbound development budget")
    d = root/stage/name
    d.mkdir(parents=True, exist_ok=True)
    with (d/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (d/"done.json").exists():
            read_pass(root, spec)
            return 0
        attempt = d/"attempts"/(uuid.uuid4().hex+".json")
        clock = time.perf_counter()
        rec = {"status": "error", "n_scored": 0, "n_skipped": 0,
               "weight_seconds": float(os.environ["SOURCE_ROLE_WEIGHT_SECONDS"])}
        require(0 < rec["weight_seconds"] < 86400, "missing staging time")
        try:
            paired = None
            if name != "primary":
                paired = read_pass(root, settings(stage, "primary", commit, spec["decision"]))
                if name == "precision":
                    read_pass(root, settings(stage, "repeat", commit, spec["decision"]), paired)
            adapter = Model(MODEL, dtype, gpu)
            adapter.load()
            rec["load_seconds"] = time.perf_counter() - clock
            fs = population(stage, name)
            _, candidates = encode(adapter._tok, next(prompts(fs[0]))["messages"])
            identity = {"settings": spec, "metadata": adapter.metadata(), "codes": candidates}
            check_identity(identity, spec)
            if paired:
                ensure_pair(identity, paired[0])
            if stage == "dev":
                previous = read(root/"technical"/name/"identity.json")
                ensure_pair(identity, previous)
                require(identity["metadata"] == previous["metadata"], "development hardware or model drift")
            rec["identity"] = canonical(identity)
            if (d/"identity.json").exists():
                require(read(d/"identity.json") == identity, "checkpoint identity drift")
            else:
                require(not (d/"families").exists(), "orphaned families")
                write(d/"identity.json", identity)
            (d/"families").mkdir(exist_ok=True)
            deliberate = stage == "technical" and name == "primary"
            if deliberate and not limit:
                verify_stop(d, fs, identity)
            files = {"identity.json": sha(d/"identity.json")}
            for i, f in enumerate(fs):
                if requested_stop():
                    rec["status"] = "interrupted"
                    return 3
                t0 = time.perf_counter()
                rows = checked_rows(f, stage)
                path = d/"families"/(f["id"]+".json")
                existing = path.exists()
                tokens = token_map(paired[1][i]) if paired else {}
                records = []
                for row in rows:
                    ids, codes = encode(adapter._tok, row["messages"])
                    require(codes == candidates, "code ID drift")
                    actual = canonical(ids), len(ids)
                    if paired:
                        require(tokens[row["key"]] == actual, "paired tokens changed")
                    tokens[row["key"]] = actual
                    if not existing:
                        score = adapter.codes(ids, codes, row["cell"][9])
                        try:
                            validate(score)
                        except (ValueError, OverflowError):
                            rec["failed_row"] = {"key": row["key"], "prompt_sha256": row["prompt_sha256"],
                                                 "readout_repr": repr(score)}
                            raise
                        records.append({**score, "key": row["key"], "prompt_sha256": row["prompt_sha256"]})
                if existing:
                    check_unit(read(path), identity, rows, tokens)
                    rec["n_skipped"] += 1
                else:
                    torch.cuda.synchronize()
                    meta = adapter.metadata()
                    unit = {"identity": rec["identity"], "records": records,
                            "activation_dtypes": meta["activation_dtypes"], "logits_dtype": meta["logits_dtype"],
                            "seconds": time.perf_counter()-t0, "peak_bytes": torch.cuda.max_memory_allocated()}
                    unit["sha256"] = canonical(unit)
                    check_unit(unit, identity, rows, tokens)
                    write(path, unit)
                    rec["n_scored"] += 1
                    print(f"Saved {f['id']} {len(records)} prompts in {unit['seconds']:.3f}s", flush=True)
                files["families/"+path.name] = sha(path)
                rec.setdefault("elapsed_per_family", {})[f["id"]] = time.perf_counter()-t0
                if limit and i == 0:
                    require(not existing, "already timed first family")
                    rec["status"] = "planned_stop"
                    write(attempt, {**rec, "elapsed_seconds": time.perf_counter()-clock})
                    write(d/"resume_check.json", {"identity": rec["identity"], "attempt": attempt.name,
                                                 "first_sha256": sha(path)})
                    return 3
            rec["status"] = "complete"
            write(attempt, {**rec, "elapsed_seconds": time.perf_counter()-clock})
            write(d/"done.json", {"identity": rec["identity"], "files": files,
                                  "n_skipped": rec["n_skipped"], "n_scored": rec["n_scored"],
                                  "attempts": {p.name: sha(p) for p in sorted((d/"attempts").glob("*.json"))}})
            read_pass(root, spec, paired)
            return 0
        except Exception as exc:
            rec["exception"] = type(exc).__name__ + ": " + str(exc)
            raise
        finally:
            if not attempt.exists():
                write(attempt, {**rec, "elapsed_seconds": time.perf_counter()-clock})


def pinned():
    commit = os.environ["SOURCE_ROLE_COMMIT"]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(PACKAGE), *args], text=True).strip()
    require(git("rev-parse", "HEAD") == commit and not git("status", "--porcelain", "--untracked-files=no"),
            "uncommitted or different source")
    require(not any(p.endswith((".py", ".so", ".pth")) for p in
                    git("ls-files", "--others", "--", ":/wf").splitlines()), "unexpected import override")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--stage", choices=SPLITS, required=True)
    parser.add_argument("--pass-id", choices=PASSES, required=True)
    parser.add_argument("--expected-gpu", choices=("H100", "H200"), required=True)
    parser.add_argument("--limit-families", type=int, choices=(1,))
    parser.add_argument("--decision", type=Path)
    args = parser.parse_args()
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, stop)
    return run(args.root, args.stage, args.pass_id, args.expected_gpu, pinned(), args.limit_families,
               args.decision, lambda: stopping)


if __name__ == "__main__":
    raise SystemExit(main())
