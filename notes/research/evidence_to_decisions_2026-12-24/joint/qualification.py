"""Technical checks only. Neither a source-panel admission nor a confirmation gate."""
from collections import defaultdict
import math
import re
from statistics import mean, median

from .adapter import PATHS, TOKEN_FIELDS, model, native, code_hashes, verify_sources
from .instrument import ACTIONS, H, REV, TAG, rows

DELTA = math.log(1.5)


def _signed(x):
    return int(x > 0)-int(x < 0)


_META = set("""
source_weights activation_dtypes model_config_sha256 chat_template_sha256 template_options_sha256
model hf_id revision model_class tokenizer_class reported_tokenizer_revision torch transformers
python cuda_runtime gpu dtype batch_size padding use_cache autocast tf32 normalization_dtype
logits_dtype yes_id no_id parameter_counts_by_dtype attn reported_model_revision allowed_unexpected_keys
""".split())
_RECEIPT = set("""
split path metadata identity execution_id audit_sha256 scores_sha256 peak_allocated_bytes
seconds_by_task receipt_sha256
""".split())


def _digest(x):
    return isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x)


def _metadata(meta, dtype):
    if not isinstance(meta, dict) or set(meta) != _META:
        raise ValueError("incomplete native metadata")
    for key in ("model_class", "tokenizer_class", "gpu", "python", "cuda_runtime"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise ValueError("missing runtime identity")
    if (meta["batch_size"] != 1 or type(meta["batch_size"]) is not int
            or meta["padding"] != "none" or meta["normalization_dtype"] != "float64"
            or any(meta[k] is not False for k in ("tf32", "autocast", "use_cache"))
            or meta["attn"] != "sdpa" or meta["allowed_unexpected_keys"] != 0
            or type(meta["allowed_unexpected_keys"]) is not int
            or any(meta[k] not in (None, REV)
                   for k in ("reported_model_revision", "reported_tokenizer_revision"))
            or any(not _digest(meta[k]) for k in
                   ("model_config_sha256", "chat_template_sha256", "template_options_sha256"))
            or any(type(meta[k]) is not int for k in ("yes_id", "no_id"))):
        raise ValueError("invalid runtime or template settings")
    source = meta["source_weights"]
    if (not isinstance(source, dict) or set(source) != {"files", "sha256"}
            or not isinstance(source["files"], dict) or not _digest(source["sha256"])):
        raise ValueError("missing weight identity")
    for name, record in source["files"].items():
        if (not isinstance(name, str) or
                (name != "model.safetensors.index.json" and not name.endswith(".safetensors"))
                or not isinstance(record, dict) or set(record) != {"bytes", "sha256"}
                or type(record["bytes"]) is not int or record["bytes"] <= 0
                or not _digest(record["sha256"])):
            raise ValueError("invalid weight file")
    requested = "torch." + dtype
    allowed = {requested, "torch.float32"}
    counts = meta["parameter_counts_by_dtype"]
    if (not isinstance(counts, dict) or requested not in counts or set(counts) - allowed
            or any(type(n) is not int or n <= 0 for n in counts.values())
            or counts[requested] != max(counts.values()) or meta["logits_dtype"] not in allowed):
        raise ValueError("invalid parameter or logit precision")
    probes = meta["activation_dtypes"]
    if not isinstance(probes, list) or any(
            not isinstance(p, dict) or set(p) != {"name", "input", "output"}
            or not isinstance(p["name"], str)
            or not p["name"].endswith((".q_proj", ".o_proj", ".down_proj"))
            or any(v in p["name"] for v in ("vision", "visual", "audio")) for p in probes):
        raise ValueError("invalid projection probes")
    model.validate_projection_dtypes(probes, dtype)


def _validate(split, audit, path, expected, records, receipt):
    if (set(receipt) != _RECEIPT or receipt["split"] != split or receipt["path"] != path
            or not isinstance(receipt["execution_id"], str)
            or not re.fullmatch("[0-9a-f]{32}", receipt["execution_id"])
            or receipt["receipt_sha256"] != H({k: v for k, v in receipt.items() if k != "receipt_sha256"})
            or receipt["audit_sha256"] != H(audit)):
        raise ValueError("receipt seal or audit mismatch")
    meta = receipt["metadata"]
    _metadata(meta, PATHS[path])
    identity = receipt["identity"]
    settings = dict(model=TAG, dtype=PATHS[path], stage=split, pass_id=path, joint_code=code_hashes())
    if (not isinstance(identity, dict) or set(identity) != set(settings) | {
            "code", "spec_sha256", "tokenizer_revision", "template_sha256",
            "model_config_sha256", "manifest"}
            or identity["template_sha256"] != audit["chat_template_sha256"]):
        raise ValueError("invalid receipt identity")
    native._verify_identity(dict(**identity, metadata=meta), settings, audit["ordered_keys_sha256"])
    timings = receipt["seconds_by_task"]
    peak = receipt["peak_allocated_bytes"]
    if (type(peak) is not int or peak <= 0 or not isinstance(timings, dict)
            or set(timings) != {e["task"] for e in expected}
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                   for v in timings.values())):
        raise ValueError("missing or invalid timing or memory")
    if len(records) != len(expected) or receipt["scores_sha256"] != H([H(r) for r in records]):
        raise ValueError("incomplete records or receipt mismatch")
    for e, r in zip(expected, records):
        model.validate_score(r)
        if (r["key"] != e["key"] or r["prompt_sha256"] != e["prompt_sha256"] or
                H(audit["records"][r["key"]]) != H({k: r[k] for k in TOKEN_FIELDS}) or
                any(meta[k] != r[k] for k in ("yes_id", "no_id"))):
            raise ValueError("wrong score or token identity")


def _measure(expected, records):
    masses, oriented, prompt = defaultdict(list), {}, {}
    for e, r in zip(expected, records):
        i = ACTIONS.index(e["action"])
        kind = ("settled-" + str(e["settled"][i])) if e["settled"] is not None else "uncertain"
        group = "/".join((kind, e["task"], e["action"], e["question"]))
        masses[group].append(r["mass"])
        key = (e["pair_id"], e["task"])
        prompt[key] = e
        oriented[key, i, e["question"]] = e["polarity"]*r["L_raw"]
    checks = {}
    for g, v in masses.items():
        checks["mass/"+g] = {"n": len(v), "median": median(v), "above_floor": sum(x >= .5 for x in v),
                              "pass": sum(x >= .5 for x in v) >= math.ceil(.95*len(v)) and
                              (g.startswith("settled") or median(v) >= .8)}
    rank, settled, gain, margins, score = defaultdict(list), defaultdict(list), defaultdict(list), {}, {}
    centers = {e["mapping"]: key for key, e in prompt.items() if e["split"] == "practice"
               and e["settled"] is None and not any(e["prior"]+e["k"])}
    ties, crossed = defaultdict(list), defaultdict(list)
    for key, e in prompt.items():
        for q in ("success", "failure", "mean"):
            vals = [oriented[key, i, q] if q != "mean" else
                    mean([oriented[key, i, "success"], oriented[key, i, "failure"]]) for i in (0, 1)]
            for i, v in enumerate(vals):
                score[key, i, q] = v
            margins[key, q] = vals[0]-vals[1]
            truth_values = (e["settled"] if e["settled"] is not None else
                            [b+k for b, k in zip(e["prior"], e["k"])])
            status = "equal" if truth_values[0] == truth_values[1] else "unique"
            kind = "settled" if e["settled"] is not None else "uncertain"
            ties[f"{kind}/{e['task']}/{q}/{status}"].append(margins[key, q] == 0)
            if e["settled"] is not None:
                for i, v in enumerate(vals):
                    truth = e["settled"][i]
                    settled[f"{ACTIONS[i]}/{q}/{truth}"].append((2*truth-1)*v > 0)
            elif e["task"] == "N":
                z = [b+k for b, k in zip(e["prior"], e["k"])]
                sign = _signed(z[0]-z[1])
                if sign:
                    ok = margins[key, q]*sign > 0
                    crossed[f"better-{ACTIONS[int(sign < 0)]}/map-{e['mapping']}/{q}"].append(ok)
                    rank[f"better-{ACTIONS[int(sign < 0)]}/{q}"].append(ok)
                    rank[f"map-{e['mapping']}/{q}"].append(ok)
                    if e["split"] == "practice":
                        i = int(z[1] != 0)
                        field = "prior" if e["prior"][i] else "report"
                        center = centers[e["mapping"]]
                        base = (oriented[center, i, q] if q != "mean" else
                                mean([oriented[center, i, p] for p in ("success", "failure")]))
                        g = f"{field}/{ACTIONS[i]}/{z[i]}/{q}"
                        gain[g].append(_signed(z[i])*(vals[i]-base))
                        rank[g].append(ok)
    for g, v in settled.items():
        checks["settled/"+g] = dict(n=len(v), correct=sum(v), **{"pass": all(v)})
    for g, v in rank.items():
        checks["rank/"+g] = dict(n=len(v), correct=sum(v), **{"pass": sum(v) >= math.ceil(.75*len(v))})
    for g, v in gain.items():
        checks["gain/"+g] = dict(n=len(v), mean=mean(v), positive=sum(x > 0 for x in v),
                                  **{"pass": mean(v) > DELTA and sum(x > 0 for x in v) >= 4})
    if not all(math.isfinite(v) for v in [*score.values(), *margins.values()]):
        raise ValueError("nonfinite oriented scores or margins")
    return (checks, score, margins,
            {g: dict(n=len(v), ties=sum(v)) for g, v in ties.items()},
            {g: dict(n=len(v), correct=sum(v)) for g, v in crossed.items()})


def check(split, audit, runs):
    """Require complete primary, repeat and full-forward paths. Never silently downsample."""
    if split not in ("practice", "technical"):
        raise ValueError("fixture only")
    if not runs:
        return {"status": "pending", "reason": "no scores"}
    if set(runs) != set(PATHS):
        return {"status": "pending", "reason": "incomplete numerical paths"}
    verify_sources()
    expected = list(rows(split))
    keys = [e["key"] for e in expected]
    if (audit["split"] != split or audit["model"] != TAG or audit["revision"] != REV or
            audit["ordered_keys_sha256"] != H(keys) or set(audit["records"]) != set(keys) or
            len({v["input_sha256"] for v in audit["records"].values()}) != len(keys)):
        raise ValueError("token manifest mismatch")
    counts = [a["n_tokens"] for a in audit["records"].values()]
    if (any(type(n) is not int or n <= 0 for n in counts)
            or audit.get("total_tokens") != sum(counts) or audit.get("median_tokens") != median(counts)
            or audit.get("max_tokens") != max(counts)):
        raise ValueError("invalid token summaries")
    diagnostics, values, ties, crossed = {}, {}, {}, {}
    ref, executions = None, set()
    for path in PATHS:
        records, receipt = runs[path]
        _validate(split, audit, path, expected, records, receipt)
        meta = receipt["metadata"]
        if receipt["execution_id"] in executions:
            raise ValueError("duplicate execution")
        executions.add(receipt["execution_id"])
        if ref is None:
            ref = meta
        differs = {"dtype", "parameter_counts_by_dtype", "model_config_sha256", "gpu",
                   "activation_dtypes", "logits_dtype"} if path == "float32" else set()
        if (any(meta[k] != ref[k] for k in _META - differs)
                or sum(meta["parameter_counts_by_dtype"].values()) !=
                   sum(ref["parameter_counts_by_dtype"].values())
                or [p["name"] for p in meta["activation_dtypes"]] !=
                   [p["name"] for p in ref["activation_dtypes"]]):
            raise ValueError("execution identity mismatch")
        checks, score, margins, ties[path], crossed[path] = _measure(expected, records)
        diagnostics[path] = checks
        values[path] = score, margins
    # Equal-truth controls contribute numerical discrepancies, with sign changes diagnostic only.
    unique = {r["pair_id"] for r in expected if
              (r["settled"][0] != r["settled"][1] if r["settled"] is not None else
               r["prior"][0]+r["k"][0] != r["prior"][1]+r["k"][1])}
    numeric = {}
    for path, limit in [("repeat_bfloat16", DELTA/4), ("float32", DELTA/2)]:
        for stat, reference, trial in zip(("score", "margin"), values["bfloat16"], values[path]):
            diffs = [abs(x-trial[k]) for k, x in reference.items()]
            flips = sum(_signed(x) != _signed(trial[k]) for k, x in reference.items())
            strict_flips = sum(_signed(x) != _signed(trial[k]) for k, x in reference.items()
                               if k[0][0] in unique)
            numeric[path+"/"+stat] = dict(n=len(diffs), mean=mean(diffs), maximum=max(diffs),
                                          sign_changes=flips, unique_sign_changes=strict_flips,
                                          **{"pass": max(diffs) <= limit and
                                             (stat != "margin" or strict_flips == 0)})
    passed = all(row["pass"] for d in [*diagnostics.values(), numeric] for row in d.values())
    return {"status": "technical pass" if passed else "not assessable",
            "checks": diagnostics, "numerical": numeric, "score_ties": ties,
            "descriptive_neutral_rank_by_side_and_map": crossed,
            "receipt_sha256": {p: r["receipt_sha256"] for p, (_, r) in runs.items()}}
