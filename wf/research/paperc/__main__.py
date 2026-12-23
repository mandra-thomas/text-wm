"""Generate, evaluate and collect with strict, versioned contracts."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from .prototype import BASELINES, ROLES, VIEWS, corpus, evaluate, forecast

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "notes/research/paperC/prototype_spec.md"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def reject(value):
    raise ValueError(f"invalid JSON constant {value}")


def unique(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def decode(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=reject)


def decode_row(data):
    # Preserve the token until its range has been checked, even on resume.
    try:
        row = json.loads(data, object_pairs_hook=unique, parse_constant=reject, parse_float=Decimal)
    except InvalidOperation as exc:
        raise ValueError("invalid JSON number") from exc
    if type(row) is not dict:
        raise ValueError("expected JSON object")
    if "probability" in row:
        row["probability"] = validate_probability(row["probability"])
    return row


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield decode_row(line)


def by_id(rows):
    result = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("invalid or duplicate ID")
        result[key] = row
    return result


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(encode(row) + "\n")


def write_json(path, obj):
    path.write_text(encode(obj) + "\n", encoding="utf-8")


def spec_hash():
    return digest(SPEC.read_bytes())


def source_hashes():
    package = Path(__file__).resolve().parent
    return {str(path.relative_to(ROOT)): digest(path.read_bytes())
            for path in sorted(package.glob("*.py"))}


def require_frozen_sources():
    files = [*source_hashes(), str(SPEC.relative_to(ROOT))]
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *files],
                            cwd=ROOT, capture_output=True, check=True)
    if status.stdout:
        raise ValueError("commit code and specification before scoring baselines")


def check_manifest(manifest):
    if type(manifest) is not dict or set(manifest) != {
            "spec_sha256", "source_sha256", "revision", "utc", "duration_seconds", "argv", "scope"}:
        raise ValueError("invalid generation manifest fields")
    if manifest["spec_sha256"] != spec_hash() or manifest["source_sha256"] != source_hashes():
        raise ValueError("specification or sources changed")
    duration = manifest["duration_seconds"]
    revision = manifest["revision"]
    if (manifest["argv"] != ["generate", "OUT"] or not isinstance(revision, str)
            or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", revision)
            or type(duration) not in (int, float) or duration < 0
            or (isinstance(duration, float) and not math.isfinite(duration))
            or not isinstance(manifest["utc"], str)
            or datetime.fromisoformat(manifest["utc"]).tzinfo != timezone.utc):
        raise ValueError("invalid generation provenance")


def finish(out, started, argv, **metadata):
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    write_json(out / "manifest.json", dict(
        spec_sha256=spec_hash(), source_sha256=source_hashes(), revision=revision, argv=argv,
        utc=datetime.now(timezone.utc).isoformat(), duration_seconds=time.monotonic() - started,
        **metadata))
    sums = [f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(out.iterdir()) if p.is_file()]
    (out / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")


def fingerprint(item, ref):
    return dict(split=ref["split"], prompt_sha256=digest(item["prompt"].encode()),
                reference_sha256=digest(encode(ref).encode()))


def generate(out):
    start = time.monotonic()
    out.mkdir(parents=True)
    items, refs = zip(*corpus())
    write_rows(out / "prompts.jsonl", items)
    write_rows(out / "references.jsonl", refs)
    scope = {item["id"]: fingerprint(item, ref) for item, ref in zip(items, refs)}
    finish(out, start, ["generate", "OUT"], scope=scope)


def load_data(data):
    items = by_id(read_rows(data / "prompts.jsonl"))
    refs = by_id(read_rows(data / "references.jsonl"))
    manifest = decode((data / "manifest.json").read_text(encoding="utf-8"))
    check_manifest(manifest)
    expected = {}
    for item, ref in corpus():
        key = item["id"]
        expected[key] = fingerprint(item, ref)
        if items.get(key) != item or encode(refs.get(key)) != encode(ref):
            raise ValueError(f"incorrect prompt or reference at {key}")
    if items.keys() != refs.keys() or items.keys() != expected.keys() or manifest["scope"] != expected:
        raise ValueError("incorrect corpus scope")
    return items, refs, expected


def validate_probability(p):
    if isinstance(p, Decimal):
        if not p.is_finite() or not 0 <= p <= 1:
            raise ValueError("invalid probability")
        return float(p)
    if type(p) not in (int, float) or not 0 <= p <= 1 or not math.isfinite(p):
        raise ValueError("invalid probability")
    return p


def validate_model(model):
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", model):
        raise ValueError("expected a safe public model alias")
    return model


def predictions(rows, scope):
    preds = by_id(rows)
    if preds.keys() != scope.keys() or not preds:
        raise ValueError("incorrect prediction scope")
    models = set()
    for key, row in preds.items():
        if set(row) != {"id", "model_id", "probability", "prompt_sha256"}:
            raise ValueError("invalid prediction schema")
        if row["prompt_sha256"] != scope[key]["prompt_sha256"]:
            raise ValueError("prompt hash mismatch")
        models.add(validate_model(row["model_id"]))
        validate_probability(row["probability"])
    if len(models) != 1:
        raise ValueError("mixed models")
    return preds, models.pop()


def report(metrics, synthetic):
    lines = ["# Finite conditional census", "",
             "Each cue value has equal weight. Read the hidden view first. "
             "Disclosures and repeated renderings are matched controls. "
             "Channel direction describes printed accuracy and is unused outside observations. "
             "Bets are mechanical decisions on the same items. No independent downstream validation.",
             "", "## Engineered forecasts" if synthetic else "## Submitted forecasts", ""]
    if synthetic:
        lines.extend(["These programs use structured fields. Template agreement is automatic. "
                      "They provide no evidence about language models or latent mechanisms.", "",
                      "| Program | Construction | Reads reference target |", "|---|---|---|"])
        lines.extend(f"| {n} | {desc} | {'yes' if access else 'no'} |"
                     for n, (desc, access) in BASELINES.items())
    lines.extend(["", "| Model | Split | Rendering | View | Pairs | Brier regret | Response MSE | Squared offset |",
                  "|---|---|---|---|---:|---:|---:|---:|"])
    for model, result in metrics.items():
        for r in result["cells"]:
            if not r["filters"]:
                lines.append(f"| {model} | {r['split']} | {r['rendering']} | {r['view']} | {r['pairs']} "
                             f"| {r['brier_regret']:.8g} | {r['response_mse']:.8g} | {r['offset_squared']:.8g} |")
    lines.extend(["", "The metrics file gives all marginal and crossed cells, including empty denominators, "
                  "calibration bins, decision regrets and matched template differences."])
    return "\n".join(lines) + "\n"


def score(data, out, split=None, submission=None):
    if submission is None:
        require_frozen_sources()
    start = time.monotonic()
    out.mkdir(parents=True)
    _, refs, scope = load_data(data)
    scope = {k: v for k, v in scope.items() if split is None or v["split"] == split}
    refs = {k: refs[k] for k in scope}
    metrics = {}
    synthetic = submission is None
    argv = ["baselines", "DATA_DIR", "OUT"] if synthetic else ["evaluate", "DATA_DIR", "PREDICTIONS", "OUT"]
    if split:
        argv.extend(["--split", split])
    for name in BASELINES if synthetic else [None]:
        if synthetic:
            path = out / f"{name}.predictions.jsonl"
            write_rows(path, (dict(id=k, model_id=name, probability=forecast(name, refs[k]),
                                   prompt_sha256=v["prompt_sha256"]) for k, v in scope.items()))
        else:
            path = submission
        preds, model = predictions(read_rows(path), scope)
        if not synthetic:
            write_rows(out / "predictions.jsonl", (preds[k] for k in scope))
        metrics[model], errors = evaluate(refs, preds)
        write_rows(out / (f"{name}.pairs.jsonl" if synthetic else "pairs.jsonl"), errors)
    write_json(out / "metrics.json", metrics)
    (out / "report.md").write_text(report(metrics, synthetic), encoding="utf-8")
    finish(out, start, argv, scope=scope, models=list(metrics))


def provider(command, prompt):
    result = subprocess.run(command, input=encode({"prompt": prompt}).encode(),
                            capture_output=True, check=True, timeout=120)
    response = decode_row(result.stdout.decode("utf-8"))
    if type(response) is not dict or set(response) != {"probability"}:
        raise ValueError("expected only probability")
    return validate_probability(response["probability"])


def ordered_test(refs):
    smoke, rest = [], []
    for key, r in refs.items():
        if r["split"] != "test":
            continue
        selected = r["world_id"] == "test-000" and r["view"] in (
            "hidden", VIEWS[1 + ROLES.index(r["role"]) % 2])
        (smoke if selected else rest).append(key)
    if len(smoke) != 24 or len(rest) != 5160:
        raise ValueError("invalid collection scope")
    return smoke + rest


def append(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encode(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def revision_hash(revision):
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", revision):
        raise ValueError("expected full lowercase Git revision or SHA-256 digest")
    return digest(revision.encode())


def collect(data, out, model, limit, command, model_revision, provider_revision):
    validate_model(model)
    if not command or limit not in (24, 5184):
        raise ValueError("expected a provider command and smoke or full test limit")
    model_hash = revision_hash(model_revision)
    provider_hash = revision_hash(provider_revision)
    items, refs, scope = load_data(data)
    order = ordered_test({k: refs[k] for k in scope})
    config = dict(model_id=model, command_sha256=digest(encode(command).encode()),
                  model_revision_sha256=model_hash, provider_revision_sha256=provider_hash,
                  parser="probability-v2", spec_sha256=spec_hash(), source_sha256=source_hashes(),
                  ordered_sha256=digest(encode([(k, scope[k]) for k in order]).encode()))
    config_file = out / "config.json"
    attempts = out / "attempts.jsonl"
    results = out / "completions.jsonl"
    output = out / "predictions.jsonl"
    if not out.exists():
        out.mkdir(parents=True)
        write_json(config_file, config)
        attempts.touch()
        results.touch()
    if decode(config_file.read_text(encoding="utf-8")) != config:
        raise ValueError("collection fingerprint changed")
    # Exclude concurrent writers. A crash after reservation consumes the item.
    import fcntl
    with attempts.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempted = by_id(read_rows(attempts))
        completed = by_id(read_rows(results))
        if list(attempted) != order[:len(attempted)] or not completed.keys() <= attempted.keys():
            raise ValueError("invalid attempt history")
        if len(attempted) > limit:
            raise ValueError("limit below existing attempt count")
        good = {}
        for key, event in attempted.items():
            if event != dict(id=key, prompt_sha256=scope[key]["prompt_sha256"]):
                raise ValueError("invalid reservation")
            if key in completed:
                row = completed[key]
                if set(row) == {"id", "failure"} and isinstance(row["failure"], str):
                    continue
                if predictions([row], {key: scope[key]})[1] != model:
                    raise ValueError("model mismatch")
                good[key] = row
        count = len(attempted)
        if count == len(good) and limit > 24 and not good.keys() >= set(order[:24]):
            raise ValueError("complete and inspect smoke before expansion")
        # Any missing success is terminal, even after a successful smoke.
        pending = order[count:limit] if count == len(good) else []
        for key in pending:
            event = dict(id=key, prompt_sha256=scope[key]["prompt_sha256"])
            append(attempts, event)
            count += 1
            try:
                p = provider(command, items[key]["prompt"])
            except (OSError, subprocess.SubprocessError, ValueError, RecursionError) as error:
                append(results, dict(id=key, failure=type(error).__name__))
                break
            else:
                good[key] = dict(**event, model_id=model, probability=p)
                append(results, good[key])
        temp = out / ".predictions.tmp"
        with temp.open("w", encoding="utf-8") as stream:
            for row in good.values():
                stream.write(encode(row) + "\n")
        temp.replace(output)
        write_json(out / "status.json", dict(attempted=count, successes=len(good),
                                              failed_or_interrupted=count-len(good),
                                              complete=len(good) == len(order)))
        if len(good) != limit:
            raise ValueError("incomplete collection, see attempt and completion records")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("generate", "evaluate", "baselines", "collect"):
        sub = commands.add_parser(name)
        if name != "generate":
            sub.add_argument("data", type=Path)
        if name == "evaluate":
            sub.add_argument("submission", type=Path)
        sub.add_argument("out", type=Path)
        if name in ("evaluate", "baselines"):
            sub.add_argument("--split", choices=("dev", "test"))
        if name == "collect":
            sub.add_argument("--model-id", required=True, dest="model")
            sub.add_argument("--model-revision", required=True)
            sub.add_argument("--provider-revision", required=True)
            sub.add_argument("--limit", type=int, choices=(24, 5184), default=24)
            sub.add_argument("--command", nargs=argparse.REMAINDER, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    {"generate": generate, "evaluate": score, "baselines": score, "collect": collect}[action](**args)


if __name__ == "__main__":
    main()
