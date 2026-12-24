"""Scientific decisions, independent of GPU execution. Only analyze may read practice scores."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from wf.evidence_processing import run as base
from wf.evidence_processing.stimuli import canonical_hash
from . import metrics as m
from .design import SPLITS, TAG
from .run import PASSES, folder, panel


def publish(directory, files, prose):
    """Atomic new directory with an immutable checksum list. Never replace a prior release."""
    if directory.exists() or directory.is_symlink():
        raise ValueError("release already exists")
    directory.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".building-", dir=directory.parent))
    for name, body in files.items():
        base._save(tmp / name, body)
    (tmp / "report.md").write_text(prose.rstrip()+"\n")
    hashes = "".join(f"{base._digest(p)}  {p.name}\n" for p in sorted(tmp.iterdir()))
    (tmp / "SHA256SUMS").write_text(hashes)
    os.rename(tmp, directory)


def _verify_pin(file, pin):
    record = base._read(file)
    if base._digest(file) != pin:
        raise ValueError(f"wrong external digest for {file.name}")
    return record


def _engineering(data, split):
    # The same two prespecified items on every numerical path.
    n = {"calibration": 72, "practice": 168}[split]
    sentinels = {p: m.stability(rows[:n], split) for p, rows in data.items()}
    comparisons = {p: m.numerical(data["primary"][:n], data[p], split, p) for p in PASSES[1:]}
    ids = {(r["score"]["yes_id"], r["score"]["no_id"]) for rows in data.values() for r in rows}
    if len(ids) != 1:
        raise ValueError("answer token drift")
    return {"sentinels": sentinels, "comparisons": comparisons,
            "pass": all(r["pass"] for r in [*sentinels.values(), *comparisons.values()])}


def technical_record(root):
    data, paths = panel(root, "technical")
    part = folder(root, "technical", "primary")
    first = part / "families/technical-000.json"
    marker = base._read(part / "first.json")
    if marker != {"first_sha256": base._digest(first),
                  "identity_sha256": canonical_hash(base._read(part / "identity.json"))}:
        raise ValueError("interruption checkpoint mismatch")
    for path in PASSES:
        receipts = [(p, base._read(p)) for p in sorted(
            (folder(root, "technical", path).parent / "attempts").glob("*.json"))]
        completed = [(p, r) for p, r in receipts if r["status"] == "complete"]
        if not completed:
            raise ValueError("missing completion receipt")
        if path == "primary":
            clean = [(p, r) for p, r in receipts if r.get("deliberate_stop") and r["status"] == "clean_stop"
                     and r["n_scored"]+r["n_skipped"] == 1]
            if len(clean) != 1 or not any(r["n_skipped"] >= 1 for _, r in completed):
                raise ValueError("missing technical stop and resume")
        paths[path]["load_seconds"] = max(r["load_seconds"] for _, r in receipts if r["load_seconds"])
        paths[path]["peak_memory_bytes"] = max(r["peak_memory_bytes"] for _, r in receipts if r["peak_memory_bytes"])
        paths[path]["receipts"] = {p.name: base._digest(p) for p, _ in receipts}
    checks = {s: _engineering({p: [r for r in rows if r["split"] == s]
                               for p, rows in data.items()}, s) for s in SPLITS}
    return {"model": TAG, "stage": "technical", "paths": paths, "checks": checks,
            "pass": all(c["pass"] for c in checks.values())}


def _lines(checks):
    return "\n".join(f"- {key.replace('_', ' ')} {'passed' if ok else 'failed'}"
                     for key, ok in checks.items())


def _engineering_lines(checks):
    out = []
    for p, check in checks["sentinels"].items():
        out.append(f"- {p} had median answer mass {check['mass']['medians']['all']:.5f} "
                   f"and {'passed' if check['pass'] else 'failed'} its two-item checks.")
    for p, info in checks["comparisons"].items():
        maxima = [max(max(x[k]["maximum_absolute"].values()) for x in info["questions"].values())
                  for k in ("nats", "probability")]
        out.append(f"- {p} {'passed' if info['pass'] else 'failed'} with maximum paired changes "
                   f"of {maxima[0]:.5g} nats and {maxima[1]:.5g} probability units.")
    return "\n".join(out)


def admit(root):
    record = technical_record(root)
    disposition = "eligible for development" if record["pass"] else "on hold"
    text = f"# Gemma technical screen\n\nThe poster screen is {disposition}. The two technical items do not enter calibration or practice.\n"
    for s in SPLITS:
        text += f"\n## Technical {s}\n\n"+_engineering_lines(record["checks"][s])+"\n"
    publish(root / "technical", {"gate.json": record}, text)
    return record["pass"]


def require_technical(root, pin):
    record = _verify_pin(root / "technical/gate.json", pin)
    if not record["pass"] or record != technical_record(root):
        raise ValueError("failed or stale technical gate")


def substitute(data, path):
    return data[path]+data["primary"][len(data[path]):]


def _calibration(root, pin):
    data, paths = panel(root, "calibration", pin)
    checks = _engineering(data, "calibration")
    fits = {p: m.calibrate(substitute(data, p)) for p in PASSES}
    changes = {p: [k for k, v in fits["primary"]["gates"].items() if v != fits[p]["gates"][k]]
               for p in PASSES[1:]}
    stable = checks["pass"] and not any(changes.values())
    return {"model": TAG, "technical_sha256": pin, "paths": paths, "checks": checks, "fits": fits,
            "gate_changes": changes, "numerically_admitted": stable,
            "pass": stable and fits["primary"]["pass"]}, data


def fit(root, pin):
    require_technical(root, pin)
    record, _ = _calibration(root, pin)
    status = ("eligible for practice analysis" if record["pass"] else
              "on numerical hold" if not record["numerically_admitted"] else "not assessable")
    primary = record["fits"]["primary"]
    text = (f"# Gemma calibration\n\nThe outcome readout is {status}. No practice responses were read. "
            "The state question cannot substitute for the action outcome.\n\n"+_lines(primary["gates"])
            +"\n\n"+_engineering_lines(record["checks"])+"\n")
    if any(record["gate_changes"].values()):
        text += "\nReplacing the paired items changed a calibration decision. Wider rescoring is required.\n"
    publish(root / "calibration", {"maps.json": record}, text)
    return record["pass"]


def _practice_report(result):
    primary = result["results"]["primary"]
    d = primary["O"]["decision"]
    status = ("eligible for a separately reviewed non-goal bridge" if result["pass"] else
              "on numerical hold" if not result["numerically_admitted"] else "not assessable")
    b = result["bootstrap"]
    text = (f"# Gemma poster practice\n\nThe dependent study is {status}. This run contains no informative task. "
            "It measures whether a calibrated prediction of taking the object can use a poster.\n\n"
            f"Across 48 items and eight equal-weight cells, mean regret was {d['mean_regret']:.7g}. "
            f"The cue-blind base-rate comparator loses 0.0512. The recovered share was {d['share']:.7g}. "
            "A constant 0.40 prediction recovers exactly half without using any cue.\n\n"
            "Uniform-stake regret is half the squared probability error. Repeated nouns among adjacent "
            "items limit generalization to new vocabularies. The interval resamples whole items and refits calibration.\n\n"
            f"The descriptive percentile interval was {b['interval']} from {b['valid']} valid draws "
            f"out of {b['draws']}. Interval availability and pass frequency have no effect on admission.\n\n"
            "## Outcome checks\n\n"+_lines(primary["gates"])+"\n\n")
    for p, orientation in (("y", "Positive"), ("n", "Negative")):
        detail = primary["O"]["polarities"][p]
        effects = detail["effects"]
        text += (f"{orientation} questions recovered {detail['share']:.5g}. "
                 f"For target and other names respectively, helpful gains against random were "
                 f"{effects['helpful_A']:.5g} and {effects['helpful_B']:.5g}. Reversal gains were "
                 f"{effects['reversed_A']:.5g} and {effects['reversed_B']:.5g}.\n\n")
    text += "## Numerical checks\n\n"+_engineering_lines(result["checks"])+"\n"
    for path, changes in result["gate_changes"].items():
        if changes:
            text += f"\n{path} changed {', '.join(changes)}. Wider rescoring is required.\n"
    return text


def analyze(root, pin, maps_pin):
    require_technical(root, pin)
    record = _verify_pin(root / "calibration/maps.json", maps_pin)
    expected, cal = _calibration(root, pin)
    if not record["pass"] or record != expected:
        raise ValueError("failed or stale calibration seal")
    # First access to a practice response. Pinned coefficients are applied directly.
    data, paths = panel(root, "practice", pin)
    checks = _engineering(data, "practice")
    fits = record["fits"]
    results = {"primary": m.practice(data["primary"], fits["primary"])}
    for p in PASSES[1:]:
        new = substitute(data, p)
        results[p+"_joint"] = m.practice(new, fits[p])
        results[p+"_practice"] = m.practice(new, fits["primary"])
        results[p+"_calibration"] = m.practice(data["primary"], fits[p])
    primary = results["primary"]
    changes = {path: [k for k, v in primary["gates"].items() if v != report["gates"][k]]
               for path, report in results.items() if path != "primary"}
    stable = checks["pass"] and not any(changes.values())
    result = {"model": TAG, "technical_sha256": pin, "maps_sha256": maps_pin, "paths": paths,
              "checks": checks, "results": results, "gate_changes": changes, "numerically_admitted": stable,
              "pass": stable and primary["pass"], "bootstrap": m.bootstrap(cal["primary"], data["primary"])}
    gate = {k: result[k] for k in ("model", "technical_sha256", "maps_sha256", "pass",
                                   "numerically_admitted", "gate_changes")}
    gate.update(gates=primary["gates"], metrics_sha256=canonical_hash(result))
    publish(root / "practice", {"metrics.json": result, "gate.json": gate}, _practice_report(result))
    return result["pass"]
