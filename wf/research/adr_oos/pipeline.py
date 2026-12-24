"""Staged locks. Run in an isolated process under the review and disclosure procedure in README."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from wf.research.adr import analysis, params
from . import design, evaluate, views
from .design import ARMS, MODES, LINES, canonical, digest, save
from .forecast import MATCH, REGIMES, RULES, fit, predict, weights


def roster(root):
    """Report status metadata without reading any predictions or supplied values."""
    available = {}
    for model in params.MODELS:
        base = Path(root) / model
        marker = params.status_record(root, model)
        if marker:
            available[model] = marker["status"]
        elif not base.exists():
            available[model] = "missing"
        elif (base / "conf/DONE.json").is_file():
            available[model] = "confirmation written, awaiting validation"
        elif (base / "gates.json").is_file():
            available[model] = "development gates written, awaiting validation or confirmation"
        else:
            available[model] = "incomplete"
    return available


def numerical(model, regime, training, test_rows, probes):
    """The forecast boundary has no file handles, prompt records or names as model features."""
    columns = {}
    for sample, train in training.items():
        test = test_rows[sample]
        target_ids = [r["order"] for r in test]
        if not train or not test:
            columns[sample] = dict(unavailable="empty side")
            continue
        coefs = fit(train, regime)
        predictions = {}
        for a, arm in enumerate(ARMS):
            kw = {} if regime == "strict" else dict(probes=probes[sample], targets=target_ids)
            predictions[arm] = predict(coefs, len(test), a, **kw)
        columns[sample] = dict(fit=coefs, forecasts=predictions)
    return columns


def table(model, regime, columns, test_rows):
    """Canonical JSON Lines ordered by the eight-field key. Keep reasons next to unavailable values."""
    for sample, entry in sorted(columns.items()):
        if "unavailable" in entry:
            continue
        rows = sorted(enumerate(test_rows[sample]), key=lambda pair: pair[1]["fid"])
        if len({r["fid"] for _, r in rows}) != len(rows):
            raise ValueError("duplicate family key")
        for arm, (results, reasons, _) in sorted(entry["forecasts"].items()):
            expected = RULES + (MATCH if (regime, arm) == ("conditional", "goal") else ())
            if set(results) & set(reasons) or set(results) | set(reasons) != set(expected):
                raise ValueError("rule coverage")
            for i, row in rows:
                for mi, mode in sorted(enumerate(MODES), key=lambda item: item[1]):
                    for li, line in sorted(enumerate(LINES), key=lambda item: item[1]):
                        for rule in sorted(expected):
                            value = float(results[rule][i, mi, li]) if rule in results else None
                            yield canonical([model, sample, regime, arm, row["fid"], mode, line, rule,
                                             value, reasons.get(rule)])


def make_stage(kw, rows, model, regime):
    parts = views.samples(rows)
    train = {s: views.training(kw, tr) if tr else None for s, (tr, _) in parts.items()}
    test = {s: te for s, (_, te) in parts.items()}
    probes = {} if regime == "strict" else {s: views.test_probes(kw, te) for s, te in test.items() if te}
    result = numerical(model, regime, train, test, probes)
    return result, test, train, probes


def forecast_receipts(model, regime, result, test, destination=None):
    h = sha256()
    count = 0
    handle = (destination / (regime + ".jsonl")).open("xb") if destination else None
    try:
        for line in table(model, regime, result, test):
            h.update(line)
            count += 1
            if handle:
                handle.write(line)
    finally:
        if handle:
            handle.close()
    diagnostics = {k: v["fit"] if "fit" in v else v for k, v in result.items()}
    if destination:
        save(destination / (regime + "_fits.json"), diagnostics)
    return dict(rows=count, table=h.hexdigest(), fits=sha256(canonical(diagnostics)).hexdigest())


def verify_receipt(path, regime, receipt):
    if (digest(path / (regime + ".jsonl")) != receipt["table"] or
            digest(path / (regime + "_fits.json")) != receipt["fits"]):
        raise ValueError(f"{regime} predictions or fits changed")


def seal(kw, rows, model, dest):
    """Write strict receipt before permitting any conditional extraction."""
    sealed = {}
    for regime in REGIMES:
        result, test, _, _ = make_stage(kw, rows, model, regime)
        receipt = forecast_receipts(model, regime, result, test, dest)
        verify_receipt(dest, regime, receipt)
        save(dest / (regime + "_lock.json"), receipt)
        sealed[regime] = receipt
    return sealed


def lock(root, model, prepared, design_sha, manifest, receipt_sha, dest):
    rows, _ = design.verify(prepared, design_sha)
    if digest(manifest) != receipt_sha:
        raise ValueError("input manifest receipt mismatch")
    locked = json.loads(Path(manifest).read_text())
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "input_hashes.json", locked)
    try:
        kw, provenance, failures = views.validate(root, model, locked)
    except (analysis.MalformedInput, ValueError, KeyError, OSError) as exc:
        save(dest / "integrity.json", dict(model=model, exception=type(exc).__name__, detail=str(exc)))
        save(dest / "status.json", dict(model=model, status="validation refused"))
        raise ValueError("validation refused, see quarantined integrity record") from None
    save(dest / "provenance.json", provenance)
    if failures:
        result = dict(model=model, status="not assessable", failed_gates=failures)
    else:
        receipts = seal(kw, rows, model, dest)
        result = dict(model=model, status="both locked", receipts=receipts)
    result.update(design_sha=design_sha, input_inventory=digest(dest / "input_hashes.json"),
                  provenance=digest(dest / "provenance.json"))
    save(dest / "status.json", result)
    return digest(dest / "status.json")


def preserve_original(out, original, provenance):
    """Use precisely the original CLI serialization, including undefined secondary ratios."""
    result = dict(original, inputs=provenance)
    with (out / "original.json").open("x") as stream:
        json.dump(result, stream, indent=1, default=float)
    undefined = []

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, [*path, key])
        elif isinstance(value, (tuple, list)):
            for i, child in enumerate(value):
                visit(child, [*path, i])
        elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
            undefined.append(path)

    visit(result, [])
    dev = original["gates"]["det_check"]
    conf = original["confirmatory"]["secondaries"]["det_max_abs_nats"]
    warning = dict(nonfinite_original_fields=undefined, development_duplicate_flag=dev["flag"],
                   confirmation_target_mean_duplicate_flag=bool(conf > 1.e-3),
                   audit_label=(original.get("audit") or {}).get("label"))
    warning["hold_interpretation"] = bool(undefined or dev["flag"] or conf > 1.e-3)
    save(out / "original_warnings.json", warning)
    return warning


def release(root, prepared, dest, status_sha, out):
    dest, out = Path(dest), Path(out)
    if digest(dest / "status.json") != status_sha:
        raise ValueError("incorrect external prediction lock")
    status = json.loads((dest / "status.json").read_text())
    if status["status"] != "both locked":
        raise ValueError("model has no eligible forecast")
    rows, arrays = design.verify(prepared, status["design_sha"])
    model = status["model"]
    for regime in REGIMES:
        receipt = status["receipts"][regime]
        verify_receipt(dest, regime, receipt)
        if canonical(receipt) != (dest / (regime+"_lock.json")).read_bytes():
            raise ValueError("individual receipt changed")
    if digest(dest / "input_hashes.json") != status["input_inventory"]:
        raise ValueError("changed input inventory")
    kw, provenance, failures = views.validate(root, model, json.loads((dest / "input_hashes.json").read_text()))
    if (failures or canonical(provenance) != (dest / "provenance.json").read_bytes()
            or digest(dest / "provenance.json") != status["provenance"]):
        raise ValueError("provenance or eligibility changed")
    forecasts = {}
    for regime in REGIMES:
        result, test, train, probes = make_stage(kw, rows, model, regime)
        if forecast_receipts(model, regime, result, test) != status["receipts"][regime]:
            raise ValueError("restricted refit differs from locked forecasts")
        forecasts[regime] = result
    out.mkdir(parents=True, exist_ok=False)
    original = analysis.analyse(model, **kw)
    warning = preserve_original(out, original, provenance)
    metrics = dict(model=model, status_sha=status_sha, original_warnings=warning, modes=MODES, lines=LINES,
                   primary=MODES[2:], positive=MODES[:2], reference="same-arm neutral",
                   error_units="percentage points for signed, absolute and RMS. Squared probability for losses.",
                   audit=evaluate.audit(kw, test["main"]), samples={})
    for sample, te in test.items():
        if not te or train[sample] is None:
            metrics["samples"][sample] = {"unavailable": "empty side"}
            continue
        w = weights([row["order"] for row in te])
        y = {arm: views.open_shifts(kw, te, arm, MODES) for arm in ARMS}
        metrics["samples"][sample] = {
            regime: {arm: evaluate.metrics(branch[sample]["forecasts"][arm], y[arm], w) for arm in ARMS}
            for regime, branch in forecasts.items()}
        if sample == "main":
            metrics["inference"] = evaluate.bootstrap(train[sample], probes[sample], y["goal"], arrays)
    save(out / "metrics.json", metrics)
    save(out / "checksums.json", {f.name: digest(f) for f in out.iterdir()})
    return digest(out / "checksums.json")
