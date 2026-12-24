"""Quarantined source validation and the projections allowed at each lock."""
from pathlib import Path
import json

import numpy as np

from wf.research.adr import analysis, items, params
from .design import ADDENDUM, ARMS, LINES, MODES, bindings, cell, digest
from .forecast import Probe, Training, weights


def inventory(root, model):
    """Only scientific inputs read by load_run. No smoke, invocation records or timing logs."""
    base = Path(root) / model
    paths = [base / name for name in ("audit.json", "gtok_dev.json", "gates.json")]
    for stage in ("dev", "conf"):
        directory = base / stage
        if stage == "conf" and not directory.exists():
            continue
        paths.extend(directory / f for f in ("run_meta.json", "DONE.json"))
        families = {f["id"] + ".json" for f in items.families(stage)}
        if {p.name for p in directory.glob("adr2-*.json")} != families:
            raise ValueError(f"{stage} family inventory mismatch")
        paths.extend(directory / f for f in sorted(families))
    return {str(p.relative_to(base)): digest(p) for p in paths}


def validate(root, model, locked):
    """Full inputs stay here. Only the joint eligibility decision leaves before forecasting."""
    if model not in params.MODELS:
        raise ValueError("unknown model")
    base = Path(root) / model
    expected = bindings()
    metadata = params.load(ADDENDUM)
    if params.status_record(root, model) or model in metadata.not_run_hardware():
        raise ValueError("model has a status marker or is unavailable")
    if inventory(root, model) != locked:
        raise ValueError("input snapshot differs from its external receipt")
    kw, provenance = analysis.load_run(str(root), model)
    for stage in ("dev", "conf"):
        if not provenance[stage]:
            continue
        meta = json.loads((base / stage / "run_meta.json").read_text())
        for k, expected_value in (("commit", expected["scoring_commit"]),
                                  ("revision", expected["revisions"][model]),
                                  ("params_sha256", expected["params"]),
                                  ("items_sha256", expected["items"])):
            if meta.get(k) != expected_value:
                raise ValueError(f"unexpected {stage} {k}")
    g = json.loads((base / "gates.json").read_text())
    if g["commit"] != expected["scoring_commit"]:
        raise ValueError("unexpected gate commit")
    joint = ("G-TOK", "G-MASS", "G-MAP", "G-DET", "KB", "KG-SIGN", "KG-MAG", "KG-NULL")
    failures = [name for name in joint if not g["gates"][name]["passed"]]
    if inventory(root, model) != locked:
        raise ValueError("source changed during validation")
    return kw, provenance, failures


def extract(kw, rows, cells):
    """Select cell keys before pooling. No evaluation open cell is passed to either predictor."""
    ix = {f["id"]: (f, r) for f, r in zip(kw["conf_fams"], kw["conf_recs"], strict=True)}
    keys = [items.cell_key(c) for c in cells]
    result = []
    for row in rows:
        fam, rec = ix[row["fid"]]
        logits = analysis.family_L(fam, rec["prompts"], cells)
        result.append([logits[k] for k in keys])
    vals = np.asarray(result, dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("non-finite pooled logit")
    return vals, np.asarray([[items.sig(x) for x in line] for line in vals])


def probes(kw, rows, modes):
    cells = [cell("B", arm=arm, line=line) for arm in ARMS for line in (*LINES, "neutral")]
    cells += [cell("S", arm="goal", line="neutral", mode=m, z=z) for m in modes for z in (1, 0)]
    _, p = extract(kw, rows, cells)
    b = p[:, :6].reshape(-1, 2, 3)
    s = p[:, 6:].reshape(-1, len(modes), 2)
    return Probe(b[:, :, :2] - b[:, :, 2:], s[:, :, 0] - s[:, :, 1])


def open_shifts(kw, rows, arm, modes):
    cells = [cell("O", arm=arm, line=line, mode=m) for m in modes for line in (*LINES, "neutral")]
    _, p = extract(kw, rows, cells)
    p = p.reshape(-1, len(modes), 3)
    return p[:, :, :2] - p[:, :, 2:]


def training(kw, rows):
    if any(r["side"] != "train" for r in rows):
        raise ValueError("evaluation row in training")
    return Training(probes(kw, rows, MODES[:2]), open_shifts(kw, rows, "goal", MODES[:2]),
                    weights([r["order"] for r in rows]))


def test_probes(kw, rows):
    if any(r["side"] != "test" for r in rows):
        raise ValueError("expected evaluation rows")
    return probes(kw, rows, MODES)


def samples(rows):
    return {sample: tuple([r for r in rows if r["side"] == side and
                           (sample == "main" or r["restricted"])] for side in ("train", "test"))
            for sample in ("main", "restricted")}
