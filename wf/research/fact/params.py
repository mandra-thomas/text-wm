"""FACT run parameters addendum, model roster and per-model status markers.

The addendum `FACT_parameters.md` holds exactly three lines of the form "- `NAME`: `value`":

- `CARD_80GB`: `H100` or `none` (with `none`, the model that needs an 80 GB card is "not run (hardware)");
- `QUEUE_ORDER`: the two models, comma-separated, each once;
- `N_ITEMS`: `pending` until the development reports exist, then the common confirmatory item count of rule F4 (a
  multiple of 16 from 176 to 320, the larger of the two models' `F4_items`). The confirmatory stage refuses `pending`.

Everything else (arms, cells, gates, margins, analysis) is part of the design, not a parameter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from wf.research.fact.items import check_n
from wf.research.ls.models import ROSTER, Spec

MODELS = ("qwen3-8b", "gemma4-31b-it")
SPECS: dict[str, Spec] = {m: ROSTER[m] for m in MODELS}
NEEDS_80GB = ("gemma4-31b-it",)
SCRATCH_N_CHOICES = (128, 256, 384)
SCRATCH_N = 256                                   # generated tokens of SCRATCH: `scratch_common_n` of both models
BRIDGE_TOL = 0.02                                 # nats, on every `lp_yes` and `lp_no`: G-B, G-B2 and G-B-LS96
BOOT_SEED = 20261224                              # default_rng(BOOT_SEED) per model: resamples of the frozen analysis
# Development gates. A failed model gate ends the model (no dev item with a goal line, no confirmatory job). A failed
# component gate removes only what is named beside it.
MODEL_GATES = ("G-B", "G-S1a", "G-S2")
COMPONENT_GATES = {"G-S1b": "the slope", "G-AI": "the action-irrelevant families", "G-SC": "the C tests"}
CONF_GATES = ("G-B2", "G-B-LS96")                 # confirmatory job; a failure makes the model not assessable
GATES = (*MODEL_GATES, *COMPONENT_GATES, *CONF_GATES)
ALLOWED = {"CARD_80GB": ("H100", "none")}
REQUIRED = ("CARD_80GB", "QUEUE_ORDER", "N_ITEMS")
PENDING = "pending"
LINE = re.compile(r"^\s*-\s*`([A-Za-z0-9_]+)`\s*:\s*`([^`]*)`\s*$")
STATUS_REASONS = ("access",)
REFUSED_CHECKS = ("tokenization", "prefix_cache", *CONF_GATES)
REFUSED_PREFIX = "not assessable (refused: "
TEST_ENV = "WF_FACT_TEST"


@dataclass(frozen=True)
class Params:
    card_80gb: str
    queue_order: tuple[str, ...]
    n_items: int | None               # None: pending
    sha256: str
    path: str

    def not_run_hardware(self) -> tuple[str, ...]:
        return NEEDS_80GB if self.card_80gb == "none" else ()

    def require_n(self) -> int:
        if self.n_items is None:
            raise SystemExit("N_ITEMS is pending: the confirmatory stage is refused")
        return self.n_items

    def record(self) -> dict:
        d = asdict(self)
        d["queue_order"] = list(self.queue_order)
        d["path"] = Path(self.path).name          # no local paths in records
        d["models"] = list(MODELS)
        d["not_run_hardware"] = list(self.not_run_hardware())
        return d


def parse_text(text: str, path: str = "<text>") -> Params:
    if "FIXTURE" in text and os.environ.get(TEST_ENV) != "1":
        raise SystemExit(f"{path}: this is a test fixture (contains FIXTURE); refused outside the tests")
    found: dict[str, str] = {}
    for ln in text.splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        name, value = m.group(1), m.group(2).strip()
        if name not in REQUIRED:
            raise SystemExit(f"{path}: unknown parameter {name!r} (FACT has only {', '.join(REQUIRED)})")
        if name in found:
            raise SystemExit(f"{path}: parameter {name} given more than once")
        found[name] = value
    missing = [n for n in REQUIRED if n not in found]
    if missing:
        raise SystemExit(f"{path}: missing parameter(s) {missing}")
    for n, allowed in ALLOWED.items():
        if found[n] not in allowed:
            raise SystemExit(f"{path}: {n} = {found[n]!r} is not one of {allowed}")
    order = tuple(x.strip() for x in found["QUEUE_ORDER"].split(","))
    if len(order) != len(set(order)) or set(order) != set(MODELS):
        raise SystemExit(f"{path}: QUEUE_ORDER must list exactly {', '.join(MODELS)}, each once; got {order}")
    v = found["N_ITEMS"]
    if v != PENDING and not re.fullmatch(r"[0-9]+", v):
        raise SystemExit(f"{path}: N_ITEMS = {v!r} is neither `{PENDING}` nor a whole number")
    return Params(card_80gb=found["CARD_80GB"], queue_order=order, n_items=None if v == PENDING else check_n(int(v)),
                  sha256=hashlib.sha256(text.encode()).hexdigest(), path=str(path))


def load(path: str | Path | None) -> Params:
    """Refuses (SystemExit) without a parsable addendum."""
    if path is None:
        raise SystemExit("no FACT_parameters.md given: refusing to start without the addendum")
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{p.name}: the addendum does not exist; refusing to start")
    return parse_text(p.read_text(), str(p))


def common_n(f4_items: dict[str, int | None]) -> int:
    """N_ITEMS from the two models' `F4_items`: the larger. None marks a model that has no `F4_items` because it was not
    run or failed a model gate; it must be passed explicitly, so a forgotten report is refused."""
    if set(f4_items) != set(MODELS):
        raise SystemExit(f"F4_items are needed for exactly {MODELS} (None for a model without dev effects)")
    have = [check_n(v) for v in f4_items.values() if v is not None]
    if not have:
        raise SystemExit("no model has F4_items: there is no confirmatory stage")
    return max(have)


def scratch_n_rule(fact_positions: float, scratch_positions: dict[int, float]) -> int | None:
    """One model's N: the smallest of 128, 256, 384 at which SCRATCH's mean positions per decision reach FACT's. None if
    no allowed N does: SCRATCH is then not run in that model and its C tests are not tested."""
    if set(scratch_positions) != set(SCRATCH_N_CHOICES):
        raise ValueError(f"positions are needed at {SCRATCH_N_CHOICES}")
    for n in SCRATCH_N_CHOICES:
        if scratch_positions[n] >= fact_positions:
            return n
    return None


def scratch_common_n(model_n: dict[str, int | None]) -> int | None:
    """The N that every model with a qualifying N uses: the largest of them. None if no model has one."""
    return max((n for n in model_n.values() if n is not None), default=None)


# ----------------------------------------------------------------------------- model status


def status_path(root: Path, model: str) -> Path:
    return Path(root) / "status" / f"{model}.json"


def status_record(root: Path, model: str) -> dict | None:
    p = status_path(root, model)
    return json.loads(p.read_text()) if p.exists() else None


def is_refused(status: str) -> bool:
    return status.startswith(REFUSED_PREFIX)


def _write_status(root: Path, model: str, rec: dict) -> Path:
    p = status_path(root, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)
    return p


def mark_not_run(root: Path, model: str, reason: str, params: Params, detail: dict | None = None) -> Path:
    if reason not in STATUS_REASONS:
        raise SystemExit(f"reason must be one of {STATUS_REASONS} (hardware is derived from CARD_80GB)")
    if model not in MODELS:
        raise SystemExit(f"{model} is not a FACT model")
    if not detail:
        raise SystemExit("reason access needs a detail naming the limit and its date")
    old = status_record(root, model)
    if old is not None and is_refused(old["status"]):
        raise SystemExit(f"{model}: status is {old['status']!r}; a refused marker is never overwritten")
    return _write_status(root, model, {"model": model, "status": f"not run ({reason})", "detail": detail,
                                       "params_sha256": params.sha256})


def mark_refused(root: Path, model: str, check: str, detail, params: Params) -> Path:
    if check not in REFUSED_CHECKS:
        raise SystemExit(f"check must be one of {REFUSED_CHECKS}")
    if model not in MODELS:
        raise SystemExit(f"{model} is not a FACT model")
    old = status_record(root, model)
    if old is not None and is_refused(old["status"]):
        return status_path(root, model)
    return _write_status(root, model, {"model": model, "status": f"{REFUSED_PREFIX}{check})", "check": check,
                                       "detail": detail, "params_sha256": params.sha256})


def model_status(root: Path, model: str, params: Params, complete: bool) -> str:
    """In this order: 'not run (hardware)'; 'not assessable (refused: <check>)'; 'complete'; 'not run (access)';
    'incomplete'."""
    if model in params.not_run_hardware():
        return "not run (hardware)"
    rec = status_record(root, model)
    if rec is not None and is_refused(rec["status"]):
        return rec["status"]
    if complete:
        return "complete"
    return rec["status"] if rec is not None else "incomplete"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FACT parameters addendum")
    ap.add_argument("cmd", choices=("check",))
    ap.add_argument("params")
    a = ap.parse_args(argv)
    print(json.dumps(load(a.params).record(), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
