"""EXP1b parameters addendum (design section 15) and per-model status markers.

The addendum `EXP1b_parameters.md` holds exactly three lines of the form "- `NAME`: `value`":

- `CARD_80GB`: `H100` or `none` (with `none`, the model that needs an 80 GB card is "not run (hardware)");
- `BUDGET_GPUH`: a finite number above 0;
- `QUEUE_ORDER`: the three models, comma-separated, each once.

The models (three), the items (96) and the run condition are part of the design, not parameters. Status markers follow
EXP1 section 14: "not run (budget)", "not run (access)", "not run (hardware)", "not assessable (refused: <check>)".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MODELS = ("qwen3-8b", "qwen3.5-9b", "gemma4-31b-it")
NEEDS_80GB = ("gemma4-31b-it",)
ALLOWED = {"CARD_80GB": ("H100", "none")}
REQUIRED = ("CARD_80GB", "BUDGET_GPUH", "QUEUE_ORDER")
LINE = re.compile(r"^\s*-\s*`([A-Za-z0-9_]+)`\s*:\s*`([^`]*)`\s*$")
STATUS_REASONS = ("budget", "access")
# Refusing checks of EXP1b (design 6.1 tokenization; the smoke's prefix-cache criterion as in EXP1). Part 2 owns the
# scorer that raises them; extending this list needs a design reference.
REFUSED_CHECKS = ("tokenization", "prefix_cache")
REFUSED_PREFIX = "not assessable (refused: "
TEST_ENV = "WF_LSQB_TEST"


@dataclass(frozen=True)
class Params:
    card_80gb: str
    budget_gpuh: float
    queue_order: tuple[str, ...]
    sha256: str
    path: str

    @property
    def model_tags(self) -> tuple[str, ...]:
        return MODELS

    def not_run_hardware(self) -> tuple[str, ...]:
        return tuple(m for m in MODELS if m in NEEDS_80GB) if self.card_80gb == "none" else ()

    def record(self) -> dict:
        d = asdict(self)
        d["queue_order"] = list(self.queue_order)
        d["path"] = Path(self.path).name          # no local paths in records
        d["model_tags"] = list(MODELS)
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
            raise SystemExit(f"{path}: unknown parameter {name!r} (EXP1b has only {', '.join(REQUIRED)})")
        if name in found:
            raise SystemExit(f"{path}: parameter {name} given more than once")
        found[name] = value
    missing = [n for n in REQUIRED if n not in found]
    if missing:
        raise SystemExit(f"{path}: missing parameter(s) {missing}")
    for n, allowed in ALLOWED.items():
        if found[n] not in allowed:
            raise SystemExit(f"{path}: {n} = {found[n]!r} is not one of {allowed}")
    try:
        budget = float(found["BUDGET_GPUH"])
    except ValueError:
        raise SystemExit(f"{path}: BUDGET_GPUH = {found['BUDGET_GPUH']!r} is not a number") from None
    if not budget > 0 or budget != budget or budget == float("inf"):
        raise SystemExit(f"{path}: BUDGET_GPUH must be a finite number above 0")
    order = tuple(x.strip() for x in found["QUEUE_ORDER"].split(","))
    if len(order) != len(set(order)) or set(order) != set(MODELS):
        raise SystemExit(f"{path}: QUEUE_ORDER must list exactly {', '.join(MODELS)}, each once; got {order}")
    return Params(card_80gb=found["CARD_80GB"], budget_gpuh=budget, queue_order=order,
                  sha256=hashlib.sha256(text.encode()).hexdigest(), path=str(path))


def load(path: str | Path | None) -> Params:
    """Refuses (SystemExit) without a parsable addendum."""
    if path is None:
        raise SystemExit("no EXP1b_parameters.md given: refusing to start without the addendum")
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{p.name}: the addendum does not exist; refusing to start")
    return parse_text(p.read_text(), str(p))


# ----------------------------------------------------------------------------- model status


def status_path(root: Path, model: str) -> Path:
    return Path(root) / "status" / f"{model}.json"


def status_record(root: Path, model: str) -> dict | None:
    p = status_path(root, model)
    return json.loads(p.read_text()) if p.exists() else None


def _write_status(root: Path, model: str, rec: dict) -> Path:
    p = status_path(root, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)
    return p


def is_refused(status: str) -> bool:
    return status.startswith(REFUSED_PREFIX)


def mark_not_run(root: Path, model: str, reason: str, params: Params, detail: dict | None = None) -> Path:
    if reason not in STATUS_REASONS:
        raise SystemExit(f"reason must be one of {STATUS_REASONS} (hardware is derived from CARD_80GB)")
    if model not in MODELS:
        raise SystemExit(f"{model} is not an EXP1b model")
    if reason == "access" and not detail:
        raise SystemExit("reason access needs a detail naming the calendar or authorization limit and its date")
    old = status_record(root, model)
    if old is not None and is_refused(old["status"]):
        raise SystemExit(f"{model}: status is {old['status']!r}; a refused marker is never overwritten")
    rec = {"model": model, "status": f"not run ({reason})", "params_sha256": params.sha256}
    if detail:
        rec["detail"] = detail
    return _write_status(root, model, rec)


def mark_refused(root: Path, model: str, check: str, detail, params: Params) -> Path:
    if check not in REFUSED_CHECKS:
        raise SystemExit(f"check must be one of {REFUSED_CHECKS}")
    if model not in MODELS:
        raise SystemExit(f"{model} is not an EXP1b model")
    old = status_record(root, model)
    if old is not None and is_refused(old["status"]):
        return status_path(root, model)
    return _write_status(root, model, {"model": model, "status": f"{REFUSED_PREFIX}{check})", "check": check,
                                       "detail": detail, "params_sha256": params.sha256})


def model_status(root: Path, model: str, params: Params, complete: bool, run_condition: dict) -> str:
    """In this order: 'not run (run condition not met)' (from the run-condition record); 'not run (hardware)';
    'not assessable (refused: <check>)'; 'complete'; 'not run (budget)' or 'not run (access)'; 'incomplete'."""
    from wf.research.lsqb import trigger as T
    if not T.is_run(run_condition, model):
        return T.NOT_RUN
    if model in params.not_run_hardware():
        return "not run (hardware)"
    rec = status_record(root, model)
    if rec is not None and is_refused(rec["status"]):
        return rec["status"]
    if complete:
        return "complete"
    if rec is not None:
        return rec["status"]
    return "incomplete"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP1b parameters addendum and status markers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("params")
    n = sub.add_parser("mark-not-run")
    n.add_argument("--params", required=True)
    n.add_argument("--root", required=True)
    n.add_argument("--model", required=True)
    n.add_argument("--reason", required=True, choices=STATUS_REASONS)
    n.add_argument("--detail", default=None)
    a = ap.parse_args(argv)
    p = load(a.params)
    if a.cmd == "check":
        print(json.dumps(p.record(), indent=1, sort_keys=True))
        return 0
    print(mark_not_run(Path(a.root), a.model, a.reason, p, {"text": a.detail} if a.detail else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
