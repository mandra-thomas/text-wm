"""CSA run parameters addendum and per-model status markers.

The addendum `CSA_parameters.md` holds exactly two lines of the form "- `NAME`: `value`":

- `CARD_80GB`: `H100` or `none` (with `none`, the model that needs an 80 GB card is "not run (hardware)");
- `QUEUE_ORDER`: the three models, comma-separated, each once.

The models (three; Qwen3.8-27B deferred), the family counts (64 dev, 256 confirmatory), the arms, the gates, the
margins and the analysis are part of the design (design note sections 5, 7, 9 and 11), not parameters. There is no
GPU-hour parameter: the design is sized for power and information, not for a budget.

Status markers: "not run (access)", "not run (hardware)", "not assessable (refused: <check>)". A refused marker is
never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MODELS = ("gemma4-31b-it", "qwen3-8b", "qwen3.5-9b")
DEFERRED = ("qwen3.8-27b",)
NEEDS_80GB = ("gemma4-31b-it",)
ALLOWED = {"CARD_80GB": ("H100", "none")}
REQUIRED = ("CARD_80GB", "QUEUE_ORDER")
LINE = re.compile(r"^\s*-\s*`([A-Za-z0-9_]+)`\s*:\s*`([^`]*)`\s*$")
STATUS_REASONS = ("access",)
# Refusing checks: GT (single-token codes, design section 7) and the smoke's cache criterion. Part 2 owns the scorer
# that raises them; extending this list needs a design reference.
REFUSED_CHECKS = ("tokenization", "prefix_cache")
REFUSED_PREFIX = "not assessable (refused: "
TEST_ENV = "WF_CSA_TEST"


@dataclass(frozen=True)
class Params:
    card_80gb: str
    queue_order: tuple[str, ...]
    sha256: str
    path: str

    def not_run_hardware(self) -> tuple[str, ...]:
        return tuple(m for m in MODELS if m in NEEDS_80GB) if self.card_80gb == "none" else ()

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
            raise SystemExit(f"{path}: unknown parameter {name!r} (CSA has only {', '.join(REQUIRED)})")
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
    return Params(card_80gb=found["CARD_80GB"], queue_order=order,
                  sha256=hashlib.sha256(text.encode()).hexdigest(), path=str(path))


def load(path: str | Path | None) -> Params:
    """Refuses (SystemExit) without a parsable addendum."""
    if path is None:
        raise SystemExit("no CSA_parameters.md given: refusing to start without the addendum")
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
        raise SystemExit(f"{model} is not a CSA model")
    if not detail:
        raise SystemExit("reason access needs a detail naming the calendar or authorization limit and its date")
    old = status_record(root, model)
    if old is not None and is_refused(old["status"]):
        raise SystemExit(f"{model}: status is {old['status']!r}; a refused marker is never overwritten")
    return _write_status(root, model, {"model": model, "status": f"not run ({reason})", "detail": detail,
                                       "params_sha256": params.sha256})


def mark_refused(root: Path, model: str, check: str, detail, params: Params) -> Path:
    if check not in REFUSED_CHECKS:
        raise SystemExit(f"check must be one of {REFUSED_CHECKS}")
    if model not in MODELS:
        raise SystemExit(f"{model} is not a CSA model")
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
    if rec is not None:
        return rec["status"]
    return "incomplete"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CSA parameters addendum and status markers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("params")
    n = sub.add_parser("mark-not-run")
    n.add_argument("--params", required=True)
    n.add_argument("--root", required=True)
    n.add_argument("--model", required=True)
    n.add_argument("--reason", required=True, choices=STATUS_REASONS)
    n.add_argument("--detail", required=True)
    a = ap.parse_args(argv)
    p = load(a.params)
    if a.cmd == "check":
        print(json.dumps(p.record(), indent=1, sort_keys=True))
        return 0
    print(mark_not_run(Path(a.root), a.model, a.reason, p, {"text": a.detail}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
