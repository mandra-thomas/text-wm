"""The named parameters of design section 14, read from the tagged addendum `EXP1_parameters.md`.

The addendum is a Markdown file whose parameter lines have the form

    - `NAME`: `value`

Every required name must occur exactly once; an unknown name, a repeated name or a value outside the allowed set is
refused (SystemExit). Other lines (prose, headings) are ignored. The file's SHA-256 is recorded in every run record and
in metrics.json. A file containing the word FIXTURE is the test fixture and is refused unless WF_LSQ_TEST=1.

`MARGIN_R` is NOT an addendum parameter: section 12 fixes "the margin formulas" at the freeze tag and section 14 says
the addendum cannot change "any gate, margin, estimand or rule" (review B2). It is a design constant below, selecting
between the two readings of the margin's response R that the note contains (section 6.2: the label's +2 contrast;
section 6.4: the LS formula, half the difference between the +2 and the -2 contrasts), for both readouts. The owner
fixed it on 2026-12-20 (EXP1_house_question_free.md, "Owner decisions before freeze (2026-12-20)", item 1):
`level2_contrast`, for both readouts. The refusal of `margin_r()` while the constant is None or outside the allowed
values is kept as a guard. An addendum that contains the name is refused. Both definitions are computed and recorded in
every gates file; only the selected one enters a reading.

Model status markers (status/<model>.json, written atomically):

- "not run (budget)": by the chain (pace/EXP1_submit.sh) or the operator,
      python -m wf.research.lsq.params mark-not-run --root RUN --model TAG --reason budget [--detail JSON]
- "not run (access)": by the operator only, when a calendar or authorization limit (end of the cluster authorization,
  or queue waits outlasting an access window) stops a model before its scores are complete (review m5 of 2026-12-20,
  implementation clarification 23); --detail is required and names the limit and the date:
      python -m wf.research.lsq.params mark-not-run --root RUN --model TAG --reason access --detail JSON
  It is neither a gate failure, nor budget exhaustion, nor an indeterminate or equivalence reading; the model counts
  as run but not assessable for 9.7 and is never scored elsewhere.
- "not assessable (refused: <check>)": written by the scorer when a refusing check stops the model (implementation
  clarification 17; check = tokenization | GC | prefix_cache). A refused marker is never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

FOUR = ("gemma4-31b-it", "qwen3-8b", "llama3.1-8b", "qwen3.5-9b")
SEVEN = FOUR + ("mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.8-27b")
NEEDS_80GB = ("qwen3.8-27b", "gemma4-31b-it")
MODEL_SETS = {"four": FOUR, "seven": SEVEN}
MARGIN_R_VALUES = ("level2_contrast", "ls_half_difference")
ALLOWED = {"CARD_80GB": ("H100", "none"), "MODELS": ("four", "seven"), "ITEMS": ("96", "128"),
           "AUDIT_FEED": ("yes", "no")}
REQUIRED = ("CARD_80GB", "MODELS", "ITEMS", "AUDIT_FEED", "BUDGET_GPUH", "QUEUE_ORDER")
LINE = re.compile(r"^\s*-\s*`([A-Za-z0-9_]+)`\s*:\s*`([^`]*)`\s*$")
STATUS_REASONS = ("budget", "access")
REFUSED_CHECKS = ("tokenization", "GC", "prefix_cache")
REFUSED_PREFIX = "not assessable (refused: "

# Design constant (review B2): one of MARGIN_R_VALUES, fixed in the note before the freeze tag. Owner decision of
# 2026-12-20: level2_contrast (R = the label's open-history A-minus-B contrast at +2) for both readouts.
MARGIN_R: str | None = "level2_contrast"
MARGIN_R_DECISION = ("EXP1_house_question_free.md, 'Owner decisions before freeze (2026-12-20)', item 1 "
                     "(sections 6.2, 6.4)")


def margin_r() -> str:
    """The margin definition in force (level2_contrast); refuses (SystemExit) if the constant is unset or invalid."""
    if MARGIN_R is None:
        raise SystemExit(f"MARGIN_R is not fixed: the margin definition is an open owner decision ({MARGIN_R_DECISION}); "
                         "no practice gate or analysis can run until it is set in the note and the code before the "
                         "freeze tag")
    if MARGIN_R not in MARGIN_R_VALUES:
        raise SystemExit(f"MARGIN_R = {MARGIN_R!r} is not one of {MARGIN_R_VALUES}")
    return MARGIN_R


@dataclass(frozen=True)
class Params:
    card_80gb: str
    models: str
    items: int
    audit_feed: str
    budget_gpuh: float
    queue_order: tuple[str, ...]
    sha256: str
    path: str

    @property
    def model_tags(self) -> tuple[str, ...]:
        return MODEL_SETS[self.models]

    def not_run_hardware(self) -> tuple[str, ...]:
        """Models of MODELS that need an 80 GB card when CARD_80GB is none (section 14, item 1)."""
        if self.card_80gb == "none":
            return tuple(m for m in self.model_tags if m in NEEDS_80GB)
        return ()

    def record(self) -> dict:
        d = asdict(self)
        d["queue_order"] = list(self.queue_order)
        d["model_tags"] = list(self.model_tags)
        d["not_run_hardware"] = list(self.not_run_hardware())
        return d


def parse_text(text: str, path: str = "<text>") -> Params:
    if "FIXTURE" in text and os.environ.get("WF_LSQ_TEST") != "1":
        raise SystemExit(f"{path}: this is the test fixture (contains FIXTURE); refused outside the tests")
    if "MARGIN_R" in text:
        raise SystemExit(f"{path}: the addendum names MARGIN_R; a margin is fixed in the note, section 14 forbids the "
                         "addendum to set one")
    found: dict[str, str] = {}
    for ln in text.splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        name, value = m.group(1), m.group(2).strip()
        if name not in REQUIRED:
            raise SystemExit(f"{path}: unknown parameter {name!r}")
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
    tags = MODEL_SETS[found["MODELS"]]
    if len(order) != len(set(order)) or set(order) != set(tags):
        raise SystemExit(f"{path}: QUEUE_ORDER must list exactly the models of MODELS = {found['MODELS']} "
                         f"({', '.join(tags)}), each once; got {order}")
    return Params(card_80gb=found["CARD_80GB"], models=found["MODELS"], items=int(found["ITEMS"]),
                  audit_feed=found["AUDIT_FEED"], budget_gpuh=budget, queue_order=order,
                  sha256=hashlib.sha256(text.encode()).hexdigest(), path=str(path))


def load(path: str | Path | None) -> Params:
    """Refuses (SystemExit) without a parsable addendum."""
    if path is None:
        raise SystemExit("no EXP1_parameters.md given: the scorer and the analysis refuse to start without the addendum")
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{p}: the addendum EXP1_parameters.md does not exist; refusing to start")
    return parse_text(p.read_text(), str(p))


# ----------------------------------------------------------------------------- model status


def status_path(root: Path, model: str) -> Path:
    return Path(root) / "status" / f"{model}.json"


def _status_record(root: Path, model: str) -> dict | None:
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
    if model not in params.model_tags:
        raise SystemExit(f"{model} is not in MODELS = {params.models}")
    if reason == "access" and not detail:
        raise SystemExit("reason access needs --detail naming the calendar or authorization limit and its date")
    old = _status_record(root, model)
    if old is not None and is_refused(old["status"]):
        raise SystemExit(f"{model}: status is {old['status']!r}; a refused marker is never overwritten")
    rec = {"model": model, "status": f"not run ({reason})", "params_sha256": params.sha256}
    if detail:
        rec["detail"] = detail
    return _write_status(root, model, rec)


def mark_refused(root: Path, model: str, check: str, detail, params: Params) -> Path:
    """Implementation clarification 17 (review B1): a model stopped by a refusing check is settled as
    'not assessable (refused: <check>)', F in every family."""
    if check not in REFUSED_CHECKS:
        raise SystemExit(f"check must be one of {REFUSED_CHECKS}")
    if model not in params.model_tags:
        raise SystemExit(f"{model} is not in MODELS = {params.models}")
    old = _status_record(root, model)
    if old is not None and is_refused(old["status"]):
        return status_path(root, model)
    return _write_status(root, model, {"model": model, "status": f"{REFUSED_PREFIX}{check})", "check": check,
                                       "detail": detail, "params_sha256": params.sha256})


def model_status(root: Path, model: str, params: Params, complete: bool) -> str:
    """In this order: 'not run (hardware)'; 'not assessable (refused: <check>)'; 'complete'; 'not run (budget)' or
    'not run (access)'; 'incomplete'. A budget- or access-marked model whose scores are complete counts as complete (the
    markers are for models whose scores are not complete when the ceiling or the access limit is reached)."""
    if model in params.not_run_hardware():
        return "not run (hardware)"
    rec = _status_record(root, model)
    if rec is not None and is_refused(rec["status"]):
        return rec["status"]
    if complete:
        return "complete"
    if rec is not None:
        return rec["status"]
    return "incomplete"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.lsq.params")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--params", required=True)
    m = sub.add_parser("mark-not-run")
    m.add_argument("--params", required=True)
    m.add_argument("--root", required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--reason", required=True)
    m.add_argument("--detail", default=None, help="JSON object (projection, remainder, used, time)")
    a = ap.parse_args(argv)
    p = load(a.params)
    if a.cmd == "check":
        print(json.dumps(p.record(), indent=1))
    else:
        print(mark_not_run(Path(a.root), a.model, a.reason, p, json.loads(a.detail) if a.detail else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
