"""QFL qualification and outcome calibration for a model without B1 thresholds (every model except Qwen3.5-9B; §6).

Ordered and sealed: (1) blind outcome scores on the `qual` partition of depdag_v1; (2) G1 from those scores only
(frozen `gate_outcome`); only if G1 passes, (3) blind scores on the `confirmatory` partition and (4) the three other
lines on all states; then (5) the outcome threshold file with the clarification-6 refusal. All scoring is the frozen
`python -m wf.research.ds_pa.score_outcome`, called in this process through a thin wrapper that (a) refuses unless the
observed GPU equals `card_choice.json`, (b) asserts the prefix cache is off before every scoring call and (c) adds
the GPU name, host and Slurm job id to every score row (clarification 3). No frozen file is edited.

    python -m wf.research.qfl.qual --base B --model M [--stop-epoch E] [--mock]

Exit codes as `run.py` (0 done or the model stopped with a status marker, 3 clean stop, 4 calibration incomplete or
non-finite threshold, 5 G0, 6 device, 7 prefix cache, 2 other refusal).
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time as _time
from pathlib import Path

from wf.research.ds.models import DSRModel
from wf.research.qfl import calib
from wf.research.qfl.loop import PrefixCacheEnabled, assert_prefix_cache_off
from wf.research.qfl.run import (
    EXIT_CALIB,
    EXIT_DONE,
    EXIT_G0,
    EXIT_PCACHE,
    EXIT_REFUSED,
    EXIT_STOP,
    QWEN_THRESHOLD_SOURCE,
    ROOT,
    Refused,
    check_device,
    host,
    job_id,
    status_path,
    threshold_file,
    write_status,
)

FAR_FUTURE = 4.0e9   # stop time handed to the frozen scorer when none is given; a signal moves it to "now"
STOPPED_TIME = FAR_FUTURE + 1.0   # later than any stop epoch the scorer is given (a job's own, or FAR_FUTURE)
STEPS = (("qual", "blind"), ("confirmatory", "blind"), ("all", "aware,neutral,swapped"))


class _StopClock:
    """Stand-in for the frozen scorer's `time` module: after a signal, `time()` is past any stop time, so the frozen
    loop stops cleanly between states (its exit 3). The value stays finite: the frozen scorer writes
    `int(time.time())` into the done marker of the state it is finishing."""

    def __init__(self, real):
        self._real = real
        self.stopped = False

    def time(self):
        return STOPPED_TIME if self.stopped else self._real.time()

    def __getattr__(self, name):
        return getattr(self._real, name)


def _install_wrappers(device: str):
    """Patch the frozen scorer in this process only; returns an undo function."""
    from wf.research.ds_pa import score as yn  # noqa: PLC0415

    orig_append, orig_score, orig_time = yn._append_jsonl, DSRModel.score_group, yn.time
    ident = {"gpu": device, "host": host(), "slurm_job_id": job_id()}

    def append(path, rows):
        if Path(path).name.startswith("scores_"):
            rows = [{**r, **ident} for r in rows]
        return orig_append(path, rows)

    def score_group(self, messages_list, meta_list=None):
        assert_prefix_cache_off(self)
        return orig_score(self, messages_list, meta_list)

    clock = _StopClock(orig_time)
    yn._append_jsonl, DSRModel.score_group, yn.time = append, score_group, clock

    def undo():
        yn._append_jsonl, DSRModel.score_group, yn.time = orig_append, orig_score, orig_time

    return clock, undo


def _score(model: str, items: str, out: Path, partition: str, conds: str, stop_epoch: float, mock: bool) -> int:
    from wf.research.ds_pa import score_outcome  # noqa: PLC0415
    from wf.research.ds_pa import score as yn  # noqa: PLC0415

    argv = ["--model", model, "--items", items, "--out", str(out), "--partition", partition, "--conds", conds,
            "--stop-epoch", str(stop_epoch or FAR_FUTURE)] + (["--mock"] if mock else [])
    expand0, g0_0 = yn.expand_state_queries, DSRModel.g0_check
    try:
        return int(score_outcome.main(argv))
    finally:   # score_outcome.main patches these module attributes; restore so the next step patches afresh
        yn.expand_state_queries, DSRModel.g0_check = expand0, g0_0


def _n_score_rows(out: Path) -> int:
    n = 0
    for f in out.glob("scores_*.jsonl"):
        with open(f, "rb") as fh:
            n += sum(1 for _ in fh)
    return n


def run(a) -> int:
    base, model = Path(a.base), a.model
    if model == QWEN_THRESHOLD_SOURCE:
        raise Refused(EXIT_REFUSED, "Qwen3.5-9B keeps B1's thresholds; it has no QFL qualification phase")
    if status_path(base, model).exists():
        print(f"[qfl.qual] {model}: status marker present; nothing to do", flush=True)
        return EXIT_DONE
    thr = threshold_file(base, model)
    if thr.exists():
        print(f"[qfl.qual] {model}: threshold file present; qualification finished", flush=True)
        return EXIT_DONE
    device = check_device(base, model, a.mock)
    qd = base / "qfl_qual" / model
    qd.mkdir(parents=True, exist_ok=True)
    clock, undo = _install_wrappers(device)

    def on_signal(signum, _frame):
        clock.stopped = True
        print(f"[qfl.qual] signal {signal.Signals(signum).name}: stopping between states", flush=True)

    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, on_signal)
    try:
        for i, (part, conds) in enumerate(STEPS):
            if i == 1:   # G1 from the qualification partition's blind scores only, before any other score
                gp = qd / "gate.json"
                if not gp.exists():
                    from wf.research.ds_pa import gate_outcome  # noqa: PLC0415

                    rc = gate_outcome.main(["--items", a.items, "--scores", str(qd), "--model", model,
                                            "--out", str(gp)])
                    if rc != 0 or not gp.exists():
                        raise Refused(EXIT_REFUSED, f"gate_outcome exited {rc}")
                if json.loads(gp.read_text(encoding="utf-8")).get("pass") is not True:
                    write_status(base, model, "not assessable (G1 outcome failed)", {"gate": "qfl_qual/gate.json"})
                    print(f"[qfl.qual] {model}: G1 outcome failed; the model stops", flush=True)
                    return EXIT_DONE
            if clock.stopped or (a.stop_epoch and _time.time() >= a.stop_epoch):
                return EXIT_STOP
            n0 = _n_score_rows(qd)
            try:
                rc = _score(model, a.items, qd, part, conds, a.stop_epoch, a.mock)
            except SystemExit as exc:   # the frozen outcome G0 and template checks refuse with SystemExit(<message>)
                if not isinstance(exc.code, str):
                    raise
                if _n_score_rows(qd) == n0:   # before this call's first score row: G0 or the prompt template
                    write_status(base, model, "not assessable (G0 failed)",
                                 {"phase": "qual", "step": part, "error": exc.code[:500]})
                    print(f"[qfl.qual] {model}: G0 failed in step {part}: {exc.code}", flush=True)
                    return EXIT_G0
                raise Refused(EXIT_REFUSED, f"frozen scorer refused in step {part}/{conds}: {exc.code}")
            if rc == 3:
                return EXIT_STOP
            if rc == 5:
                write_status(base, model, "not assessable (G0 failed)", {"phase": "qual", "step": part})
                return EXIT_G0
            if rc != 0:
                raise Refused(EXIT_REFUSED, f"frozen scorer exited {rc} in step {part}/{conds}")
    finally:
        undo()
    rec = calib.threshold_record(model, "out", Path(a.items), [qd], base)
    nan = {ln: v["n_nan"] for ln, v in calib.lines_of(rec).items()}
    if any(nan.values()):   # clarification 6: no threshold from the remaining scores, nothing imputed
        write_status(base, model, "not assessable (calibration incomplete)", {"n_nan": nan})
        print(f"[qfl.qual] {model}: calibration incomplete {nan}; no threshold file", flush=True)
        return EXIT_CALIB
    sha = calib.write_threshold_file(thr, rec)
    print(f"[qfl.qual] {model}: thresholds {sha}", flush=True)
    if not calib.all_finite(rec):
        write_status(base, model, "not assessable (G4: non-finite threshold)", {"lines": calib.lines_of(rec)})
        return EXIT_CALIB
    return EXIT_DONE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QFL qualification phase (frozen outcome scorer, G1, thresholds)")
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", default=str(ROOT / calib.ITEMS_DEFAULT))
    ap.add_argument("--stop-epoch", type=float, default=0.0)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except Refused as exc:
        print(f"[qfl.qual] REFUSED ({exc.code}): {exc}", file=sys.stderr, flush=True)
        return exc.code
    except PrefixCacheEnabled as exc:
        print(f"[qfl.qual] REFUSED (prefix cache): {exc}", file=sys.stderr, flush=True)
        return EXIT_PCACHE


if __name__ == "__main__":
    raise SystemExit(main())
