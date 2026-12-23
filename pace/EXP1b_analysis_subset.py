"""EXP1b deviation D-A1 (2026-12-23, model-list input only): run the frozen analysis on named members of MODELS.

The frozen entry point `wf.research.lsqb.analysis` analyses every model of MODELS and refuses while any model that the
run-condition record marks "run" is incomplete and has no status marker. Gemma-4-31B-it is marked "run (EXP1 yes/no
status absent)" by that record but is held until its EXP1 addendum (deviation D-R1), and will be scored under its own
run-condition record in a separate root. Deviation D-A1 analyses the two finished Qwen models now, as EXP1 did for its
finished models (EXP1 deviation D4). This script changes one input and nothing else: the model list. It loads the
addendum with the frozen loader (same parsing, same SHA-256), replaces the list of models to analyse by the named
members of MODELS (in MODELS order), and calls the unchanged `wf.research.lsqb.analysis.main` with the remaining
arguments. Every other check of the frozen analysis runs as frozen: gates written under this addendum's and this
record's SHA-256, practice and evaluation files equal to their hashes, the one-backend check, status markers, refusal of
an incomplete named model, and the run-once refusal. Per-model output does not depend on which other models are
analysed (the D-A1 test); nothing is pooled across models. Summary sentences count only the analysed models, and "the
models" stays unavailable (the frozen rule needs all three).

    python pace/EXP1b_analysis_subset.py --models qwen3-8b,qwen3.5-9b --record OUT/run_record.json \
        --root RUN/scores --params EXP1b_parameters.md --run-condition RECORD.json --exp1-metrics EXP1.json --out OUT

The run record (refused if it exists) lists the models analysed, the models of MODELS left out, the SHA-256 of this
script and of every `wf` module loaded, the git commit and tags of the checkout, and the Python, numpy and scipy
versions; a later addendum run must show the same module hashes.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

from wf.research.lsqb import analysis as AN
from wf.research.lsqb import params as PB


@dataclasses.dataclass(frozen=True)
class SubsetParams(PB.Params):
    """The frozen addendum's values, with the analysed model list restricted to named members of MODELS."""
    analysed: tuple[str, ...] = ()
    not_in_this_run: tuple[str, ...] = ()

    @property
    def model_tags(self) -> tuple[str, ...]:
        return self.analysed

    def record(self) -> dict:
        d = super().record()
        d["analysed"] = list(self.analysed)
        d["not_in_this_run"] = list(self.not_in_this_run)
        d["deviation"] = "D-A1: model-list input only (pace/EXP1b_analysis_subset.py)"
        return d


def subset_params(p: PB.Params, names: list[str]) -> SubsetParams:
    if not names or len(set(names)) != len(names):
        raise SystemExit(f"--models must name at least one model, each once; got {names}")
    unknown = [m for m in names if m not in PB.MODELS]
    if unknown:
        raise SystemExit(f"{unknown} not in MODELS ({', '.join(PB.MODELS)})")
    analysed = tuple(m for m in PB.MODELS if m in names)
    rest = tuple(m for m in PB.MODELS if m not in names)
    base = {f.name: getattr(p, f.name) for f in dataclasses.fields(PB.Params)}
    return SubsetParams(**base, analysed=analysed, not_in_this_run=rest)


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_hashes() -> dict[str, str]:
    out = {"pace/EXP1b_analysis_subset.py": _sha(__file__)}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if (name == "wf" or name.startswith("wf.")) and f:
            out[name] = _sha(f)
    return out


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="EXP1b_analysis_subset", add_help=True)
    ap.add_argument("--models", required=True, help="comma-separated members of MODELS to analyse in this run")
    ap.add_argument("--record", required=True, help="run record JSON to write (refused if it exists)")
    a, rest = ap.parse_known_args(argv)
    rec_path = Path(a.record)
    if rec_path.exists():
        raise SystemExit(f"{rec_path.name} exists: refusing to overwrite a run record")
    names = [x.strip() for x in a.models.split(",") if x.strip()]
    frozen_load = PB.load

    def load(path):
        return subset_params(frozen_load(path), names)

    AN.PB.load = load  # the only change: the model list handed to the unchanged entry point
    try:
        rc = AN.main(rest)
    finally:
        AN.PB.load = frozen_load
    import numpy
    import scipy
    rec = {"deviation": "D-A1", "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
           "argv_models": names, "exit": rc,
           "commit": _git("rev-parse", "HEAD"), "tags_at_head": _git("tag", "--points-at", "HEAD").split(),
           "clean": _git("status", "--porcelain", "--untracked-files=no") == "",
           "python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
           "module_sha256": module_hashes()}
    out = Path(rest[rest.index("--out") + 1]) if "--out" in rest else None
    if out is not None and (out / "metrics.json").exists():
        m = json.loads((out / "metrics.json").read_text())
        rec["analysed"] = m["params"].get("analysed")
        rec["not_in_this_run"] = m["params"].get("not_in_this_run")
        rec["params_sha256"] = m["params_sha256"]
        rec["outputs_sha256"] = {n: _sha(out / n) for n in ("metrics.json", "report.md", "SHA256SUMS")}
    rec_path.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
