"""W2 gates ($W2_OUT/gates/*.json; each file has exactly one writer). Design: notes/research/W2_format_acq_design.md §8.

  data_gate.json    scripts/research/W2_check.py (CPU)
  smoke_gate.json   scripts/research/W2_smoke_readout.py (stage 0 job): engineering checks; carries the run plan
  hp_gate.json      `python -m wf.research.w2.gates hp` (stage 0 job, after the sweep)
  expand_gate.json  `python -m wf.research.w2.gates expand` (first step of the E1 job): validity of the screening

    python -m wf.research.w2.gates require data smoke hp     # exit 0 only if every named gate passed
    python -m wf.research.w2.gates allowed olmo2-1b:N:3      # exit 0 if the smoke plan allows this run
"""
from __future__ import annotations

import json
import sys
import time

from wf.research.w2 import config as K


def path(name: str):
    return K.W2_OUT / "gates" / f"{name}_gate.json"


def read(name: str) -> dict | None:
    p = path(name)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return {"pass": False, "error": "unreadable gate file"}


def write(name: str, obj: dict) -> None:
    p = path(name)
    if p.exists():
        raise SystemExit(f"{p} exists; a gate is written once")
    p.parent.mkdir(parents=True, exist_ok=True)
    obj = {**obj, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.rename(p)
    print(json.dumps(obj, indent=1))


def hp() -> None:
    f = K.W2_OUT / "hp_1b.json"
    h = json.loads(f.read_text()) if f.exists() else None
    write("hp", {"pass": h is not None, "lr": h["lr"] if h else None})


def expand() -> None:
    """E1 (randomized, constant and object-free arms) is released when the 1B setting is valid: the natural arm
    competent (A's rule) in at least 3 screening seeds and the format-only control format-acquired in at least 3.
    The rule looks at no effect (design section 8)."""
    got = {}
    for arm in K.SCREEN_ARMS:
        for s in K.SEEDS_SCREEN:
            p = K.W2_OUT / "runs" / f"olmo2-1b_{arm}_s{s}" / "DONE.json"
            got[f"{arm}_s{s}"] = json.loads(p.read_text())["competence"] if p.exists() else None
    n_ok = sum(bool(v and v["pass"]) for k, v in got.items() if k.startswith("N_"))
    f_ok = sum(bool(v and v["median_mass"] >= 0.5) for k, v in got.items() if k.startswith("F_"))
    write("expand", {"pass": n_ok >= 3 and f_ok >= 3, "natural_competent_seeds": n_ok, "format_acquired_seeds": f_ok,
                     "rule": "natural arm competent in >= 3 seeds and format-only control format-acquired in >= 3",
                     "competence": got})


def main(argv: list[str]) -> int:
    cmd = argv[0]
    if cmd == "require":
        for n in argv[1:]:
            g = read(n)
            if not (g and g.get("pass") is True):
                print(f"gate {n}: {g}")
                return 1
        return 0
    if cmd == "allowed":
        g = read("smoke") or {}
        return 0 if argv[1] in (g.get("plan", {}).get("allowed") or []) else 1
    if cmd == "hp":
        hp()
        return 0
    if cmd == "expand":
        expand()
        return 0
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
