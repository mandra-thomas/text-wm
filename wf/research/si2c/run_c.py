"""Train and score one SI2c model: SI2's runner (`wf.research.si2.run2`, frozen) at a support level.

    python -m wf.research.si2c.run_c --level L1 --out DIR [SI2 runner arguments, arm N]

The level's logging constants are set before SI2's runner builds the training and validation data, and recorded in
DIR/level.json; a folder made at another level is refused (resume safety). Only the natural arm is trained.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wf.research.si2c import levels as LV


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--level" not in argv or "--out" not in argv:
        sys.exit("--level and --out are required")
    i = argv.index("--level")
    level = argv[i + 1]
    del argv[i:i + 2]
    if level not in LV.LEVELS:
        sys.exit(f"unknown level {level}")
    if "--arm" in argv and argv[argv.index("--arm") + 1] != "N":
        sys.exit("SI2c trains the natural arm only")
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    rec = {"level": level, **LV.set_level(level)}
    f = out / "level.json"
    if f.exists() and json.load(open(f)) != rec:
        sys.exit(f"{out} was made at another level: refused")
    f.write_text(json.dumps(rec))
    from wf.research.si2 import run2
    run2.main(argv + (["--arm", "N"] if "--arm" not in argv else []))


if __name__ == "__main__":
    main()
