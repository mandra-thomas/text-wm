"""Exposure, decision types and coupling from the archived per-state ALFWorld records (CPU, read-only; about 2 min).

  PYTHONPATH=. python scripts/research/natcons_archive_exposure.py [ARCHIVE_ROOT]

Writes notes/research/natcons_archive_exposure.json (definitions in wf/research/natcons/archive.py). The archive is
never modified; every input file's SHA-256 is recorded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from wf.research.natcons import archive as A


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else A.ARCHIVE_DEFAULT
    out = A.report(root)
    p = Path("notes/research/natcons_archive_exposure.json")
    p.write_text(json.dumps(out, indent=1, default=str))
    print(p)


if __name__ == "__main__":
    main()
