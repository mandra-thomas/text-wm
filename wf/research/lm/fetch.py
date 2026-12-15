"""Download one pinned base model to node-local disk and check every weight shard's SHA-256 (FAM's frozen fetch code,
wf.research.fam.fetch, with the model as a parameter).

    python -m wf.research.lm.fetch --model qwen3-8b --dest /tmp/lm_<job>/hub
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from wf.research.fam import fetch as F

MODELS = json.load(open(Path(__file__).with_name("models.json")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit("HF_HUB_OFFLINE=1 in the fetch process")
    rec = F.fetch(Path(a.dest), MODELS[a.model])
    print(f"[fetch] {a.model}: {len(rec['shards'])} shard(s) in {rec['download_s']} s; SHA-256 verified", flush=True)
    print(rec["snapshot"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
