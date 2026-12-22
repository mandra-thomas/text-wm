"""Pre-flight check of an LM run list, without torch (review M5): every probe file exists with the SHA-256 the list
states, every plan episode file exists, and every re-scored adapter exists.  Exit 1 with the problems listed.

    python -m wf.research.lm.preflight --runs LIST.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def problems(specs: list) -> list:
    bad, shas = [], {}
    for s in specs:
        p = s.get("probes")
        if not p or not Path(p).is_file():
            bad.append(f"{s['id']}: probe file {p!r} missing")
        else:
            if p not in shas:
                shas[p] = sha256(p)
            if shas[p] != s.get("probes_sha"):
                bad.append(f"{s['id']}: probe file {p} has SHA-256 {shas[p][:12]}..., list states {str(s.get('probes_sha'))[:12]}...")
        if s.get("plan") and not Path(s["plan"]).is_file():
            bad.append(f"{s['id']}: plan file {s['plan']} missing")
        if s.get("rescore"):
            d = Path(s["rescore"])
            if not ((d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file()):
                bad.append(f"{s['id']}: rescore adapter {d} missing")
    return bad


def check_file(path) -> list:
    return problems([json.loads(l) for l in open(path) if l.strip()])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args(argv)
    bad = check_file(a.runs)
    for b in bad:
        print("PREFLIGHT", b, flush=True)
    print(f"preflight {a.runs}: {'FAIL' if bad else 'ok'} ({len(bad)} problems)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
