"""RO preflight for a main run (RO-D5, review of the deviations, B1): the design's mandatory pre-main steps, enforced.

A main run may start only if
  1. the checkout is exactly at a `research-RO-design-frozen-*` tag with a clean tree (untracked files included);
  2. the given smoke gate passed and records one code commit for every model it covers;
  3. that commit is an ancestor of the frozen commit and everything changed since then lies under `notes/` (the
     smoke record, the labels and the freeze are documentation; any code change needs a new smoke);
  4. the smoke's parser certification (`<gate folder>/cert/cert.json`) passed.
A clone used for a main run must therefore hold the history back to the smoke commit (no `--depth 1`).

    python -m wf.research.ro.preflight --gate RUNS/smoke/<tag>/smoke_gate.json [--cert PATH]
Exit 0 and a one-line "preflight ok" when every condition holds; otherwise SystemExit with the failed condition.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def check(gate_path: str, cert_path: str | None = None, frozen_only: bool = True, plan: str | None = None) -> dict:
    g = json.loads(Path(gate_path).read_text())
    if g.get("pass") is not True:
        raise SystemExit(f"{gate_path}: the smoke gate did not pass: refused")
    if any((v or {}).get("synthetic") for v in (g.get("per_model") or {}).values()):
        raise SystemExit(f"{gate_path}: a synthetic (mock) smoke cannot open a main run: refused")
    if plan is not None:
        from wf.research.ro import config as C

        missing = [m for m in C.PLANS[plan]["models"] if m not in (g.get("models") or [])]
        if missing:
            raise SystemExit(f"{gate_path}: the smoke did not cover {missing} of plan {plan}: refused")
    commit = g.get("commit")
    if not commit or g.get("commits_differ"):
        raise SystemExit(f"{gate_path}: the gate does not record one code commit: refused")
    tag = _git("describe", "--exact-match", "--tags", "HEAD").stdout.strip()
    pat = "research-RO-design-frozen-" if frozen_only else "research-RO-"
    if not tag.startswith(pat):
        raise SystemExit(f"HEAD is not at a {pat}* tag (found {tag or 'none'}): refused")
    if _git("status", "--porcelain").stdout.strip():
        raise SystemExit("dirty checkout (untracked files included): refused")
    head = _git("rev-parse", "HEAD").stdout.strip()
    if _git("merge-base", "--is-ancestor", commit, head).returncode != 0:
        raise SystemExit(f"smoke commit {commit[:12]} is not an ancestor of HEAD {head[:12]} (or is missing from a "
                         f"shallow clone): refused")
    changed = [f for f in _git("diff", "--no-renames", "--name-only", commit, head).stdout.split() if f]
    code = [f for f in changed if not f.startswith("notes/")]
    if code:
        raise SystemExit(f"files outside notes/ changed since the smoke commit ({code[:5]}): a new smoke is needed")
    cp = Path(cert_path) if cert_path else Path(gate_path).parent / "cert" / "cert.json"
    if not cp.exists() or json.loads(cp.read_text()).get("pass") is not True:
        raise SystemExit(f"{cp}: the smoke's parser certification is missing or did not pass: refused")
    return {"tag": tag, "head": head, "smoke_commit": commit, "changed_since_smoke": changed, "cert": str(cp)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.preflight")
    ap.add_argument("--gate", required=True)
    ap.add_argument("--cert", default=None)
    ap.add_argument("--plan", default=None, help="also require the gate to cover this plan's models")
    a = ap.parse_args(argv)
    r = check(a.gate, a.cert, plan=a.plan)
    print("preflight ok", json.dumps(r, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
