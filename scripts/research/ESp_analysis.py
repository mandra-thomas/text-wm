"""ESp analysis job (notes/research/ESp_design.md, sections 8 to 12). CPU, about a minute.

    python scripts/research/ESp_analysis.py ROOT
reads ROOT/probes/{probes.jsonl, refs.json} and ROOT/scores/<platform>/..., writes ROOT/analysis/ESp_metrics.json,
ESp_report.md and SHA256SUMS. A platform without scores is reported as "not computed".
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.esp import study as S  # noqa: E402


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if not isinstance(v, np.ndarray) or v.ndim <= 1}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    return x


def analyze(root: Path, commit: str | None = None) -> dict:
    """commit: read only models finished at this commit (the analysis checkout's, in the job)."""
    probes = [json.loads(line) for line in open(root / "probes" / "probes.jsonl")]
    refs = json.loads((root / "probes" / "refs.json").read_text())
    qwen = S.load_platform(root, "qwen", probes, commit)
    o7, o1 = S.load_platform(root, "olmo7", probes, commit), S.load_platform(root, "olmo1", probes, commit)
    m = {"commit": commit, "dr3": S.dr3_analysis(qwen, probes, refs) if qwen else None,
         "olmo": S.olmo_block(o7, o1, probes, refs) if (o7 or o1) else None}
    if m["dr3"]:
        m["dr3"].pop("arms_raw", None)
        for k in ("block_I",):
            for v in m["dr3"][k].values():
                v["context"] = {kk: vv for kk, vv in v["context"].items()}
    return m


if __name__ == "__main__":
    import subprocess
    root = Path(sys.argv[1])
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    m = clean(analyze(root, commit))
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ESp_metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    (out / "ESp_report.md").write_text(S.report(m))
    with open(out / "SHA256SUMS", "w") as f:
        for name in ("ESp_metrics.json", "ESp_report.md"):
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print((out / "ESp_report.md").read_text()[:3000])
