"""X2N smoke readout and gate (notes/research/x2n_name_design.md, section 10): counts, finiteness, the yes/no
competence values, masses and timing only (no contrast is computed). Passes only if every listed model has, in every
naming condition, exactly the expected records (the first `limit` pairs: twin and mention-matched failure, x 6 yes/no
arms), all finite, with run records naming that condition's items and few-shot SHA-256s. Single writer of
gates/smoke_gate.json.

    python scripts/research/x2n_smoke_readout.py --root R --limit 10 --models a:b --gate G
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research import x1  # noqa: E402
from wf.research.x2n.analysis import competence, values  # noqa: E402
from wf.research.x2n.score import ARMS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--limit", type=int, default=10)
ap.add_argument("--models", required=True); ap.add_argument("--gate", required=True)
a = ap.parse_args()
R = Path(a.root)
models = [m for m in a.models.split(":") if m]
WALL_H = 4.0
shas, out, problems, proj = {}, {}, [], {}
# X2N-D1: the tag lookup (review M5) and the frozen.json check (review S6), which an earlier patch failed to insert
_git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
TAG = _git("describe", "--tags", "--match", "research-X2N-frozen-*", "--abbrev=0", "HEAD")
TAG_COMMIT = _git("rev-list", "-n", "1", TAG) if TAG else ""
if not TAG_COMMIT:
    problems.append("no X2N freeze tag at or below HEAD")
from wf.research.x2n.frozen import check_files  # noqa: E402
check_files(R / "items")
for n in "abcd":
    sha = (R / "items" / f"items_x2n_{n}.sha256").read_text().strip()
    fsha = (R / "items" / f"fewshot_x2n_{n}.sha256").read_text().strip()
    shas[n] = {"items": sha, "fewshot": fsha}
    allit = x1.load_items(str(R / "items" / f"items_x2n_{n}.jsonl"), sha)
    its = x1._limit(allit, a.limit)
    want = {(t["id"], arm) for t in its for arm in ARMS}
    for m in models:
        d = R / "smoke" / "chat" / n / m
        if not (d / "scores.jsonl").exists():
            problems.append(f"{n}/{m}: no scores"); continue
        rows = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
        meta = json.loads((d / "run_meta.json").read_text())
        have = [(r["transition_id"], r["condition"]) for r in rows]
        complete = sorted(have) == sorted(want)
        finite = all(math.isfinite(r["L"]) and math.isfinite(r["first_mass"]) for r in rows)
        c = competence(its, *values(rows))
        tim = [json.loads(x) for x in (d / "timing.jsonl").read_text().splitlines() if x.strip()] \
            if (d / "timing.jsonl").exists() else []
        ns = sum(t["n_scored"] for t in tim)
        per = sum(t["score_s"] for t in tim) / ns if ns else None
        load = max((t["load_and_checks_s"] for t in tim), default=0.0)
        n_full = len(allit) * len(ARMS)
        ph = (load + per * n_full) / 3600 if per is not None else None
        proj[m] = proj.get(m, 0.0) + (ph or 0.0)
        out.setdefault(m, {})[n] = {"n_records": len(rows), "n_expected": len(want), "complete": complete,
                                    "all_finite": finite, "items_sha256": meta["items_sha256"],
                                    "fewshot_sha256": meta["fewshot_sha256"], "commit": meta["commit"],
                                    "gpu": meta["gpu"], "competence_on_smoke_pairs": c, "s_per_record": per,
                                    "load_and_checks_s": load, "n_full_records": n_full, "projected_full_h": ph}
        if not (complete and finite and meta["items_sha256"] == sha and meta["fewshot_sha256"] == fsha):
            problems.append(f"{n}/{m}")
        if meta["commit"] != TAG_COMMIT:  # review X2N, M5
            problems.append(f"{n}/{m}: scored at {meta['commit'][:7]}, not the freeze tag's commit")
print(json.dumps(out, indent=1, default=float))
commit = _git("rev-parse", "HEAD")
gate = {"pass": not problems and all(m in out and len(out[m]) == 4 for m in models), "problems": problems,
        "sha256": shas, "limit": a.limit, "models": models, "commit": commit, "tag": TAG, "tag_commit": TAG_COMMIT, "projected_full_gpu_h_per_model": proj,
        "over_wall_time": [m for m, h in proj.items() if h > WALL_H], "readout": out}
tmp = Path(a.gate + ".tmp")
tmp.write_text(json.dumps(gate, indent=1, default=float) + "\n")
tmp.replace(a.gate)
print("gate pass:", gate["pass"], "projected GPU-h per model:", json.dumps(proj), "sum:", round(sum(proj.values()), 2))
