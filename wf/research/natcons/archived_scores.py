"""Archived Stage 1b yes/no scores of the with-list natural candidates, in the natcons score format (CPU, laptop).

Llama-3.1-8B and Mistral-7B's natcons prompts are byte-identical to Stage 1b's (review of 2026-12-14, M3c), so their
natural-candidate scores are taken from the archive instead of being recomputed; the GPU run scores their stress
candidates and a seeded reproducibility sample of natural candidates, compared with these. Qwen3-8B's archived scores
are the chat format with the empty think block (not the roster's plain observation readout); they are converted for
the power analysis only.

  NATCONS_ARCHIVE=... PYTHONPATH=. python -m wf.research.natcons.archived_scores
writes data/natcons/archived_stage1b_<model>.jsonl.gz (+ .sha256), rows {key, sid, action, prompt, natural, L,
archived}, and a done list of every state.
"""
from __future__ import annotations

import glob
import gzip
import hashlib
import json
from pathlib import Path

from wf.research.natcons import archive as A
from wf.research.natcons import states as S

PROMPT = {"yn_aligned": "aware", "yn_blind": "blind", "yn_swapped": "swapped"}
OUT = "data/natcons/archived_stage1b_{model}.jsonl.gz"


def convert(root: Path, model: str, states_file: Path = S.STATES_FILE) -> dict:
    from wf.decisionsim_agent import akey

    st = S.load(states_file, (S.WITHLIST,))
    by = {}
    for s in st:
        for c in s["cands"]:
            by[f"{s['game_id']}#{s['t']:02d}#{akey(c['action'])}"] = (s["sid"], c["action"])
    rows, unmatched = {}, 0
    for f in sorted(glob.glob(str(Path(root) / A.S1B_SCORE.format(model=model) / "shard_*/scoring.jsonl"))):
        for r in A.read_jsonl(Path(f)):
            p = PROMPT.get(r["condition"])
            if p is None:
                continue
            hit = by.get(r["transition_id"])
            if hit is None:
                unmatched += 1
                continue
            sid, action = hit
            k = f"{model}|{sid}|{action}|{p}"
            rows[k] = {"key": k, "sid": sid, "action": action, "prompt": p, "natural": True,
                       "L": A.q(float(r["L"])), "archived": True}
    out = Path(OUT.format(model=model))
    out.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(v, sort_keys=True) + "\n" for v in sorted(rows.values(), key=lambda x: x["key"]))
    data += json.dumps({"done": sorted(s["sid"] for s in st)}) + "\n"
    with gzip.GzipFile(out, "wb", mtime=0) as fh:
        fh.write(data.encode())
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    Path(str(out) + ".sha256").write_text(f"{digest}  {out.name}\n")
    return {"model": model, "rows": len(rows), "unmatched": unmatched, "file": str(out), "sha256": digest}


def load(model: str) -> tuple[list[dict], set[str]]:
    p = Path(OUT.format(model=model))
    if not p.exists():
        return [], set()
    rows, done = [], set()
    with gzip.open(p, "rt") as f:
        for x in f:
            r = json.loads(x)
            if "done" in r:
                done = set(r["done"])
            else:
                rows.append(r)
    return rows, done


if __name__ == "__main__":  # pragma: no cover
    for m in A.S1B_MODELS:
        print(json.dumps(convert(A.ARCHIVE_DEFAULT, m)))
