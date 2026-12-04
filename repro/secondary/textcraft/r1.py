"""TextCraft round 1: rerun wf.textcraft.analysis.run_textcraft_analysis (this repository's wf/, identical for this
analysis to commit 5a3702a, where the analysis ran) on data/r1_*.jsonl.gz and compare its metrics with
notes/textcraft_metrics.json.

    python repro/secondary/textcraft/r1.py        (from the repository's top level)

Only the file and run-folder plumbing of the analysis module is replaced (module attributes looked up at call time):
the shard folders, item and prompt-example loading, item hashes (stored per item; computed at extract time by
wf.textcraft.score.item_hash under the verified prompt context) and the writers; `shows_inventory`, which reads the history
text, returns the stored value. Everything else is the study's own code.
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import _compare  # noqa: E402
from wf.textcraft import analysis as A  # noqa: E402


def load(name: str) -> list[dict]:
    with gzip.open(HERE / "data" / name, "rt") as f:
        return [json.loads(x) for x in f]


def main() -> int:
    items = load("r1_items.jsonl.gz")
    scores = load("r1_scores.jsonl.gz")
    shards: dict[str, list[dict]] = defaultdict(list)
    for s in scores:
        run, shard = s.pop("run"), s.pop("shard")
        shards[f"{run}/{shard}"].append(s)
    folders = defaultdict(list)
    for key in shards:
        folders[key.split("/")[0]].append(Path(key))
    captured = {}
    tmp = Path(tempfile.mkdtemp())

    A.require_filed = lambda run_id: None
    # The analysis run found no shard of the two exploratory variant runs (its metrics.json records the problem below
    # for both), so the variants were not analysed; the same answer is given here and those leaves are not compared.
    A.complete_shards = lambda source: ((sorted(folders[source]), []) if source == "textcraft_score"
                                        else ([], ["shards missing or from different splits: []"]))
    A._init_run = lambda run_id, cfg, inputs=(): tmp
    A.verified_files = lambda cfg: (Path("items"), Path("fewshot"), Path("manifest"))
    A.load_items = lambda path: items
    A.fewshot_examples = lambda path=None: ("verified",)
    A.read_jsonl = lambda p: [dict(s) for s in shards[str(Path(p).parent)]]
    A.item_hash = lambda t, shots=None, system=None: t["item_hash"]
    A.shows_inventory = lambda t: t["shows_inventory"]
    A.write_json = lambda path, obj: captured.__setitem__("metrics", obj)
    A.write_status = lambda *a, **k: None
    A.write_run_report = lambda *a, **k: None

    cfg = {"manifest": "wf/textcraft/data/manifest.json", "models": ["qwen3-8b-fewshot", "llama3.1-8b-fewshot"],
           "run_id": "textcraft_analysis", "source": "textcraft_score",
           "variants": {"empty_start": "textcraft_score_empty_start",
                        "examples_on_goal": "textcraft_score_examples_on_goal"}}  # the run's config.json
    rc = A.run_textcraft_analysis(cfg)
    committed = json.loads((ROOT / "notes" / "textcraft_metrics.json").read_text())
    n, m, k, worst = _compare.compare_tol("r1", captured.get("metrics", {}), committed, tol=1e-9,
                                          skip_prefixes=("/exploratory_variants",))
    print(f"SUMMARY r1 {n} {m + k} {worst:.3g} ({m} exact, {k} within relative 1e-9; analysis return code {rc})")
    return 0 if n == m + k and rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
