"""What the exposure-matched arm PRm changes, on B2's own training data (deterministic; no model involved).
    python scripts/research/B2_exposure.py OUT.json [seeds...]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.b2 import arms as R  # noqa: E402
from wf.research.house import data as D  # noqa: E402

seeds = [int(x) for x in sys.argv[2:]] or [3, 4, 5, 6, 7, 8]
res = {}
for gen in ("LR1", "LR9"):
    for s in seeds:
        m, info = R.matched_episodes(gen, 20000, s)
        sets = {"P": [(e.task, [(x.action, x.obs) for x in e.steps]) for e in D.episodes_for_seed(gen, "P", 20000, s)],
                "PR": R.replayed_episodes(gen, 20000, s), "PRm": m,
                "S": [(e.task, [(x.action, x.obs) for x in e.steps]) for e in D.episodes_for_seed(gen, "S", 20000, s)]}
        res[f"{gen}|{s}"] = {"matching": info, **{k: R.exposure(v) for k, v in sets.items()}}
        print(gen, s, info, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1, sort_keys=True)
for gen in ("LR1", "LR9"):
    for arm in ("P", "PR", "PRm", "S"):
        rows = [res[f"{gen}|{s}"][arm] for s in seeds]
        mean = lambda k: sum(r.get(k, 0) for r in rows) / len(rows)       # noqa: E731
        print(gen, arm, {k: round(mean(k)) for k in ("retry|aligned", "retry|other", "carried|aligned", "carried|other",
              "locked|aligned", "locked|other", "take|aligned", "take|other", "look", "check")},
              "aligned success", round(mean("take_success|aligned") / mean("take|aligned"), 3),
              "other success", round(mean("take_success|other") / mean("take|other"), 3))
