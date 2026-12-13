"""Fixed code: analysis with a commit reads only that commit's models; ERROR.json models; repro rule counts."""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, "tests/research")
import test_ESp as T
from wf.research.esp import probes as PB, config as C, study as S
probes = PB.build(); tmp = Path(tempfile.mkdtemp()); mroot = T._fake_world(tmp, probes)
mk = lambda commit, **k: T.FakeScorer("olmo7", "base", tmp / "probes.jsonl", tmp / "out", end_epoch=1e12, manifest_root=mroot,
                         manifest=tmp / "manifest", source_probes=tmp / "src_probes.jsonl", commit=commit, **k)
mk("devcommit", limit=2).run()
r = mk("frozen").run(); print("frozen run:", r)
for c in ("frozen", "devcommit", None):
    recs = S.load_platform(tmp / "out", "olmo7", probes, c)
    print("commit", c, "statuses", S.status_counts(recs), "rule", S.repro_rule(recs)[0])
