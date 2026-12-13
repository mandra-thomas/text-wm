"""GPU loop with the tests' fake scorer: cross-commit DONE reuse, error permanence, few repro probes, partial resume."""
import json, sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0, "tests/research")
import test_ESp as T
from wf.research.esp import probes as PB, config as C, score as SC, study as S
probes = PB.build()
tmp = Path(tempfile.mkdtemp())
mroot = T._fake_world(tmp, probes)
mk = lambda commit, out="out", **k: T.FakeScorer("olmo7", "base", tmp / "probes.jsonl", tmp / out, end_epoch=1e12, manifest_root=mroot,
                              manifest=tmp / "manifest", source_probes=tmp / "src_probes.jsonl", commit=commit, **k)
# (a) a dev commit scores two models; the frozen commit then runs
s1 = mk("devcommit", limit=2); s1.run()
s2 = mk("frozen"); s2.run()
print("(a) frozen run rescored", sorted({c[0] for c in s2.calls})[:3], "... models rescored:", len({c[0] for c in s2.calls}),
      "of", len(C.models("olmo7")))
recs = S.load_platform(tmp / "out", "olmo7", probes)
print("    analysis loads commits:", sorted({r["done"]["commit"] for r in recs.values()}))
# (b) an error is permanent on a continuation
s3 = mk("c1", out="out3", fail_keys={C.models("olmo7")[0]["key"].replace("/", "_")}); s3.run()
s4 = mk("c1", out="out3"); s4.run()
print("(b) continuation retried errored model:", any(c[0] == C.models("olmo7")[0]["key"].replace("/", "_") for c in s4.calls),
      "status:", json.loads((tmp / "out3/scores/olmo7" / C.models("olmo7")[0]["key"] / "DONE").read_text())["status"])
# (c) only 5 of the stored probes are in the source file -> the check still passes on 5
src = [json.loads(l) for l in open(tmp / "src_probes.jsonl")]
with open(tmp / "src5.jsonl", "w") as f:
    for r in src[:5]: f.write(json.dumps(r) + "\n")
s5 = T.FakeScorer("olmo7", "base", tmp / "probes.jsonl", tmp / "out5", end_epoch=1e12, manifest_root=mroot, manifest=tmp / "manifest",
                  source_probes=tmp / "src5.jsonl", commit="c1", limit=1)
s5.run()
chk = json.loads((tmp / "out5/scores/olmo7" / C.models("olmo7")[0]["key"] / "check.json").read_text())
print("(c) n_probes", chk["n_probes"], "pass", chk["pass"])
# (d) partial resume at the same commit: truncate scores.jsonl mid-line, remove DONE
k = C.models("olmo7")[0]["key"]; d = tmp / "out3/scores/olmo7" / C.models("olmo7")[1]["key"]
raw = (d / "scores.jsonl").read_bytes(); (d / "scores.jsonl").write_bytes(raw[: len(raw) // 2]); (d / "DONE").unlink()
s6 = mk("c1", out="out3")
try:
    s6.run(); print("(d) after torn file:", json.loads((d / "DONE").read_text())["status"])
except Exception as e:
    print("(d) exception", e)
print("    rows", sum(1 for _ in open(d / "scores.jsonl")))
shutil.rmtree(tmp)
