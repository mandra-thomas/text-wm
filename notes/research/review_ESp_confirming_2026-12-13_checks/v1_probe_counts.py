"""V1: probe file v2 structure: cells, distinct histories per cell, determined flags, settle types."""
import json, collections
from wf.research.esp import probes as P
rows = P.build()
print("n probes", len(rows))
c = collections.defaultdict(set); det = collections.defaultdict(collections.Counter)
for r in rows:
    c[r["cell"]].add(json.dumps(r["hist"])); det[r["cell"]][(r["determined"], r["settle_type"])] += 1
for k in P.CELLS: print(k, len(c[k]), dict(det[k]))
print("distinct (history, queried object) pairs, i.e. distinct prompts:")
c2 = collections.defaultdict(set)
for r in rows: c2[r["cell"]].add((json.dumps(r["hist"]), r["obj"], r["box"]))
print({k: len(v) for k, v in c2.items()})
