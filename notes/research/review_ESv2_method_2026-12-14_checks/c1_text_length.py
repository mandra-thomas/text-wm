"""Compare rendered text length (characters, whitespace tokens) of ES-v2 episodes vs DR3 (r0) episodes."""
import sys, numpy as np
sys.path.insert(0, "/home/user/text-wm")
from wf.research.esv2 import data as D, world as W
from wf.research.dr import family as F
from wf.research.house import data as BD, world as HW
n = 2000
sd = W.seed_design(1500)
es = [D.render(e["task"], e["steps"], sd)[0] for e in D.episodes("coupled", n, 1500, sd)]
dr = [BD.render(HW.task_text(t), s)[0] for t, s, _ in F.episodes("r0", n, 1300)]
for name, xs in (("ESv2", es), ("DR3 r0", dr)):
    c = np.array([len(x) for x in xs]); w = np.array([len(x.split()) for x in xs])
    print(f"{name:8s} chars mean {c.mean():.1f} max {c.max()}  words mean {w.mean():.1f} max {w.max()}")
print("example ESv2:\n" + es[0]); print("example DR3:\n" + dr[0])
try:
    from transformers import AutoTokenizer
    print("tokenizer available")
except Exception as e:
    print("no tokenizer:", type(e).__name__)
