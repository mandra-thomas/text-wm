import sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]   # repository root
import numpy as np
sys.path.insert(0, str(ROOT))
from wf.research.si import world as W, items as I, toy as T
env = W.E1
for seed in (0, 1):
    eps = I.gen_episodes(env, "same", 0.2, 20000, seed)
    rows = T.take_rows(env, eps)
    types = collections.Counter(W.settle_type(r[5]) for r in rows)
    print("seed", seed, "take rows", len(rows), "types", dict(types))
    # locked/checked type by template x aligned
    cell = collections.Counter()
    for (ei, si, h, obj, out, f) in rows:
        t = W.settle_type(f)
        if t in ("locked", "checked_success", "inferred_locked", "inferred_success"):
            ln = eps[ei].line
            al = "al" if ln.goal == obj else ("ot" if ln.goal is not None else "ne")
            cell[(t, ln.template, al)] += 1
    print(" lock-family cells", sorted(cell.items()))
    # NSEL overlap: replicate toy's NSEL selection rule
    rng = np.random.default_rng([seed, 31, sum(map(ord, "NSEL"))])
    by_ep = collections.defaultdict(list)
    for k, r in enumerate(rows): by_ep[r[0]].append(k)
    sel = set(k for k, r in enumerate(rows) if W.settle_family(r[5]) in T.AUG_ALL)
    for dose in (1.0, 0.5, 0.25):
        target = set()
        for ei, ks in by_ep.items():
            n_sel = sum(1 for k in ks if k in sel)
            n_pick = int(np.floor(n_sel * dose + rng.random()))
            if n_pick:
                target.update(rng.choice(ks, size=min(n_pick, len(ks)), replace=False).tolist())
        ov = len(target & sel) / max(len(target), 1)
        print(f" NSEL dose {dose}: touched {len(target)}, share settled {ov:.3f}, base settled share of takes {len(sel)/len(rows):.3f}, settled share of takes in touched episodes {sum(1 for ei,ks in by_ep.items() if any(k in sel for k in ks) for k in ks if k in sel)/sum(len(ks) for ei,ks in by_ep.items() if any(k in sel for k in ks)):.3f}")
    # step position of SEL vs NSEL copies
    pos_sel = np.mean([rows[k][1] for k in sel])
    pos_all = np.mean([r[1] for r in rows])
    print(f" mean step index: settled takes {pos_sel:.2f}, all takes {pos_all:.2f}")
