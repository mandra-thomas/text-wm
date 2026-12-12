"""W8c pre-freeze CPU pipeline check: retrain two of DR's scratch-platform runs with save_model true and compare their
probe scores with DR's stored ones (reproducibility of the DR models the bridge will use). No planner is run."""
import sys
from wf.research.w8c import sym as S
R = '/storage/ice1/2/1/gmat3/research/DR/w6/runs/n20000_s2000_lr0.001_w6pre'
for arm, seed in (('rp1', 0), ('rm1', 7)):
    print(S.retrain_one(f'{R}/{arm}/seed{seed}', f'{sys.argv[1]}/dr/{arm}/seed{seed}', '/storage/ice1/2/1/gmat3/research/DR/probes/probes.jsonl'), flush=True)
