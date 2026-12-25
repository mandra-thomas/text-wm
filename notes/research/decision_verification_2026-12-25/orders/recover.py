"""Independently recover crossed and fallback bounds for the primary verifier."""
import csv
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'calibration_decisions_2026-12-25' / 'orders'))
from evaluate import load, project, order, key, physical, TAU, EnvState

def recover(sp, table, diagonal, prompt, cutoff, best):
    st = EnvState(sp, list(sp.initial_inv))
    pub = project(sp)
    split = None
    while not st.done:
        acts = order(pub, st.history, 'N')
        index = 0
        if len(acts) > 1:
            keys = [key(st.messages_for(a, prompt)) for a in acts]
            if any(k not in table for k in keys):
                short, long, _ = physical(st, pub, {})
                return (st.step_idx+short, st.step_idx+long, 0), split
            values = [table[k] for k in keys]
            default = max(range(len(acts)), key=values.__getitem__) if best else 0
            index = next((j for j,v in enumerate(values) if v > cutoff), default)
        action = acts[index]
        if best and split is None:
            original = diagonal['trace'][st.step_idx]
            if action != original['action']:
                assert original['fb'] and not original['ok']
                split = int(st.is_feasible(action))
        st.step(action)
    assert st.won
    return (st.step_idx, st.step_idx, 1), split

with (HERE/'crafting/games.csv').open() as f:
    matched = [r for r in csv.DictReader(f) if r['model']=='qwen3.5-9b']
_, games = load()
counts = Counter()
for (sp,table,diag), row in zip(games, matched, strict=True):
    assert str(sp.depth)==row['depth'] and sp.obs_mode==row['visibility']
    for cell in ['AA_fallback','BB_fallback','AB','BA']:
        p, t = [('aware' if c=='A' else 'blind') for c in cell[:2]]
        values, first = recover(sp,table,diag[cell[0]*2],p,TAU[t],p==t)
        assert values==tuple(int(row[cell+'_'+k]) for k in ['lo','hi','complete'])
        if p==t and first is not None:
            counts[p]+=1
            counts[p+' success']+=first
assert counts=={'aware':180,'aware success':120,'blind':88,'blind success':72}
print('720 trajectory endpoints checked. First changes and immediate savings',dict(counts))
