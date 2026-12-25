"""Reconcile failed actions on common openings, at first divergence and later."""
import csv
import numpy as np
from pathlib import Path
root=Path(__file__).parent
with (root/'forecasts/paths.csv').open() as f:
    x=list(csv.DictReader(f))
with (root/'prior/executed/episodes.csv').open() as f:
    games=list(csv.DictReader(f))
vectors={}
accounting={}
for model,prefix in [('qwen3.5-9b',''),('qwen3-8b','qwen3_'),('gemma4-31b-it','gemma_'),('mistral-7b-v0.3','mistral_')]:
    for pair,ref in [('AB','omit'),('AN','neutral')]:
        sample=[r for r in x if r['pair']==pair and r['model']==model]
        assert len(sample)==len(games)==180
        v=lambda key:np.array([float(r[key]) for r in sample])
        original=np.array([int(g[prefix+'shown'])-int(g[prefix+ref]) for g in games])
        assert np.array_equal(v('spent'),original)
        assert np.array_equal(v('spent'),v('first')+v('after'))
        accounting.setdefault(model, {})[ref] = {
            k: int(v(k).sum()) for k in ('open_delta','first','after','spent')}
        print(model,pair, 'opening / first change / later / total',*[v(k).sum() for k in ['open_delta','first','after','spent']])
        if pair=='AB':vectors[model]=original
rng=np.random.default_rng(2026122503)
w=np.zeros((10000,180))
for depth in (2,3,4):
    for explicit in (1,0):
        ids=[j for j,g in enumerate(games) if int(g['depth'])==depth and int(g['explicit'])==explicit]
        assert len(ids)==30
        w[:,ids]=rng.multinomial(30,np.ones(30)/30,size=10000)
delta=vectors['qwen3.5-9b']-vectors['qwen3-8b']
contrast = [float(delta.mean()), *np.quantile(w@delta/180,[.025,.975]).tolist()]
print('Paired difference of prompt effects',*contrast)
