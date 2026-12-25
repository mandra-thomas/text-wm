"""Additional Craft contrasts against task omission, with the same fixed neutral cutoff."""
import os
from inputs import A,R,Path,helper,sources,pairs_by_menu,checked,manifest
import numpy as np
import json,io
from run import run
def omission():
    for z in helper('ranking_loader',True):
        m,menus,allowed=z.prepare(Path.cwd(),R/'DSPA',Path(os.environ['WM_EXCLUSIONS']))
        sources['craft']=m['sha256']
        y=menus.works.ravel()
        p=pairs_by_menu(np.arange(len(y)).reshape(-1,5),y)
        assert len(p[0])==3312
        g=np.repeat(menus.games,5)
        root=R/'DSPA'
        sums=manifest(root/'SHA256SUMS_wave2.txt')
        kept={v[0] for v in menus.keys.values()}
        assert len(kept)==81
        for model in z.MODELS:
            # prepare() already checked every retained key, shard, model and prompt,
            # including omitted-task rows. Decode these only after game and key checks.
            scores={k:v.ravel() for k,v in z.read_scores(allowed[model],menus.works.shape).items()}
            blind=np.full(menus.works.shape,np.nan)
            for blob in z.verified_shards(root,model,sums,m):
                for raw in io.BytesIO(blob):
                    game=z.field(raw,'game_id')
                    if game not in kept or z.field(raw,'partition')!='confirmatory': continue
                    key=z.field(raw,'key')
                    assert key in menus.keys
                    g0,sid,cid,cond,i,j=menus.keys[key]
                    if cond!='blind':continue
                    assert g0==game and z.field(raw,'model')==model and z.field(raw,'cond')=='blind'
                    assert z.field(raw,'prompt_sha')==menus.prompts[key] and np.isnan(blind[i,j])
                    v=json.loads(raw)['L']
                    assert z.number(v) and v/z.GRID==round(v/z.GRID)
                    blind[i,j]=v
            assert np.isfinite(blind).all()
            t=m['models'][model]['tau_fpr10']['neutral']
            for arm in ('neutral','aware','swapped'):
                yield ('craft','menu',model,'yn','qualified_fixed_neutral_cutoff'),{'blind':blind.ravel(),arm:scores[arm]},g,y,p,None,t
if __name__=='__main__':
    assert __debug__
    run([omission],'omission_')
