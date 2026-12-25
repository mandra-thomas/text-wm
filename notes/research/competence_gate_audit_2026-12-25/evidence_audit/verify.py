"""Planted checks plus frozen prompt regeneration. Run from text-wm-pilot."""
import sys
import json
import tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from audit import BG,CSA,TAG,CSA_TAG,OUT,git_blob,load,law,cell,use,fit,FILES,stats,good

def plants():
    true_cue,blind,inverted={},{},{}
    for j in (1,9):
        for c in 'AB':
            k=cell('G',5,j,'poster',c)
            true_cue[k]=law(j,c,5,'O')
            blind[k]=int(c=='A')
            inverted[k]=-true_cue[k]
    assert np.isclose(use(true_cue,'G9','O'),.64)
    assert use(blind,'G9','O')==0
    assert np.isclose(use(inverted,'G9','O'),-.64)
    assert np.isclose(law(9,'A',2,'S'),9/13)
    assert np.isclose(law(1,'B',2,'S'),9/13)
    assert np.isclose(law(1,'A',2,'S'),1/37)
    assert fit(np.zeros((3,4)),np.array([0,.5,1]))[1]==0.
    assert fit(np.array([[2],[1],[0]]),np.array([0,.5,1]))[1]==0.
    assert not good(stats(np.zeros(16),4))
    # Shifting all scores by the same amount cannot create information.
    assert np.isclose(use({k:13+2*v for k,v in true_cue.items()},'G9','O'),1.28)
    assert np.isclose(use({k:13+2*v for k,v in blind.items()},'G9','O'),0.)
    assert np.isclose(use({k:200+v*.001 for k,v in true_cue.items()},'G9','O'),.00064)

def prompts():
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        for tag,folder,files in [(TAG,'bg',['build.py','world.py']), (CSA_TAG,'csa',['gen.py','objects.txt'])]:
            path=Path(tmp)/'wf/research'/folder
            path.mkdir(parents=True)
            for f in [path,path.parent,path.parent.parent]:
                (f/'__init__.py').touch()
            for name in files:
                (path/name).write_bytes(git_blob(tag,'wf/research/'+folder+'/'+name))
        sys.path.insert(0,tmp)
        from wf.research.bg import build as bg
        from wf.research.csa import gen as csa
        frozen=json.loads(git_blob(TAG,'wf/research/bg/frozen.json'))['items']
        for split in ('calibration','practice','evaluation'):
            rows=load(BG/'items'/f'items_{split}.jsonl')
            assert bg.items_for(split)==rows
            sha=bg._hash([bg.unit_hash(row) for row in rows])
            assert sha==frozen[split]['prompt_sha256']
            keys={pt.key for pt in bg.prompt_types(split)}
            for model_dir in sorted((BG/split).iterdir()):
                if not model_dir.is_dir():
                    continue
                scores=load(model_dir/'scores.jsonl')
                assert all(set(s['scores'])==keys for s in scores)
            results['BG/'+split]=dict(families=len(rows),types=len(keys),prompt_sha256=sha)
        for split in ('dev','conf'):
            unit={f.fid:csa.unit_hash(f.fid) for f in csa.families(split)}
            for model_dir in sorted((CSA/'scores').iterdir()):
                if not model_dir.is_dir():
                    continue
                done=load(model_dir/split/'DONE.json')
                assert done['unit_hashes']==unit
            results['CSA/'+split]=dict(families=len(unit),frozen_units_verified=True)
    return results

if __name__=='__main__':
    plants()
    results=prompts()
    (OUT/'verification.json').write_text(json.dumps(dict(planted_pass=True,prompts=results,inputs=FILES),indent=2,sort_keys=True)+'\n')
    print(results)
