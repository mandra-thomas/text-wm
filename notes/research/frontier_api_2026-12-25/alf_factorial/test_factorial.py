"""Offline tests and manifest recovery with the neighboring public study inputs."""
from pathlib import Path
import json,sys,tempfile,hashlib,shutil
import factorial as f
from itertools import product
import numpy as np

here=Path(__file__).resolve().parent
def rebuild(public):
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);d=root/'worlds/manifests';d.mkdir(parents=True)
        inputs=f.load(public/'worlds/alf.json')
        for stage,lo,hi in [('pilot',0,4),('main',4,20),('hold',20,28)]:
            rows=[]
            for i in range(lo,hi):
                x=inputs[i]
                for t,act in enumerate(x['actions']):
                    for a in (['neutral'] if stage=='pilot' else ['aware','neutral','swapped','blind']):
                        task={'neutral':'Your task is to: explore the room.','aware':x['task'],'blind':'','swapped':x['other']}[a]
                        h=x['history'].replace(x['task']+'\n',task+'\n' if task else '')
                        msgs=[dict(role='system',content='Predict physical success. Reply with the single word Yes or No.'),
                              dict(role='user',content=h+'\n> '+act+'\n'+f.ORIGINAL+'\nAnswer:')]
                        rows.append(dict(id=f'world.alf.{i}.{t}.{a}',study='alf',unit=i,cell=str(t),arm=a,messages=msgs,
                                         truth=t,clearance='public_MIT',game=x['game'],reason=x['reason']))
            key=lambda r:hashlib.sha256(('worlds26'+r['id']).encode()).hexdigest()
            (d/(f.STEM[stage]+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in sorted(rows,key=key)))
        (root/'alf_wording').mkdir()
        for stage in ('pilot','main'):
            name='explicit_'+stage+'.jsonl'
            shutil.copyfile(public/'alf_wording'/name,root/'alf_wording'/name)
        index=f.build(root,root/'manifests')
        for job in f.load(here/'index.json'):
            f.check(dict(index[job['name']],name=job['name'],effort=job['effort'])==job)
        for r in f.lines(root/'manifests/alfx_free_pilot.jsonl'):
            prompt=r['messages'][-1]['content']
            f.check(prompt.endswith('Next observation:') and 'Possible next observations:' not in prompt)
            f.check(f.ORIGINAL not in prompt and 'Regardless of the task' not in prompt)

def test():
    panels=f.load(here/'reference.json')
    metrics=f.analyze(panels)
    f.check(metrics==f.load(here/'reference_metrics.json'))
    f.check(metrics['gates']['none/menu']['passed'] is False)
    f.check(metrics['contrasts']['none/original/1/swapped']['bounds']==[5/16]*2)
    f.check(metrics['contrasts']['none/combined-original/1/swapped']['bounds']==[-5/16]*2)
    x=panels['none/original']['pilot']
    try:f.gate(x[:-1])
    except ValueError:pass
    else:raise AssertionError('missing row')
    for ch in ('referent','disregard'):panels['none/'+ch]=json.loads(json.dumps(panels['none/combined']))
    for channel in ('referent','disregard'):
        r=next(r for r in panels['none/'+channel]['main'] if r[1:3]==[1,'neutral']);r[3]=None;r[4]='truncated'
    b=f.analyze(panels)['contrasts']['none/interaction/1/swapped']['bounds']
    endpoints=[(5+v+w)/16 for v,w in product([0,1],repeat=2)]
    f.check(b==[min(endpoints),max(endpoints)])
    panels['none/original']['pilot'][1][3]=None
    try:f.analyze(panels)
    except ValueError:pass
    else:raise AssertionError('failed instrument admitted')
if __name__=='__main__':
    test();rebuild(Path(sys.argv[1]) if len(sys.argv)>1 else here.parent)
    print('Verified registered manifests, archived controls, missing-answer bounds and gates')
