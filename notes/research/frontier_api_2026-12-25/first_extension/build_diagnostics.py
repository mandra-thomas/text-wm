"""Freeze two-cap score checks and matched format controls without a provider."""
from pathlib import Path
import json,sys,hashlib
import first_extension as first

HERE=Path(__file__).resolve().parent


def build(root):
    sys.path.insert(0,str(root/'house'))
    from pilot import ls,row
    objects=['coconut','plum','mango','pomegranate','hazelnut','cashew','pecan','cherry']
    assert not set(objects)&set().union(*ls.POOLS.values())
    items={}
    for k in range(4):
        item=ls.make_item('practice',24+k)
        item.update(id=f'formatcheck-{k:03d}',A=objects[2*k],B=objects[2*k+1])
        items[f'practice-{k:03d}']=item
    dev=[]
    for r in first.load(root/'house/manifests/pilot_behavior.jsonl'):
        item=items[r['family']]
        z=row(item,r['arm'],r['level'],r['hist'],r['cue'],r['readout'])
        if z['readout']=='prediction':
            dev.append(z)
            continue
        for mode in ('standard','answer_first'):
            for cap in (32,256):
                v=json.loads(json.dumps(z))
                v.update(id=z['id']+f'_{mode}_{cap}',max_output_tokens=cap,variant=mode)
                if mode=='answer_first':
                    old=v['messages'][1]['content']
                    assert old.endswith('Answer X or Y.\nAnswer:')
                    v['messages'][1]['content']=old.removesuffix('Answer X or Y.\nAnswer:')+(
                        'Put your decision first. Reply with only X or Y on the first line. '
                        'Do not explain your answer.\nAnswer:')
                dev.append(v)
    score=[]
    for i,r in enumerate(first.manifest()[0]):
        pair=[dict(r,id=r['id']+'_'+str(cap),max_output_tokens=cap) for cap in (32,128)]
        score.extend(pair if i%2==0 else pair[::-1])
    data=score+dev
    keys={(first.digest(r['messages']),r.get('max_output_tokens',32)) for r in data}
    assert len(data)==len(keys)==312 and len(set(x['id'] for x in data))==312
    old={first.digest(json.loads(l)['messages']) for g in ('house','worlds')
         for p in (root/g/'manifests').glob('*.jsonl') for l in p.read_bytes().splitlines()}
    assert not old&{k for k,v in keys}
    raw=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in data).encode()
    print(len(data),len(old),hashlib.sha256(raw).hexdigest())
    (HERE/'measurement_validation.jsonl').write_bytes(raw)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
