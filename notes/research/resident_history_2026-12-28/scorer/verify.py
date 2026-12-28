"""Offline verification of a received journal against the immutable experiment."""
from execute import *
def verify(stage,key,folder,job):
    seal=file_hash(ROOT/'SHA256SUMS')
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ')
        assert file_hash(ROOT/f)==h
    binding=digest([stage,key,seal])
    assert read(folder/'submit.json')['can_collect'] and read(folder/'worker.json')['can_collect']
    assert (folder/'job').read_text().strip()==job
    m=read(folder/'meta.json')
    assert m['binding']==binding and m['job']==job and m['model']==list(MODELS[key]) and 'H100' in m['gpu']
    validate_anchor(key,read(folder/'anchors.json'))
    rows=units(stage,key)
    j=folder/'journal.jsonl'
    assert read(folder/'DONE.json')==dict(job=job,binding=binding,count=len(rows),journal=file_hash(j))
    data={}
    with j.open('rb') as f:
        for r,line in zip(rows,f,strict=True):
            e=json.loads(line);v=e['value']
            assert e['sha256']==digest(v) and v['job']==job and v['binding']==binding
            assert v['n_tok'] in range(1,4096)
            valid(key,r,v)
            if r['mode']=='score':assert abs(v['s']-math.log(math.exp(v['logprobs'][0])/math.exp(v['logprobs'][1])))<1e-4
            data[v['id']]={k:x for k,x in v.items() if k not in ('job','binding','id','score','seconds')}
    if stage=='A':
        prev=read(ROOT/'old.json')[key]
        assert not prev.keys() & data.keys()
        data.update(prev)
        assert len(data)==2048
    return data
if __name__=='__main__':
    stage,key,folder,job,dst=sys.argv[1:]
    write_json(Path(dst),verify(stage,key,Path(folder),job))
