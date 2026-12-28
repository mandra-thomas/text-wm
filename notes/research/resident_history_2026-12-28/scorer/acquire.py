"""Single-writer acquisition. No online API. All stages bind to the preregistration."""
import os,sys,time,json,hashlib,fcntl,math,statistics
from pathlib import Path
from panel import root,tags,panel,canonical,digest,families,eligible,practice,priority
from wf.research.ls import score,encode
from wf.research.ls.models import ROSTER

def verify():
    assert sys.flags.optimize==0
    for line in (root/'FREEZE.sha256').read_text().splitlines():
        sha,name=line.split('  ')
        if digest((root/name).read_bytes())!=sha:raise ValueError('changed '+name)
    return digest((root/'FREEZE.sha256').read_bytes())
def envelope(d):
    return dict(d=d,sha=digest(canonical(d).encode()))
def read(path):
    out={}
    if path.exists():
        for line in path.read_bytes().splitlines():
            e=json.loads(line)
            d=e['d']
            if e!=envelope(d) or d['id'] in out:raise ValueError('corrupt or duplicate receipt')
            out[d['id']]=d
    return out
def save(path,d):
    score.append_jsonl(path,envelope(d))
def tech(ds):
    score_rows=[v for v in ds if 's' in v]
    mr=max(abs(v['s']-v['repeat']) for v in score_rows)
    mp=max(abs(v['s']-v['pad']) for v in score_rows)
    flips=sum(v['s']*v['pad']<=0 and abs(v['s'])>.5 for v in score_rows)
    return {'pass':bool(mr<=.01 and mp<=1 and not flips),'repeat_max':mr,'pad_max':mp,'flips':flips,
            'grid_1_16_share':statistics.mean(abs(v['s']*16-round(v['s']*16))<1e-6 for v in score_rows),
            'score_range':[min(v['s'] for v in score_rows),max(v['s'] for v in score_rows)]}
def checked_prompt(tok,spec,messages):
    ids,text=encode.render(tok,spec,messages)
    assert len(ids)<1024 and text.endswith(spec.gen_ending)
    scored,c=encode.encode(tok,spec,messages)
    assert ids==scored and c==((10784,3771) if spec.tag==tags[0] else (9175,2665))
    return ids,c
def measure(model,tok,spec,r):
    import torch
    t=time.monotonic()
    ids,c=checked_prompt(tok,spec,r['messages'])
    x=torch.tensor([ids],device=model.device)
    d={'id':r['id'],'n_tok':len(ids)}
    with torch.inference_mode():
        def last(pad):
            kw={}
            if pad:
                xx=torch.nn.functional.pad(x,(pad,0),value=tok.pad_token_id or 0)
                mask=torch.ones_like(xx)
                mask[:,:pad]=0
                kw=dict(attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0))
            else:xx=x
            logits=model(input_ids=xx,logits_to_keep=1,**kw).logits[0,-1].float()
            pair=logits[list(c)]
            lp=logits.log_softmax(0)
            assert torch.isfinite(lp).all() and abs(lp.exp().sum().item()-1)<1e-4
            return (pair[0]-pair[1]).item(),lp,pair.tolist()
        s,lp,pair=last(0)
        d.update(s=s,logits=pair,logprobs=lp[list(c)].tolist(),mass=lp[list(c)].exp().sum().item(),top=lp.argmax().item())
        if r['split']=='technical':d.update(repeat=last(0)[0],pad=last(7)[0])
    d['seconds']=time.monotonic()-t
    return d
def run(tag,out,deadline,stop,stage_name):
    import torch,transformers
    assert tag in tags and (torch.__version__,transformers.__version__)==('2.14.1+cu126','5.23.0')
    assert 'H100' in score.gpu_name() and os.environ['HF_HUB_OFFLINE']=='1'
    seal=verify()
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'writer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=ROSTER[tag]
    identity=dict(tag=tag,revision=spec.revision,generation=False,seal=seal,gpu=score.gpu_name(),torch=str(torch.__version__),transformers=transformers.__version__)
    def fixed(name,d):
        p=out/name
        if p.exists():
            if json.loads(p.read_text())!=d:raise ValueError('resume mismatch '+name)
        else:score.write_atomic(p,d)
    fixed('identity.json',identity)
    assert stage_name in ('pilot','confirmation')
    if (out/'FAILED.json').exists():raise SystemExit('technical gate failed')
    if (out/(stage_name+'.done.json')).exists():return
    if stage_name=='confirmation':
        decision=json.loads((out/'confirmation_approval.json').read_text())
        assert decision==dict(seal=seal,pilot_sha=digest((out/'pilot_metrics.json').read_bytes()))
        pilot=json.loads((out/'pilot_metrics.json').read_text())
        assert pilot['confirmation_eligible'] and pilot['identity']==identity
    rows=panel()
    path=out/'receipts.jsonl'
    score.repair_tail(path)
    data=read(path)
    tok,model,info=score.load_model(spec)
    assert all(p.is_cuda for p in model.parameters()) and not getattr(model,'is_quantized',False)
    assert model.dtype==torch.bfloat16 and not getattr(model.config,'quantization_config',None)
    print(identity,info,flush=True)
    gate={}
    expected=set()
    stages=['technical','practice','pilot']
    if stage_name=='confirmation':stages.append('confirmation')
    for stage in stages:
        subset=[r for r in rows if r['split']==stage]
        subset.sort(key=priority)
        for r in subset:
            if not eligible(r,gate):continue
            key=r['id']
            expected.add(key)
            if key in data:
                assert 's' in data[key] and 'answer' not in data[key]
                continue
            if time.time()>deadline-120:raise SystemExit(3)
            d=measure(model,tok,spec,r)
            save(path,d)
            data[key]=d
            if len(data)%64==0 or len(data)==1:print(stage,len(data),d['seconds'],flush=True)
            if stop and len(data)==stop:raise SystemExit(3)
        if stage=='technical':
            check=tech([data[r['id']] for r in subset])
            fixed('technical.json',check)
            if not check['pass']:
                fixed('FAILED.json',dict(status='technical failure',receipts=len(data)))
                return
        if stage=='practice':
            gate=practice(subset,data)
            fixed('gates.json',gate)
            print('admission',gate,flush=True)
            times=[data[r['id']]['seconds'] for r in subset]
            remaining=sum(eligible(r,gate) and r['id'] not in data for r in rows if r['split'] in stages)
            estimate=remaining*statistics.mean(times)*1.15
            print('projected seconds',estimate,flush=True)
            if time.time()+estimate>deadline-120:raise SystemExit(3)
    assert set(data)==expected
    fixed(stage_name+'.done.json',dict(status='closed',seal=seal,receipts=len(data),sha256=digest(path.read_bytes())))
if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
