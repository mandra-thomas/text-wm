import collections,fcntl,json,os,sys,time
from pathlib import Path
from design import ROOT,rows,parse,PILOT,TAGS,hashed
from native import load,encode_input,ROSTER
def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,allow_nan=False)+'\n');tmp.replace(path)
def run(tag,out,snapshot):
    import torch,transformers
    assert tag in TAGS
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending=list(rows());pending.sort(key=lambda r:(r['family'] not in PILOT,r['family'],r['id']))
    ident=dict(model=tag,revision=ROSTER[tag].revision,seal=hashed((ROOT/'FREEZE.sha256').read_bytes()),precision='bfloat16',attention='sdpa',torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),batch_size=1,do_sample=False,thinking=False,max_new_tokens=32)
    tok,model=load(tag,snapshot)
    eos=model.generation_config.eos_token_id
    ident['eos_token_ids']=[eos] if isinstance(eos,int) else list(eos)
    ip=out/'identity.json'
    if ip.exists():assert json.loads(ip.read_bytes())==ident
    else:save(ip,ident)
    def generate(r):
        x=torch.tensor([encode_input(tok,tag,'direct',r['messages'])],device=model.device)
        eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
        with torch.inference_mode():
            y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=32,forced_eos_token_id=None,use_cache=True)[0,len(x[0]):].tolist()
        ended=y[-1] in eos
        raw=tok.decode(y[:-1] if ended else y,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        status,answer=parse(r['task'],raw,ended)
        return dict(raw=raw,ended=ended,token_ids=y,status=status,parsed=answer)
    path=out/'responses.jsonl'
    records=[json.loads(l) for l in path.read_bytes().splitlines()] if path.exists() else []
    assert [r['id'] for r in records]==[r['id'] for r in pending[:len(records)]]
    pilot_n=sum(r['family'] in PILOT for r in pending)
    def check_pilot():
        pilot=records[:pilot_n];gate=out/'pilot.json'
        counts={k:sum(r['status']=='valid' for r in pilot if r['task']==k) for k in ('posterior','choice')}
        if gate.exists():
            decision=json.loads(gate.read_bytes());assert decision['valid']==counts
        else:
            repeat=[r for r in pilot if r['family']==PILOT[0]][:2]
            same=all(generate(r)['token_ids']==r['token_ids'] for r in repeat)
            decision=dict(valid=counts,total_per_task=80,reproducible=same,passed=same and min(counts.values())>=72)
            save(gate,decision)
        return decision['passed']
    if len(records)>=pilot_n and not check_pilot():return
    deadline=int(os.environ['SLURM_JOB_END_TIME'])-180
    for r in pending[len(records):]:
        if time.time()>deadline:raise SystemExit(3)
        start=time.monotonic();v=dict(**r,**generate(r),**ident,seconds=time.monotonic()-start)
        with path.open('a') as f:f.write(json.dumps(v,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        records.append(v)
        if len(records)==pilot_n and not check_pilot():return
        if len(records)%100==0:print(len(records),flush=True)
    save(out/'DONE.json',dict(count=len(records),sha=hashed(path.read_bytes()),seal=ident['seal']))
if __name__=='__main__':run(*sys.argv[1:])
