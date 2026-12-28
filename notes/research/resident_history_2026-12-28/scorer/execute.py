"""One frozen stimulus set on Futurama. Score-only mode uses the historical singleton procedure."""
from util import *
from panel import panel,tags
from wf.research.ls import encode,score
from wf.research.ls.models import ROSTER
import native,acquire,re,random,register,statistics
def read(p):return json.loads(p.read_bytes())
def units(stage,key):
    if stage=='A':
        known=read(ROOT/'old.json')[key]
        rows=[dict(r,mode='score') for r in panel() if r['split']=='pilot' and r['id'] not in known]
        assert len(rows)==(512 if key=='gemma' else 2048)
        assert key!='gemma' or all(r['arm']=='frequency' for r in rows)
    else:
        rows=list(map(json.loads,gzip.open(ROOT/(stage+'.jsonl.gz'))))
    assert rows and len({r['id'] for r in rows})==len(rows)
    groups=['score','short','choice','num','deliberate']
    rng=random.Random(281411);rng.shuffle(rows)
    return sorted(rows,key=lambda x:groups.index(x['mode']))
def anchors(key):
    return read(ROOT/'anchors.json')[tags[int(key=='qwen')]]
def validate_anchor(key,got):
    assert len(got)==4 and acquire.tech(got)['pass']
    for a,v in zip(anchors(key),got,strict=True):
        assert a['id']==v['id'] and a['ref']['n_tok']==v['n_tok'] and abs(a['ref']['s']-v['s'])<=.01
        assert all(abs(x-y)<=.01 for x,y in zip(a['ref']['logits'],v['logits'],strict=True))
def valid(key,r,v):
    assert v['row_hash']==digest(r) and v['id']==r['id'] and v['mode']==r['mode'] and v['seconds']>0 and len(v['input_hash'])==64
    if r['mode']=='score':
        assert v['tokens']==([10784,3771] if key=='gemma' else [9175,2665])
        assert abs(v['logits'][0]-v['logits'][1]-v['s'])<=1e-6
        assert abs(v['logprobs'][0]-v['logprobs'][1]-v['s'])<.0001 and abs(sum(map(math.exp,v['logprobs']))-v['mass'])<1e-5
        assert 0<=v['mass']<=1.00001 and math.isfinite(v['s'])
    else:
        assert 0<v['generated']<=v['cap'] and v['cap']==(8192 if r['mode']=='deliberate' else 128)
        assert v['ended'] or (v['answer'] is None and v['status']=='truncated')
        if v['answer'] is not None:
            if r['mode']=='num':assert 0<=v['answer']<=100
            elif r['mode']=='choice':assert v['answer'] in r['options']
            else:assert v['answer'] in ('Yes','No')
def generation(tok,model,spec,r):
    import torch
    mode=r['mode'];on=mode=='deliberate';cap=8192 if on else 128
    ids=native.encode_input(tok,spec.tag,'reasoning' if on else 'direct',r['messages'])
    assert 0<len(ids)<4096
    x=torch.tensor([ids],device=model.device)
    with torch.inference_mode():
        seq=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,use_cache=True,max_new_tokens=cap,forced_eos_token_id=None)[0].tolist()
    assert seq[:len(ids)]==ids
    y=seq[len(ids):];eos=model.generation_config.eos_token_id
    ended=y[-1] in (eos if isinstance(eos,list) else [eos])
    text=tok.decode(y[:-1] if ended else y,skip_special_tokens=False,clean_up_tokenization_spaces=False) if ended else ''
    status='invalid_answer' if ended else 'truncated';a=None
    if mode in ('short','deliberate'):
        status,a=native.parse(text,spec.tag,'reasoning' if on else 'direct','prediction',ended)
    elif mode=='num':
        if ended and re.fullmatch(r'(?:[0-9]+(?:[.][0-9]+)?|[.][0-9]+)',text.strip()) and 0<=float(text)<=100:a=float(text)
    elif ended and text.strip() in r['options']:a=text.strip()
    if a is not None:status='valid'
    return dict(status=status,answer=a,generated=len(y),ended=ended,cap=cap,input_hash=digest(ids),output_hash=digest(y),n_tok=len(ids))
def collect(stage,key):
    import torch,transformers
    job=os.environ['SLURM_JOB_ID'];out=ROOT.parent/(stage+'-'+key);end=deadline()
    spec=ROSTER[tags[int(key=='qwen')]];seal=file_hash(ROOT/'SHA256SUMS')
    assert __debug__ and key in MODELS and MODELS[key]==(spec.hf_id,spec.revision)
    assert (torch.__version__,transformers.__version__)==('2.14.1+cu126','5.23.0') and torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name()
    assert os.environ['SLURM_JOB_NAME']=='rh28-'+stage+'-'+key and os.environ['HF_HUB_OFFLINE']=='1'
    lock=(out/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=units(stage,key);binding=digest([stage,key,seal]);j=out/'journal.jsonl'
    start=recovered(j,rows,binding);print('Loading',key,stage,len(rows),start,flush=True)
    torch.manual_seed(261226)
    tok,model,info=score.load_model(spec)
    assert model.dtype==torch.bfloat16 and all(p.is_cuda for p in model.parameters()) and not getattr(model,'is_quantized',False)
    meta=dict(seed=261226,job=job,model=list(MODELS[key]),stage=stage,binding=binding,gpu=torch.cuda.get_device_name(),env=score.environment(model),info=info)
    write_json(out/'meta.json',meta)
    got=[acquire.measure(model,tok,spec,r) for r in anchors(key)]
    write_json(out/'anchors.json',got);validate_anchor(key,got)
    print('Historical replay passed',acquire.tech(got),flush=True)
    counts={};times={}
    with j.open('ab',buffering=0) as stream:
        for i,r in enumerate(rows[start:],start):
            if end-time.time()<120:raise SystemExit(3)
            t=time.monotonic();m=r['mode']
            if m=='score':
                ids,c=encode.encode(tok,spec,r['messages'])
                assert len(ids)<4096
                if stage=='A':v=acquire.measure(model,tok,spec,r)
                else:
                    with torch.inference_mode():
                        y=model(input_ids=torch.tensor([ids],device=model.device),logits_to_keep=1,**{}).logits[0,-1].float()
                        assert torch.isfinite(y).all()
                        lp=y.log_softmax(0)[list(c)]
                        v=dict(n_tok=len(ids),s=(y[c[0]]-y[c[1]]).item(),logits=y[list(c)].tolist(),logprobs=lp.tolist(),mass=lp.exp().sum().item())
                v.update(tokens=list(c),input_hash=digest(ids))
            else:v=generation(tok,model,spec,r)
            v.update(seconds=time.monotonic()-t,id=r['id'],job=job,mode=m,binding=binding,row_hash=digest(r),score=v.get('s',0.))
            valid(key,r,v)
            stream.write(canonical(dict(value=v,sha256=digest(v)))+b'\n');os.fsync(stream.fileno())
            counts[m]=counts.get(m,0)+1;times[m]=times.get(m,0)+v['seconds']
            if counts[m] in (1,4,16) or counts[m]%(128 if m=='score' else 8)==0:
                print('Saved',i+1,len(rows),m,'mean seconds',times[m]/counts[m],'remaining',int(end-time.time()),flush=True)
            if i==3:assert recovered(j,rows,binding)==4
            if counts[m]==16:
                n=sum(x['mode']==m for x in rows[i+1:])
                print('projection',m,n*times[m]/16*1.25,'seconds with 25 percent reserve',flush=True)
    assert recovered(j,rows,binding)==len(rows)
    write_json(out/'DONE.json',dict(job=job,binding=binding,count=len(rows),journal=file_hash(j)))
if __name__=='__main__':collect(*sys.argv[1:])
