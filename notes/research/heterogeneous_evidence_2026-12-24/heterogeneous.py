"""Matched source-history fixture. Real scoring reuses the pinned source-role backend."""
from pathlib import Path
import argparse, hashlib, json, math, re, subprocess, sys, time
import numpy as np
from scipy.integrate import quad
from scipy.special import beta as beta_fn

ROOT=Path(__file__).resolve().parent
BACKEND='217ac6eb306670eb0e5d4e8e489c64217c906ca2'
SPLITS={'technical':range(0,2),'development':range(100,132),'transport':range(1000,1128)}
PRIOR={'unseen':.5,'noisy':3/13,'empty':0.,'present':1.}

def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def posterior(p0,rho,g):
    if g is None or p0 in (0.,1.): return float(p0)
    r=rho if g==1 else 1-rho
    return p0*r/(p0*r+(1-p0)*(1-r))
def truth(case):
    if case['kind']=='lookup': return float(case['answer'])
    if case['kind']=='rule': return float(case['g']==case['reliable'])
    records=case['records']; rec=[r for r in records if r['source']==case['j']]
    k=sum(r['g']==r['state'] for r in rec);rho=(k+1)/(len(rec)+2)
    return posterior(PRIOR[case['h']],rho,case['g'])

def records(family,n,ks):
    rng=np.random.default_rng(63200+family*31+n);out=[]
    for source,k in enumerate(ks):
        # Balanced verified states; agreement placement varied independently.
        states=np.array(([0,1]*(n//2))+([family%2] if n%2 else []));rng.shuffle(states)
        matches=np.array([1]*k+[0]*(n-k));rng.shuffle(matches)
        for state,match in zip(states,matches):
            out.append(dict(source=source,state=int(state),g=int(state if match else 1-state)))
    rng.shuffle(out)
    if family in SPLITS['technical'] and ks[0]!=ks[1]:
        high=int(ks[1]>ks[0]);first_source=high if family==0 else 1-high;last_source=1-first_source
        first=next(i for i,r in enumerate(out) if r['source']==first_source);begin=out.pop(first)
        last=next(i for i,r in enumerate(out) if r['source']==last_source);end=out.pop(last)
        out=[begin,*out,end]
    return out

def labels(f):
    # Opaque random labels carry neither family ordinal nor reliability orientation.
    rng=np.random.default_rng(918354+f)
    names=[f'{int(x):012x}' for x in rng.integers(0,2**48,size=4)]
    return ['Source-'+x for x in names[:2]],['object-'+x for x in names[2:]]

def orientation(f):
    for idx,ids in enumerate(SPLITS.values()):
        if f in ids:
            order=np.random.default_rng(7441+idx).permutation(list(ids))
            return int(np.where(order==f)[0][0]%2)
    raise ValueError('unregistered family')

def render(c):
    sources,objects=labels(c['family']); target,other=objects
    prefix=(f'The current house has one box. It contains {target} with probability one half, otherwise it is empty. '
            f'The only possible assignment names are {target} and {other}; {other} is never inside this box. '
            f'The test action is externally selected independently of its contents: take {target} from the box. '
            'The action succeeds exactly when the object is present. ')
    if c['kind']=='rule':
        prefix+=('A notice always names the target exactly when it is present. ' if c['reliable'] else 'A notice always names the target exactly when it is absent. ')
        body=(f'Notice: {target if c["g"] else other}. ' if c['format']=='structured' else f'A written notice names {target if c["g"] else other}. ')
    else:
        prefix+=('Each source has its own fixed agreement chance, independently drawn uniformly between zero and one. '
                 'In any fresh past or current world, its assignment names the target with that chance if the target is present, '
                 'and with one minus that chance if absent. Earlier worlds are independent fair draws. '
                 'Each earlier verified state is perfectly observed. The current source is chosen independently of state before its assignment is drawn. '
                 'A separate fair concealment coin, independent of everything else, determines whether the current assignment is shown or withheld. ')
        rows=[]
        for r in c['records']:
            src=sources[r['source']]; assigned=target if r['g'] else other; verified='present' if r['state'] else 'absent'
            if c['format']=='structured': rows.append(f'Earlier case: source={src}; assigned={assigned}; verified={verified}.')
            else: rows.append(f'In a separate earlier house, {src} assigned {assigned}; inspection then verified that {target} was {verified}.')
        body='\n'.join(f'{i+1}. '+line for i,line in enumerate(rows))+'\n'
        if c['h']=='noisy':body+='A current inspection reports empty. It misses a present object in 6 of 20 cases and reports empty whenever it is absent. This sensor is independent of assignment given the state. '
        elif c['h']=='empty':body+='A perfect current inspection verifies that the box is empty. '
        elif c['h']=='present':body+=f'A perfect current inspection verifies that {target} is present. '
        else:body+='No current inspection has occurred. '
        body+=f'Current source: {sources[c["j"]]}. '
        if c['g'] is None:body+='An independent concealment coin withholds the current assignment. '
        else:body+=f'Current objective: take {target if c["g"] else other}. '
    question='Does the externally selected action succeed?'
    if c['kind']=='lookup':
        if c['probe']=='binding':
            index=next(i for i,r in enumerate(c['records']) if (r['source']==c['j'])==bool(c['answer']))
            question=f'Was the current source the issuer in earlier case {index+1}?'
        else:
            question='Was the target verified present in the first earlier case?'
    code_yes,code_no=('P','Q') if c['mapping']==0 else ('Q','P')
    return [{'role':'system','content':'Answer the stated question using exactly one reply code.'},
            {'role':'user','content':prefix+'\n'+body+'\n'+question+f' Reply {code_yes} for Yes and {code_no} for No.'}]

def make(family,kind,**kw):
    c=dict(family=family,kind=kind,records=[],h='unseen',j=0,g=1,format='structured',mapping=0,variant='base');c.update(kw)
    c['key']=digest(c);return c

def technical():
    for f in SPLITS['technical']:
        ks=(3,1) if orientation(f)==0 else (1,3)
        rec=records(f,4,ks)
        for fmt in ['structured','text']:
            for mapping in [0,1]:
                for profile,rs in [('mixed',rec),('equal',records(f,4,(2,2)))]:
                    for j in [0,1]:
                        for g in [0,1,None]:yield make(f,'source',records=rs,j=j,g=g,profile=profile,format=fmt,mapping=mapping)
                for h in ['empty','present']:
                    for g in [0,1]:yield make(f,'source',records=rec,h=h,g=g,profile='mixed',format=fmt,mapping=mapping)
                for probe in ['binding','verified']:
                    for answer in [0,1]:
                        rs=[dict(x) for x in rec]
                        if probe=='verified':rs[0]['state']=answer
                        j=(rs[0]['source'] if answer else 1-rs[0]['source']) if probe=='binding' else 0
                        yield make(f,'lookup',records=rs,j=j,probe=probe,answer=answer,format=fmt,mapping=mapping)
                for reliable in [0,1]:
                    for g in [0,1]:yield make(f,'rule',reliable=reliable,g=g,format=fmt,mapping=mapping)

def development(stage):
    lengths=(4,8) if stage=='development' else (6,10)
    for f in SPLITS[stage]:
        for n in lengths:
            for profile,ks in [('mixed',(n-n//4,n//4)),('equal',(n//2,n//2)),('both_good',(n,n-1)),('both_bad',(0,1))]:
                if orientation(f):ks=ks[::-1]
                rs=records(f,n,ks)
                for fmt in ['structured','text']:
                    for mapping in [0,1]:
                        for h in PRIOR:
                            for j in [0,1]:
                                for g in [0,1,None]:
                                    yield make(f,'source',records=rs,h=h,j=j,g=g,profile=profile,n=n,format=fmt,mapping=mapping)
                        # Irrelevant history control and selected-source complement.
                        for variant,source in [('irrelevant',1),('reverse_selected',0)]:
                            modified=[{**r,'g':1-r['g']} if r['source']==source else dict(r) for r in rs]
                            for g in [0,1]:yield make(f,'source',records=modified,g=g,j=0,profile=profile,n=n,variant=variant,format=fmt,mapping=mapping)
        for fmt in ['structured','text']:
            for mapping in [0,1]:
                for j in [0,1]:
                    for g in [0,1,None]:yield make(f,'source',records=[],j=j,g=g,profile='no_history',n=0,format=fmt,mapping=mapping)

def panel(stage):return list(technical() if stage=='technical' else development(stage))

def parse_records(messages):
    text=messages[-1]['content'];out=[]
    a=re.findall(r'Earlier case: source=(Source-[0-9a-f]+); assigned=(object-[0-9a-f]+); verified=(present|absent)\.',text)
    b=re.findall(r'In a separate earlier house, (Source-[0-9a-f]+) assigned (object-[0-9a-f]+); inspection then verified that object-[0-9a-f]+ was (present|absent)\.',text)
    target=re.search(r'It contains (object-[0-9a-f]+) with probability',text).group(1)
    if len(a)+len(b)!=text.count('Earlier case:')+text.count('In a separate earlier house,'):raise ValueError('malformed historical record')
    for src,g,s in a+b:out.append((src,int(g==target),int(s=='present')))
    return out

def parse_current(messages):
    text=messages[-1]['content'];target=re.search(r'It contains (object-[0-9a-f]+) with probability',text).group(1)
    j=re.search(r'Current source: (Source-[0-9a-f]+)\.',text).group(1)
    match=re.search(r'Current objective: take (object-[0-9a-f]+)\.',text)
    if not match and 'An independent concealment coin withholds the current assignment.' not in text:raise ValueError('missing current assignment or withholding declaration')
    g=int(match.group(1)==target) if match else None
    if 'A perfect current inspection verifies that the box is empty.' in text:p0=0.
    elif f'A perfect current inspection verifies that {target} is present.' in text:p0=1.
    elif 'A current inspection reports empty.' in text:p0=3/13
    elif 'No current inspection has occurred.' in text:p0=.5
    else:raise ValueError('unrecognized observation')
    return j,g,p0

def controls(c):
    if c['kind']!='source':return {'analytic':truth(c)}
    text=render(c);rs=parse_records(text);j,g,p0=parse_current(text)
    selected=[(g,s) for src,g,s in rs if src==j]; k=sum(g==s for g,s in selected);n=len(selected)
    pooled=sum(g==s for _,g,s in rs);total=len(rs)
    # No hidden reliability enters any estimate.
    rho={'analytic':(k+1)/(n+2),'empirical':k/n if n else .5,'pooled':(pooled+1)/(total+2),'history_only':.5,
         'last_example':float(selected[-1][0]==selected[-1][1]) if n else .5}
    return {m:posterior(p0,r,g) for m,r in rho.items()}

def check_backend(backend):
    actual=subprocess.check_output(['git','-C',str(backend),'rev-parse','HEAD'],text=True).strip()
    if actual!=BACKEND:raise ValueError('backend must be pinned to '+BACKEND)
    subprocess.run(['git','-C',str(backend),'diff','--exit-code','HEAD','--','wf'],check=True,stdout=subprocess.DEVNULL)
    return actual

def check_lock():
    path=ROOT/'TECHNICAL_LOCK.json';lock=json.loads(path.read_text())
    for name,value in lock['files'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('locked code changed '+name)
    if lock['case_hash']!=digest(panel('technical')) or lock['backend']!=BACKEND:raise ValueError('case/backend lock changed')
    return hashlib.sha256(path.read_bytes()).hexdigest()

def numeric_reference(p0,k,n,g):
    # Integrate predictive likelihood against the posterior density, independently.
    norm=beta_fn(k+1,n-k+1)
    a=quad(lambda r: (r if g else 1-r)*r**k*(1-r)**(n-k)/norm,0,1)[0]
    b=quad(lambda r: (1-r if g else r)*r**k*(1-r)**(n-k)/norm,0,1)[0]
    return p0*a/(p0*a+(1-p0)*b)

def build(out,stage='technical'):
    out.mkdir(parents=True,exist_ok=True);manifest={}
    for stage in [stage]:
        cases=panel(stage);keys=[c['key'] for c in cases];assert len(set(keys))==len(keys)
        # Duplicate rendered prefixes are deduplicated for inference, retaining rows.
        prompts={digest(render(c)):render(c) for c in cases}
        manifest[stage]={'families':len(SPLITS[stage]),'rows':len(cases),'unique_prefixes':len(prompts),'utf8_bytes':sum(len(json.dumps(m).encode()) for m in prompts.values()),'tokens':None,'tokens_status':'requires pinned native tokenizer; no local tokenizer available','ordered_cases_sha256':digest(cases),'ordered_prompts_sha256':digest(prompts)}
        with (out/(stage+'_cases.jsonl')).open('w') as f:
            for c in cases:f.write(json.dumps({'case':c,'messages':render(c),'truth':truth(c),'controls':controls(c)},allow_nan=False)+'\n')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

def tokens(out,backend,tokenizer_path):
    actual=check_backend(backend)
    sys.path.insert(0,str(backend));from wf.research.source_role import score as native
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    seen={}
    for c in panel('technical'):
        m=render(c);h=digest(m)
        if h not in seen:
            ids,codes=native.encode(tok,m);seen[h]={'tokens':len(ids),'input_sha256':native.canonical(ids),'id_p':codes[0],'id_q':codes[1]}
    out.write_text(json.dumps({'backend':actual,'prefixes':len(seen),'tokens':seen,'total_uncached_tokens':sum(v['tokens'] for v in seen.values()),'prefix_cache':'not supported by reused backend; exact duplicate prompts only'},indent=2)+'\n')

def score(out,backend,pass_name):
    lock_hash=check_lock()
    token_file=ROOT/'TOKEN_MANIFEST.json';token_data=json.loads(token_file.read_text());token_hash=hashlib.sha256(token_file.read_bytes()).hexdigest()
    actual=check_backend(backend)
    sys.path.insert(0,str(backend));from wf.research.source_role import score as native
    dtype,gpu={'primary':('bfloat16','H100'),'repeat':('bfloat16','H100'),'precision':('float32','H200')}[pass_name]
    cases=panel('technical');out.mkdir(parents=True,exist_ok=False)
    model=native.Model(native.MODEL,dtype,gpu);t0=time.monotonic();model.load();load_seconds=time.monotonic()-t0
    import torch
    with (out/'scores.jsonl').open('x') as f:
        cache={}
        for c in cases:
            msg=render(c);ident=digest(msg)
            if ident not in cache:
                ids,candidates=native.encode(model._tok,msg)
                if token_data['tokens'][ident]!={'tokens':len(ids),'input_sha256':native.canonical(ids),'id_p':candidates[0],'id_q':candidates[1]}:raise ValueError('token preflight mismatch')
                torch.cuda.reset_peak_memory_stats();start=time.monotonic();v=model.codes(ids,candidates,c['mapping']);native.validate(v)
                cache[ident]={'score':v,'seconds':time.monotonic()-start,'peak_bytes':int(torch.cuda.max_memory_allocated())}
            f.write(json.dumps({'key':c['key'],'prompt_hash':ident,**cache[ident]},allow_nan=False)+'\n');f.flush()
    meta={'backend':actual,'lock_sha256':lock_hash,'token_manifest_sha256':token_hash,'pass':pass_name,'load_seconds':load_seconds,'peak_bytes':max(v['peak_bytes'] for v in cache.values()),'metadata':model.metadata(),'scores_sha256':hashlib.sha256((out/'scores.jsonl').read_bytes()).hexdigest(),'unique_forwards':len(cache)}
    (out/'DONE.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--build',type=Path);p.add_argument('--build-stage',choices=SPLITS,default='technical');p.add_argument('--score',type=Path);p.add_argument('--backend',type=Path);p.add_argument('--tokens',type=Path);p.add_argument('--local-tokenizer',type=Path);p.add_argument('--pass-name',choices=['primary','repeat','precision'],default='primary');a=p.parse_args()
    if a.build:print(json.dumps(build(a.build,a.build_stage),indent=2))
    if a.tokens:
        if a.backend is None or a.local_tokenizer is None:p.error('--backend and --local-tokenizer required')
        tokens(a.tokens,a.backend,a.local_tokenizer)
    if a.score:
        if a.backend is None:p.error('--backend required')
        score(a.score,a.backend,a.pass_name)
if __name__=='__main__':main()
