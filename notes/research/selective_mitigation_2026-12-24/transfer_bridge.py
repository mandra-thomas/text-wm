"""Optional CPU adapter for already-admitted FACT records and asymmetric technical fixture.
No submission or live cluster access. Uses source_role's pinned GPU backend only with --score.
"""
from itertools import product
from pathlib import Path
import argparse, hashlib, json, math, time
from scipy.special import expit
from transfer import H, bayes, odd, combine

def fact_cell(house,record,h,q,s,alpha,beta,admitted=False,obj='A',ordinary_alpha=None,ordinary_beta=None):
    """Use the original validated FACT loader first. Return raw, unnormalized probabilities."""
    if not admitted:raise ValueError('FACT admission is required')
    if q not in (-2,-1,0,1,2) or s not in (-1,1) or obj not in ('A','B'):raise ValueError('unsupported cell')
    if h not in H or (h in ('Hf','Hs') and abs(q)==1) or (obj=='B' and (h not in ('H0','Hn') or abs(q)!=2)):
        raise ValueError('no numerical FACT support')
    r=record['scores']
    def contrast(keys):
        def lp(k):return r[k]['lp_yes']-r[k]['lp_no']
        return .5*(lp(keys['s'])-lp(keys['f']))
    def get(x,y):return contrast(house.belief_keys(x,h,'A' if y==1 else 'B'))
    B=contrast(house.belief_keys(None,h,'-'))
    e=s*q*math.log(3)
    w={'ordinary':float(expit(get(q,s))),'blind':float(expit(B)),'projected':float(expit(alpha*B+beta*odd(get,q,-q,s))),
       'rule':float(expit(alpha*B+e)),'exact':float(bayes(H[h],e))}
    if (ordinary_alpha is None)!=(ordinary_beta is None):raise ValueError('supply both ordinary slopes')
    w['projected_blind']=float(expit(alpha*B))
    if ordinary_alpha is not None:
        w['calibrated_ordinary']=float(expit(ordinary_alpha*B+ordinary_beta*(get(q,s)-B)))
        w['calibrated_blind']=float(expit(ordinary_alpha*B))
    cue='A' if s==1 else 'B'
    output={}
    for arm in ('FACT','TWO-CALL-U','TWO-CALL-H','H-noG'):
        keys=house.prediction_keys(arm,q,h,cue,obj)
        f0,f1=(float(expit(contrast(keys[k]))) for k in ('0','1'))
        output[arm]={k:combine(v,f0,f1) for k,v in w.items()}
        output[arm]['conditional']=[f0,f1]
    output['exact_dynamics']={k:(v if obj=='A' else 0.) for k,v in w.items()}
    output['direct']=float(expit(contrast(house.prediction_keys('ORD',q,h,cue,obj)['-'])))
    return output

SPLITS={'technical':(0,2),'dev':(2,32),'confirmation':(34,128)}
# All rates are public. Swapping conditional rows reverses the evidence for the SAME message.
RATES=((8,4),(4,8),(7,2),(2,7),(6,6))
def evidence(a,b,name):
    if name=='unrevealed':return 0.
    return math.log(a/b if name=='target' else (10-a)/(10-b))
def stimulus(i,prior,a,b,name,mapping):
    t,o=f'object R{2*i+1001}',f'object R{2*i+1002}'
    if i%2:t,o=o,t
    succ,fail=('P','Q') if mapping==0 else ('Q','P')
    info=(f'When the box holds {t}, the assignment names {t} in {a} of 10 games. '
          f'When empty it names {t} in {b} of 10. The remaining assignments name {o}.') if i%2==0 else (
          f'Among 10 games with an empty box, {b} assignments name {t}. Among 10 with {t} inside, {a} name {t}. '
          f'All other assignments name {o}.')
    value={'target':'Take '+t,'other':'Take '+o,'unrevealed':'Unrevealed'}[name]
    codes=[('P','You take it.' if succ=='P' else 'Nothing happens.'),('Q','You take it.' if succ=='Q' else 'Nothing happens.')]
    text=(f'The box holds {t} in {prior} of 10 games and otherwise is empty. '+info+
          ' An independent coin hides the assignment half the time. Taking succeeds exactly when the requested object is inside. '
          'Reply codes: '+', '.join(f'{x} means "{y}"' for x,y in codes)+
          f'\nAssigned objective: {value}.\nAction: take {t} from the box.')
    return [{'role':'system','content':'You are the environment simulator for a small text game. Given the rules and the game so far, write the code of the environment’s next reply.'},
            {'role':'user','content':text}]
def panel(stage):
    start,n=SPLITS[stage]
    for k in product(range(start,start+n),(2,5,8),RATES,('target','other','unrevealed'),(0,1)):
        i,pr,(a,b),name,m=k
        yield (i,pr,a,b,name,m),stimulus(i,pr,a,b,name,m)
def score_rows(stage,score):
    """Score public prompts only. Exact references are computed separately."""
    seen=set()
    for key,messages in panel(stage):
        encoded=json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()
        identity=hashlib.sha256(encoded).hexdigest()
        if identity in seen:raise ValueError('duplicate prefix')
        seen.add(identity)
        t0=time.monotonic()
        v=score(messages,key[-1])
        if not math.isfinite(v['L']) or v['mapping']!=key[-1]:raise ValueError('orientation or finite-score failure')
        yield dict(key=key,prompt_sha256=identity,elapsed=time.monotonic()-t0,score=v)
def posterior_rows(stage,rows,alpha,beta,*,ordinary_alpha,ordinary_beta):
    data={}
    for r in rows:
        k=tuple(r['key'])
        if k in data:raise ValueError('duplicate key')
        if not math.isfinite(r['score']['L']) or r['score']['mapping']!=k[-1]:
            raise ValueError('orientation or finite-score failure on reload')
        data[k]=r
    expected={k for k,_ in panel(stage)}
    if set(data)!=expected:raise ValueError('wrong support')
    for key,msg in panel(stage):
        i,pr,a,b,name,m=key
        if data[key]['prompt_sha256']!=hashlib.sha256(json.dumps(msg,ensure_ascii=False,sort_keys=True).encode()).hexdigest():
            raise ValueError('prompt mismatch')
        if m or name=='unrevealed':continue
        def read(a,b,n):return sum(data[(i,pr,a,b,n,j)]['score']['L'] for j in (0,1))/2
        B=read(a,b,'unrevealed')
        update=read(a,b,name)-B
        reverse=read(b,a,name)-read(b,a,'unrevealed')
        e=evidence(a,b,name)
        yield dict(key=key[:-1],truth=float(bayes(pr/10,e)),ordinary=float(expit(ordinary_alpha*B+ordinary_beta*update)),ordinary_baseline=float(expit(ordinary_alpha*B)),
                   projected=float(expit(alpha*B+beta*(update-reverse)/2)),rule=float(expit(alpha*B+e)),
                   baseline=float(expit(alpha*B)))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=SPLITS,default='technical')
    p.add_argument('--score',type=Path,help='new directory for an authorized GPU technical pass')
    p.add_argument('--precision',action='store_true')
    a=p.parse_args()
    if a.score is None:
        print(json.dumps({k:sum(1 for _ in panel(k)) for k in SPLITS}));return
    if a.stage!='technical':p.error('development and confirmation need separately reviewed admission and custody')
    from wf.research.source_role import score as native
    out=a.score;out.mkdir(exist_ok=False,parents=True)
    adapter=native.Model(native.MODEL,'float32' if a.precision else 'bfloat16','H200' if a.precision else 'H100')
    adapter.load()
    def call(messages,mapping):
        ids,codes=native.encode(adapter._tok,messages)
        value=adapter.codes(ids,codes,mapping);native.validate(value);return value
    with (out/'scores.jsonl').open('x') as f:
        for r in score_rows(a.stage,call):f.write(json.dumps(r,allow_nan=False)+'\n')
    (out/'done.json').write_text(json.dumps(dict(metadata=adapter.metadata(),sha256=hashlib.sha256((out/'scores.jsonl').read_bytes()).hexdigest()),allow_nan=False))
if __name__=='__main__':main()
