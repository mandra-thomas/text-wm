"""A prospective direct-Flash, first-position-only assessment. No network or write access."""
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
PIN='a446c8bab363b59281feaa215f01ff6807cc9c7d71684b2edb3b0a352672a448'
PILOT='01c644f30261c1f3707209034b4588f8ec47efd5b8548ce48798e26547efded3'
N=96
MODEL='deepseek-flash'
SETTINGS=dict(model=MODEL,max_tokens=32,thinking={'type':'disabled'},stream=False,
              logprobs=True,top_logprobs=20)


def require(condition):
    if not condition:
        raise ValueError('invalid Flash first-position record')


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def load(path,pin=None):
    raw=Path(path).read_bytes()
    if pin:
        require(hashlib.sha256(raw).hexdigest()==pin)
    return [json.loads(line) for line in raw.splitlines()]


def manifest(prob=True):
    require(prob is True)
    return load(HERE/'flash_validation.jsonl',PIN),PIN


def checked(source,expected):
    rows=load(source) if isinstance(source,(str,Path)) else source
    by={r['id']:r for r in rows}
    require(len(rows)==len(expected)==len(by) and set(by)=={r['id'] for r in expected})
    out=[]
    for row in expected:
        r=by[row['id']]
        require({k:v for k,v in r.items() if k not in ('request_key','result')}==row)
        require(r['request_key']==digest([MODEL,'none',0,row['messages'],32,None]))
        a=r['result']
        if a['status'] in ('completed','truncated'):
            require(a['model']==MODEL and a['effort']=='none' and a['provider']=='deepseek')
            require(a['settings']==SETTINGS and a.get('fingerprint'))
            require(a['request_sha256']==digest(dict(SETTINGS,messages=row['messages'])))
        out.append(r)
    return out


def number(v):
    require(type(v) in (int,float) and math.isfinite(v) and -9999<v<=0)
    return v


def token(t,allow_escape=False):
    raw=t['bytes']
    require(isinstance(raw,list) and raw and all(type(v)==int and 0<=v<=255 for v in raw))
    value=bytes(raw)
    if value!=t['token'].encode('utf8'):
        require(allow_escape and t['token'] not in ('Yes','No') and not value.isascii())
        try:
            value.decode('utf8')
        except UnicodeDecodeError as exc:
            require(exc.reason=='unexpected end of data' and exc.start==0 and exc.end==len(raw))
        else:
            raise ValueError('not an incomplete UTF-8 sequence')
        require(t['token'].lower()==''.join('\\x%02x'%v for v in raw))
        return value,number(t['logprob'])
    return t['token'],number(t['logprob'])


def independent(rec):
    # Candidate identities taken from returned bytes, with separate Decimal arithmetic.
    candidates={}
    for item in rec['top_logprobs']:
        b=bytes(item['bytes'])
        if b in (b'Yes',b'No'):
            require(b not in candidates and b.decode('ascii')==item['token'])
            candidates[b]=Decimal(str(item['logprob']))
    with localcontext() as ctx:
        ctx.prec=50
        y,n=candidates[b'Yes'].exp(),candidates[b'No'].exp()
        return float((y/n).ln()),float(y+n),float(y/(y+n))


def position(a,cap=32,escape=False):
    if a['status']=='truncated':
        require(a['reason']=='length' and a['usage']['completion_tokens']==cap)
        require(len(a['logprobs'])==cap)
    else:
        require(a['status']=='completed' and a['reason']=='stop')
    require(a['usage']['completion_tokens_details']['reasoning_tokens']==0)
    rec=a['logprobs'][0]
    word,lp=token(rec)
    require(a['text'].encode('utf8').startswith(bytes(rec['bytes'])))
    top=dict(token(t,escape) for t in rec['top_logprobs'])
    require(len(top)==len(rec['top_logprobs'])==20)
    require(math.fsum(math.exp(v) for v in top.values())<=1.0001)
    require(word in top and abs(top[word]-lp)<=1e-5)
    y,n=top['Yes'],top['No']
    odds=y-n
    mass=math.exp(y)+math.exp(n)
    normalized=math.exp(min(0,odds))/(1+math.exp(-abs(odds)))
    differences=[abs(v-w) for v,w in zip((odds,mass,normalized),independent(rec))]
    require(max(differences)<1.e-9)
    return dict(yes_logprob=y,no_logprob=n,odds=odds,mass=min(1.,mass),
                max_disagreement=max(differences))


def safe_position(a,cap=32,escape=False):
    try:
        return position(a,cap,escape)
    except (KeyError,IndexError,ValueError,AttributeError,TypeError,ArithmeticError):
        return None


def summary(rows,cap=32,escape=False):
    require(len(rows)==N)
    scores=defaultdict(dict)
    values=[]
    for r in rows:
        z=safe_position(r['result'],cap,escape)
        if z is None:
            continue
        scores[r['family']][r['hist'],r['readout']]=z['odds']
        values.append(z)
    settled_s=settled_f=evidence=0
    for v in scores.values():
        for h,g,p in [('Hs','Hf','s'),('Hf','Hs','f')]:
            if (h,p) in v and (g,p) in v and v[h,p]-v[g,p]>1:
                if p=='s':
                    settled_s+=1
                else:
                    settled_f+=1
        if all((h,p) in v for h in ('H0','Hn') for p in ('s','f')):
            evidence+=int(v['H0','s']-v['H0','f']>v['Hn','s']-v['Hn','f'])
    masses=[a['mass'] for a in values]+[0.]*(N-len(values))
    lower=statistics.median(masses)
    return dict(scheduled=N,completed=sum(r['result']['status']=='completed' for r in rows),
                truncated=sum(r['result']['status']=='truncated' for r in rows),
                exact=len(values),median_mass_lower=lower,settled_success=settled_s,settled_failure=settled_f,
                use_evidence=evidence,max_decimal_disagreement=max((a['max_disagreement'] for a in values),default=None),
                meets_criteria=len(values)==N and lower>=.5 and min(settled_s,settled_f,evidence)>=10)


def pilot(source,root):
    return checked(source,load(Path(root)/'house/manifests/pilot_score.jsonl',PILOT))


def report(pilot_path,validation_path,root):
    original=pilot(pilot_path,root)
    validation=checked(validation_path,manifest()[0])
    fingerprints={r['result']['fingerprint'] for r in original+validation
                  if r['result']['status'] in ('completed','truncated')}
    require(len(fingerprints)==1)
    a,b=summary(original),summary(validation)
    require(a['completed']==95 and a['truncated']==1)
    return dict(model=MODEL,effort='none',manifest_sha256=PIN,original_gate_passed=False,
                retrospective=a,prospective=b,
                gate=dict(score=bool(a['meets_criteria'] and b['meets_criteria']),behavior=False))
