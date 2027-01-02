"""Paired responses and block intervals. Run from the released directory with NumPy."""
import sys,importlib.util,itertools,json,gzip,csv
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
R=D.parent
out=defaultdict(list);panels={};comparisons=defaultdict(dict)
def save(n,records):
 with (D/(n+'.csv')).open('w') as f:
    w=csv.DictWriter(f,list(dict.fromkeys(k for r in records for k in r)),lineterminator='\n');w.writeheader();w.writerows(records)
def prep(z):
 p=z['p'][2:];m=z['m'] if p=='h1' else (1 if z['perm']==0 else -1) if p=='u' else 0
 return (int(z['h'])//4,z['f'],z['l'],z['x'],p,z['d'] if m else 0,m,z['r'])
def add(m,q,mode,rs):
 cells={prep(z):z['y'] for z in rs}
 assert len(cells)==len(rs) and all(v in (-1,1,None) for v in cells.values()),(m,q,mode,len(cells),len(rs))
 assert (m,q,mode) not in panels
 panels[m,q,mode]=cells
sign=(-1,1)
def block(c,b,formats):
 z=Counter()
 for f,l,x in itertools.product(formats,sign,sign):
    def get(p,d,m,r):return c[b,f,l,x,p,d,m,r]
    def pair(k,a,y,signed=True):
        z[k+'_n']+=1
        if None in (a,y):state='invalid'
        elif a==y:state='same'
        elif not signed:state='change'
        elif a==1:state='positive'
        else:state='negative'
        z[k+'_'+state]+=1
    for p,k in [('b','bare'),('f','filler'),('u','unrelated'),('h1','relevant')]:
        for d in (sign if p in ['u','h1'] else (0,)):
            square=[]
            for m in (sign if d else (0,)):
                seq=[get(p,d,m,r) for r in (1,-1)]
                pair('E_'+k,*seq)
                for r,y in zip((1,-1),seq):
                    z[k+'_n']+=1;z[k+'_ok']+=int(y==r);z[k+'_invalid']+=int(y is None)
                    if p=='h1':
                        a='agreement' if m==r else 'conflict';z[a+'_n']+=1;z[a+'_ok']+=int(y==r);z[a+'_invalid']+=int(y is None)
                        square.append((m,r,y))
            if d:
                for r in sign:pair('N' if p=='h1' else 'U',get(p,d,1,r),get(p,d,-1,r),p=='h1')
            if square:
                z['square_n']+=1
                if any(y is None for m,r,y in square):z['square_invalid']+=1;continue
                z['complete']+=1
                for k,fn in [('beta_E',lambda m,r:r),('beta_N',lambda m,r:m),('beta_0',lambda m,r:1),('beta_EN',lambda m,r:m*r)]:
                    z[k]+=sum(fn(m,r)*y for m,r,y in square)/4
                for m in sign:z['sq_E']+=(get(p,d,m,1)-get(p,d,m,-1))/4
                for r in sign:z['sq_N']+=(get(p,d,1,r)-get(p,d,-1,r))/4
 assert z['sq_E']==z['beta_E'] and z['sq_N']==z['beta_N']
 for k in ['E_bare','E_filler','E_unrelated','E_relevant','N','U']:
    states=['same','invalid']+(['change'] if k=='U' else ['positive','negative'])
    for j in states:z[k+'_'+j]+=0
    assert sum(z[k+'_'+j] for j in states)==z[k+'_n']
 for k in ('square_invalid','complete','beta_E','beta_N','beta_0','beta_EN'):z[k]+=0
 z['qualified']=int(z['bare_ok']==z['bare_n']);z['perfect_controls']=int(z['qualified'] and z['unrelated_ok']==z['unrelated_n'])
 z['all_relevant']=int(z['relevant_ok']==z['relevant_n'])
 return z
def metrics(v):
 d={}
 with np.errstate(invalid='ignore',divide='ignore'):
    for k in ['bare','filler','unrelated','relevant','agreement','conflict']:d[k]=v[k+'_ok']/v[k+'_n']
    for k in ['E_bare','E_filler','E_unrelated','E_relevant','N']:
        a,b=v[k+'_positive'],v[k+'_negative'];n=v[k+'_n']
        d[k]=(a-b)/n;d[k+'_among_changes']=a/(a+b)
        d[k+'_complete']=(a-b)/(n-v[k+'_invalid'])
    for k in ['beta_E','beta_N','beta_0','beta_EN']:d[k]=v[k]/v['complete']
    u=v['U_change'];s=v['N_positive']+v['N_negative']
    d['U']=u/(v['U_n']-v['U_invalid']);d['U_all']=u/v['U_n']
    d['excess']=s/(v['N_n']-v['N_invalid'])-d['U'];d['excess_all']=s/v['N_n']-d['U_all']
    d['delta_E']=d['E_unrelated']-d['E_relevant'];d['balance']=d['N']-d['E_relevant']
    d['control_gap']=d['unrelated']-d['conflict']
 return d
def sample(z):
 n=len(z);keys=list(z[0]);a=np.array([[b[k] for k in keys] for b in z],float)
 weights=np.random.default_rng(291529).multinomial(n,[1/n]*n,10000)
 return metrics(dict(zip(keys,np.vstack([a.sum(0),weights@a,a]).T)))
def interval(a,n):
 x=a[1:10001];x=x[np.isfinite(x)];v=a[10001:];v=v[np.isfinite(v)]
 lo,hi=np.quantile(x,[.025,.975]) if len(x) and n>1 and len(v)>1 else ('','')
 return dict(mean=a[0] if np.isfinite(a[0]) else '',low=lo,high=hi,empty=10000-len(x),informative_blocks=len(v),minimum=min(v) if len(v) else '',maximum=max(v) if len(v) else '')
def compute():
 for (m,q,mode),c in sorted(panels.items()):
    forms=sorted(set(k[1] for k in c));bs=sorted(set(k[0] for k in c))
    for form in forms+(['both'] if len(forms)>1 else []):
        tags=dict(model=m,question=q,mode=mode,format=form)
        allblocks=[block(c,b,forms if form=='both' else [form]) for b in bs]
        for b,z in zip(bs,allblocks):out['blocks'].append(dict(**tags,block=b,**z))
        for sub in ['all','qualified','perfect_controls']:
            zz=[z for z in allblocks if sub=='all' or z[sub]]
            tag=dict(**tags,subset=sub,blocks=len(zz))
            totals={k:sum(z[k] for z in zz) for k in zz[0]} if zz else {}
            out['counts'].append(dict(**tag,**totals))
            if not zz:continue
            estimates=sample(zz)
            for k,v in estimates.items():out['intervals'].append(dict(**tag,metric=k,**interval(v,len(zz))))
            if sub=='all':comparisons[q,mode,form,tuple(bs)][m]=estimates
 for (q,mode,f,bs),mm in comparisons.items():
    for a,b in itertools.combinations(sorted(mm),2):
        for k in ['balance','E_bare','N','delta_E','excess']:
            out['between'].append(dict(first=a,second=b,question=q,mode=mode,format=f,blocks=len(bs),metric=k,**interval(mm[a][k]-mm[b][k],len(bs))))
 for k,rs in out.items():save(k,rs)
def assess(rs):
 assert len(rs)==1280 and len(set(z['token'] for z in rs))==1280
 add('qwen','simplified fresh','immediate',rs)
 c=next(iter(panels.values()))
 blocks=[block(c,b,['table']) for b in range(16)]
 qualified=[z for z in blocks if z['qualified']]
 n=len(qualified)
 result=dict(bare=sum(v['bare_ok'] for v in blocks),qualified=n,launch=False)
 if n>=2:
    M=sample(qualified)
    result.update(unrelated=float(M['unrelated'][0]),positive=sum(v['N_positive'] for v in qualified),negative=sum(v['N_negative'] for v in qualified))
    for k in ('control_gap','excess'):
        result[k]=interval(M[k],n)['low']
    result['launch']=bool(result['bare']>=116 and n>=8 and result['unrelated']>=.9 and all(result[k]!='' and result[k]>0 for k in ('control_gap','excess')) and result['positive']>result['negative'])
 return result
if __name__=='__main__':
 meta,rows=json.load(gzip.open(D/'part-00.json.gz'))
 assert meta['model']=='qwen' and all(z['part']=='fresh' for z in rows)
 result=assess(rows);compute()
 text=['# Does the simpler display replicate on fresh Qwen scenarios?','','This test uses 16 different houses and code pairs, outside development and the original evaluation. The materials appeared in earlier Gemma work. Qwen3.8 27B made 1,280 greedy choices in FP32 with reasoning disabled. Missing and invalid answers count as errors. Qualification requires eight correct bare choices. The last row additionally requires all 32 unrelated choices to be correct.','','| Sample | Houses | Bare | Filler | Unrelated | Agreement | Conflict | Directed switches | Unrelated minus conflict | Excess switching |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for z,name in zip(out['counts'],['All','Bare perfect','Bare and unrelated perfect']):
    def show(k):
        i=next((v for v in out['intervals'] if v['subset']==z['subset'] and v['metric']==k),None)
        if not i or i['mean']=='':return 'Unavailable'
        return f"{100*i['mean']:.1f}"+(f" [{100*i['low']:.1f}, {100*i['high']:.1f}]" if i['low']!='' else '')
    cells=[name,str(z['blocks'])]
    if z['blocks']:
        cells += [str(z[k+'_ok'])+'/'+str(z[k+'_n']) for k in ['bare','filler','unrelated','agreement','conflict']]
        cells += [str(z['N_positive'])+'/'+str(z['N_n']),show('control_gap'),show('excess')]
    else:cells+=['—']*8
    text.append('| '+' | '.join(cells)+' |')
 text+=['','The primary comparison is unrelated accuracy minus conflict accuracy among bare-perfect houses. Gaps are in percentage points with 95% intervals from 10,000 resamples of intact houses. Excess switching compares complete relevant and unrelated exchanges. Directed switches follow the named target in both mappings. Intervals describe variation across the sampled houses only.','','The new sample '+('meets' if result['launch'] else 'does not meet')+' the same combined criteria that triggered confirmation. See the [plan](plan.md), [methods](methods.md), [counts](counts.csv), [intervals](intervals.csv), [house results](blocks.csv), [anonymous outcomes](part-00.json.gz) and [original evaluation](../cross_family_02/report.md). Run `python -B replay.py` here with NumPy.']
 (D/'report.md').write_text('\n'.join(text)+'\n')
