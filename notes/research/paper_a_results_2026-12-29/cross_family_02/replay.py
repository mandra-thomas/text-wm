"""Paired responses and block intervals. Run from the released directory with NumPy."""
import sys,importlib.util,itertools,json,gzip,csv
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
R=D.parent
def module(path):
 s=importlib.util.spec_from_file_location('prior',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=module(R/'strict_01/replay.py')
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
def prior():
 for m,s,mode,vs in old.sources():
    if mode!='immediate' or s!='original' or m not in ['ms','ol','qwen','gemma','DeepSeek-V4-Pro']:continue
    add(m,'explicit','immediate',[v for v in vs if v['p'] in ('q1b','q1f','q1u','q1h1')])
 for f in sorted((R/'strict_replication_01').glob('part-*.json.gz')):
    t,vs=json.load(gzip.open(f));m,q=t['model'],t['question']
    if m=='gemma':vs.extend(x for x in old.obs('overnight_01/wording') if x['p'].startswith(q) and x['f']=='table')
    add(m,{'q2':'presence','q4':'confidence'}[q],'immediate',vs)
 add('gemma','fresh explicit','immediate',json.load(gzip.open(R/'fresh_controls_02/observations.json.gz')))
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
def fresh():
 groups=defaultdict(list);tokens=set()
 for f in sorted(D.glob('part-*.json.gz')):
    meta,rs=json.load(gzip.open(f));m=meta['model']
    assert meta['count']==len(rs)
    for z in rs:
        k=m,z['token'];assert k not in tokens;tokens.add(k)
        groups[m,z['part']].append(z)
 for (m,k),rs in sorted(groups.items()):
    bs=sorted(set(z['h']//4 for z in rs))
    avg=lambda key:np.mean([z[key] for z in rs if z[key] is not None]) if any(z[key] is not None for z in rs) else ''
    state=Counter(z['kind'] for z in rs)
    out['lengths'].append(dict(model=m,mode=k,blocks=len(bs),trials=len(rs),**{s:state[s] for s in ('literal','marked','truncated','malformed','unresolved')},prefix=sum(z['prefix'] for z in rs),tokens=avg('tokens'),median=np.median([z['tokens'] for z in rs]),p90=np.quantile([z['tokens'] for z in rs],.9),visible=avg('visible_count'),visible_n=sum(z['visible_count'] is not None for z in rs),native_prefix=avg('native_prefix'),native_n=sum(z['native_prefix'] is not None for z in rs),seconds=avg('seconds'),mass=avg('mass')))
    if k in ('dev','presence','simple'):
        by=defaultdict(list)
        for z in rs:by[z['h'],z['l'],z['x']].append(z)
        assert len(rs)==len(bs)*8 and all(len(a)==2 for a in by.values())
        ok=lambda z:z['y']==z['r']
        out['screens'].append(dict(model=m,display=k,blocks=len(bs),trials=len(rs),correct=sum(map(ok,rs)),perfect=sum(all(ok(z) for z in rs if z['h']//4==b) for b in bs),reversals=sum(all(map(ok,w)) for w in by.values()),invalid=sum(z['y'] is None for z in rs)))
    elif k=='eval':add(m,'simplified','immediate',rs)
    else:
        assert len(rs)==80*len(bs)
        tag='pilot' if k!='native' else 'native subset'
        for rule in ['literal','final']:
            add(m,tag,k+' '+rule,[dict(z,y=z['y' if rule=='literal' else 'final']) for z in rs])
        base=panels[m,'explicit','immediate'];panels[m,tag,'immediate']={i:v for i,v in base.items() if i[0] in bs and i[1]=='table'}
 for (m,q,k),c in list(panels.items()):
    if q!='native subset' or k!='immediate':continue
    for which in ['justify','calculate']:
        for rule in ['literal','final']:
            mode=which+' '+rule
            if (m,'pilot',mode) in panels:panels[m,q,mode]={i:v for i,v in panels[m,'pilot',mode].items() if i in c}
 for (m,q,k),c in list(panels.items()):
    if q not in ('pilot','native subset') or k=='immediate':continue
    for ref in ['immediate','justify '+k.split()[-1]]:
        if ref==k or (m,q,ref) not in panels:continue
        b=panels[m,q,ref];assert set(c)==set(b)
        ix=sorted({i[0] for i in c})
        z=np.array([np.mean([int(c[i]==i[-1])-int(b[i]==i[-1]) for i in c if i[0]==j and i[4]=='h1' and i[-1]!=i[-2]]) for j in ix])
        v=np.random.default_rng(291529).multinomial(len(ix),[1/len(ix)]*len(ix),10000)@z/len(ix)
        out['recovery'].append(dict(model=m,sample=q,mode=k,reference=ref,blocks=len(ix),**interval(np.r_[z.mean(),v,z],len(ix))))
def report():
 labels={'qwen':'Qwen3.8 27B','ol':'OLMo 3.1 32B','ms':'Mistral Small 3.2 24B','gemma':'Gemma 4 31B','DeepSeek-V4-Pro':'DeepSeek V4 Pro','ll':'Llama 3.3 70B'}
 text=['# When do definitions override statistical evidence?','',
 'The presence comparison is the main retrospective test. Each of 16 houses has a distinct pair of codes. Gemma got all 128 bare choices correct, 488 of 512 unrelated choices correct and 6 of 256 conflicts correct. In seven houses every bare and unrelated answer was correct. In those same houses just 3 of 112 conflicts were correct. Qwen followed the target in all 256 exchanges but answered 92 of 128 bare choices correctly. Neither Qwen, Mistral Small nor OLMo qualified a single house on presence. Their directional switching does not establish the same loss of demonstrated competence.','',
 '## Matched table choices','','All attempts are included in accuracy. A house qualifies only after all eight bare choices are correct. Directed switches follow the target under both assignments at fixed evidence. Excess is the difference between any relevant and any unrelated switching among complete pairs, in percentage points with a 95% paired block interval. Each row uses one model and one wording. Missing panels are unobserved. The explicit question asks for pickup probability. The fresh explicit panel uses 32 separate houses.','',
 '| Question | Model | Bare | Qualified | Filler | Unrelated | Agreement | Conflict | Directed | Excess [95% interval] |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for q in ['presence','simplified','confidence','explicit','fresh explicit','pilot','native subset']:
    for t in out['counts']:
        if t['format']!='table' or t['question']!=q or t['subset']!='all' or 'literal' in t['mode']:continue
        def frac(k):return f"{t[k+'_ok']}/{t[k+'_n']}"
        v=next(v for v in out['intervals'] if v['metric']=='excess' and all(v[k]==t[k] for k in ('model','mode','format','question','subset')))
        ci='unavailable' if v['low']=='' else f"{v['mean']*100:.1f} [{v['low']*100:.1f}, {v['high']*100:.1f}]"
        row=[q if q not in ['pilot','native subset'] else q+' '+t['mode'],labels[t['model']],frac('bare'),f"{t['qualified']}/{t['blocks']}",frac('filler'),frac('unrelated'),frac('agreement'),frac('conflict'),f"{t['N_positive']}/{t['N_n']}",ci]
        text.append('| '+' | '.join(row)+' |')
 text+=['','## Evidence reversals and interpretation','','Across both formats of the original explicit question, Qwen correctly reversed on 36 of 128 bare pairs, reversed incorrectly on zero and kept its choice on 92. OLMo reversed correctly on 44, incorrectly on two and stayed on 82. Conditional on changing, correct direction was 36/36 for Qwen and 44/46 for OLMo. The block intervals were 100–100% and 90.2–100%. The first is a degenerate empirical interval. Net evidence responsiveness per attempt was 28.1% [23.4, 32.8] and 32.8% [25.0, 39.8]. Changes are often informative, yet most presentations elicit no reversal. These comparisons alone cannot identify how the model reasons.','',
 'On relevant definitions, consider net referential responsiveness minus net evidence responsiveness. Across the two explicit formats, Qwen exceeded OLMo on this balance by 28.3 points [18.2, 38.5]. Gemma exceeded Qwen by 3.3 points [−2.9, 9.6]. These paired contrasts are exploratory, with no multiplicity correction. Invalid pairs contribute zero to signed all-attempt measures. Compare complete-pair estimates when response coverage differs.','',
 '## New acquisition','','The [prospective plan](plan.md) separates bare development, independent evaluation, the larger-checkpoint screen and the intermediate pilot. A missing batch contributes no observations. A development choice is never counted as an evaluation choice. Full simplified coverage requires four 1,280-choice panels. The pilot uses four blocks per family and visible instruction, with two reserved for Qwen native reasoning. Each visible instruction is compared to the same archived immediate choices.','','| Model | Bare screen | Correct | Perfect houses | Correct reversals | Invalid |','|---|---|---:|---:|---:|---:|']
 for t in out['screens']:
    text.append(f"| {labels[t['model']]} | {t['display']} | {t['correct']}/{t['trials']} | {t['perfect']}/{t['blocks']} | {t['reversals']}/{t['trials']//2} | {t['invalid']} |")
 if not out['screens']:text.append('| Pending | | | | | |')
 text+=['','Development uses only the last four fresh houses. Presence and simple screens use 16 original houses. The pilot analysis has both literal and recoverable final scoring. A final answer can be recovered from a terminated reply ending with one exact marked line. Text before a marker need not respect the request. See [the Gemma reference](../intermediate_01/report.md). A request for no explanation often produced substantial preceding text. Lengths exclude the stop token from visible counts, and separate native prefix lengths where a validated boundary exists. Missing lengths remain unavailable.','',
 'See [methods and algebra](methods.md), [pair counts](counts.csv), [individual blocks](blocks.csv), [intervals](intervals.csv), [between-model comparisons](between.csv), [screens](screens.csv), [lengths and validity](lengths.csv) and [matched conflict recovery](recovery.csv). Run `python -B replay.py` here with NumPy and the adjacent archive. Each new compressed part contains a numeric receipt and anonymous choices. Reused observations come from [the strict audit](../strict_01/report.md), [the matched extension](../strict_replication_01/report.md) and [fresh controls](../fresh_controls_02/report.md).']
 (D/'report.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':
 prior();fresh();compute()
 for k,head in [('screens','model,display,blocks,trials,correct,perfect,reversals,invalid'),('lengths','model,mode,blocks,trials'),('recovery','model,sample,mode,reference,blocks,mean,low,high')]:
    if not out[k]:(D/(k+'.csv')).write_text(head+'\n')
 report()
