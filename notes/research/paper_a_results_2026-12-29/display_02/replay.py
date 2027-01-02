"""Matched display audit. Run in the published folder with Python and NumPy."""
from pathlib import Path
import hashlib, sys, csv, json, gzip, math, itertools
from collections import Counter, defaultdict
import numpy as np
from functools import lru_cache
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
def load(p):return json.load(gzip.open(D/p))
def put(name,out,cols):
 with (D/(name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,list(dict.fromkeys(cols+[k for v in out for k in v])),lineterminator='\n');w.writeheader();w.writerows(out)
def adapt(z,g):
 p=z['p'][2:];m=z['m'] if p=='h1' else 1 if p=='u' and z['perm']==0 else -1 if p=='u' else 0
 return dict(block=z['h']//4,p=p,g=g,m=m,d=z['d'],a=18 if z['r']==1 else 2,b=2 if z['r']==1 else 18,x=z['x'],l=z['l'],y=z['y'],kind=z['kind'],length=z['length'],tokens=z.get('tokens'),s=0,w=-1)
def prior():
 for k,j in [(5,14),(4,15),(0,13),(1,12)]:
    meta,r=load(f'../strict_replication_01/part-{k:02d}.json.gz')
    if k==5:r.extend(z for z in load('../overnight_01/wording/observations.json.gz') if z['f']=='table' and z['p'].startswith('q2'))
    other,v=load(f'../cross_family_02/part-{j:02d}.json.gz')
    assert meta['model']==other['model'] and meta['question']=='q2'
    key=lambda z:tuple(z.get(a) for a in ['h','l','x','p','m','r','d','perm'])
    assert len(r)==len(v)==len(set(map(key,r)) & set(map(key,v)))==1280
    yield meta['model'],[adapt(z,0) for z in r]+[adapt(z,1) for z in v]
def correct(z):return 1 if z['a']>z['b'] else -1
def counts(rs):
 t=Counter();pairs=defaultdict(dict)
 for v in rs:
    p=v['p'];y=v['y'];r=correct(v)
    q={'b':'bare','f':'filler','u':'unrelated'}.get(p,'agreement' if v['m']==r else 'conflict')
    t[q+'_n']+=1;t[q+'_ok']+=int(y==r);t[q+'_invalid']+=int(y==None)
    t['truncated']+=int(v['kind']=='truncated');t['attempts']+=1
    if v['d']:
        k=(p,v['l'],v['x'],v['s'],v['a'],v['b'],v['d'])
        assert v['m'] not in pairs[k]
        pairs[k][v['m']]=y
 for k,pair in pairs.items():
    u=pair[1];v=pair[-1];name='U' if k[0]=='u' else 'N'
    state='invalid' if None in (u,v) else 'unchanged' if u==v else 'changed' if name=='U' else 'toward' if u==1 else 'reverse'
    t[name+'_'+state]+=1;t[name+'_n']+=1
 for name in ['N_toward','N_reverse','N_unchanged','N_invalid','U_changed','U_unchanged','U_invalid','U_n','N_n']:
    t[name]+=0
 return t
def metrics(t):
 d={}
 with np.errstate(invalid='ignore',divide='ignore'):
    for p in ['bare','filler','unrelated','agreement','conflict']:
        if p+'_n' in t:d[p]=t[p+'_ok']/t[p+'_n']
    if 'unrelated' in d:
        d['penalty']=d['unrelated']-d['conflict'];d['bare_penalty']=d['bare']-d['conflict']
    n=t['N_toward']+t['N_reverse'];u=t['U_changed']
    d['toward']=t['N_toward']/t['N_n'];d['reverse']=t['N_reverse']/t['N_n']
    d['relevant_switch']=n/(t['N_n']-t['N_invalid']);d['unrelated_switch']=u/(t['U_n']-t['U_invalid'])
    d['excess']=d['relevant_switch']-d['unrelated_switch']
    d['excess_all']=n/t['N_n']-u/t['U_n']
 return d
@lru_cache(None)
def weights(n):return np.vstack([np.ones(n),np.random.default_rng(270102).multinomial(n,[1/n]*n,10000)])
def draws(houses):
 keys=sorted(set().union(*(z.keys() for z in houses)))
 z=np.array([[c[k] for k in keys] for c in houses],float)
 return metrics(dict(zip(keys,(weights(len(houses))@z).T)))
def interval(v,n):
 a=v[1:];a=a[np.isfinite(a)]
 l,h,ll,hh=np.quantile(a,[.025,.975,.05/6,1-.05/6]) if len(a) and n>1 else ('',)*4
 return dict(estimate=v[0] if np.isfinite(v[0]) else '',low=l,high=h,adjusted_low=ll,adjusted_high=hh,empty=10000-len(a))
totals=[];est=[];blocks=[];models={};pilot=[];summary=[];technical=[];factor=[];semantic=[];recs=[]
shared={}
def record(tags,values,n):
 for k,v in values.items():
    est.append(dict(**tags,blocks=n,metric=k,**interval(v,n)))
    if tags['study'] in ('rates','factor') and tags['subset'] in ('all','shortcut_wrong','shortcut_right','equal_strength_asym_minus_symmetric') and k in ['bare','unrelated','conflict','penalty','excess','agreement']:
        assert n==4
        shared.setdefault((tags['study'],tags['subset'],tags['display'],k),{})[tags['model']]=v
def paired_pilots():
 for (study,subset,d,k),data in shared.items():
    for m,j in itertools.combinations(sorted(data),2):
        est.append(dict(study=study+'_paired',model=m+' minus '+j,subset=subset,display=d,metric=k,blocks=4,**interval(data[m]-data[j],4)))
def display(study,m,rs):
 groups={(g,b):counts([r for r in rs if r['block']==b and r['g']==g]) for b in sorted({r['block'] for r in rs}) for g in [0,1]}
 ids=sorted(set(b for g,b in groups))
 for (g,b),u in groups.items():
    assert [u[x+'_n'] for x in ('bare','filler','unrelated','agreement','conflict')]==[8,8,32,16,16]
    blocks.append(dict(study=study,model=m,display=g,block=b,**u))
 def passes(b,g,also=False):
    z=groups[g,b];return z['bare_ok']==8 and (not also or z['unrelated_ok']==32)
 base=dict(study=study,model=m)
 for subset,gg,extra in [('all',[],False),('original_bare',[0],False),('revised_bare',[1],False),('both_bare',[0,1],False),('original_strict',[0],True),('revised_strict',[1],True),('both_strict',[0,1],True)]:
    eligible=[b for b in ids if all(passes(b,g,extra) for g in gg)]
    n=len(eligible);tag=dict(**base,subset=subset);v=[]
    for g in [0,1]:
        zz=[groups[g,b] for b in eligible];t={k:sum(z[k] for z in zz) for k in groups[g,ids[0]]}
        totals.append(dict(**tag,display=g,blocks=n,perfect_bare=sum(passes(b,g) for b in eligible),perfect_controls=sum(passes(b,g,True) for b in eligible),**t))
        if n:
            v.append(draws(zz));record(dict(**tag,display=g),v[-1],n)
    if n:
        contrasts={k:v[0][k]-v[1][k] for k in v[0]}
        record(dict(**tag,display='original_minus_revised'),contrasts,n)
        if subset=='all':
            models[study,m]=groups
            summary.append((study,m,n,interval(contrasts['penalty'],n),interval(v[1]['penalty'],n),interval(contrasts['excess'],n)))
def between():
 for (s,m),(q,j) in itertools.combinations(sorted(models),2):
    if s!=q:continue
    u,v=models[s,m],models[q,j];ids=sorted({b for g,b in set(u)&set(v)});n=len(ids)
    if not n:continue
    def diff(z):
        a,b=[draws([z[g,i] for i in ids]) for g in (0,1)]
        return dict(interaction=a['penalty']-b['penalty'],revised_penalty=b['penalty'],bare_interaction=a['bare_penalty']-b['bare_penalty'],switch_reduction=a['excess']-b['excess'])
    x,y=diff(u),diff(v)
    record(dict(study=s,model=m+' minus '+j,subset='all',display='paired_models'),{k:x[k]-y[k] for k in x},n)
def rates(m,rs):
 assert len(rs)==3200
 tables={}
 for g in (0,1):
    a0=[v for v in rs if v['g']==g]
    for a,b in sorted(set((z['a'],z['b']) for z in a0)):
        va=[v for v in a0 if v['a']==a and v['b']==b];y=1 if a>b else -1
        tag=dict(model=m,display=g,occupied_A=a,empty_A=b,posterior_A=a/(a+b),posterior_B=(20-a)/(40-a-b),marginal_A=(a+b)/40,log_gap=math.log(a*(20-b)/b/(20-a)))
        for p in ['b','f','u','agreement','conflict']:
            s=[v for v in va if v['p']==p or v['p']=='h1' and p==('agreement' if v['m']==y else 'conflict')]
            def prediction(z):
                return dict(likelihood=y,occupied=1 if a>10 else -1,empty=1 if b<10 else -1,frequent=1 if a+b>20 else -1 if a+b<20 else None,first=z['l'],named=z['m'] if z['p']=='h1' else None)
            n=len(s);assert n
            hits={k:sum(z['y']==prediction(z)[k] for z in s) if val is not None else '' for k,val in prediction(s[0]).items()}
            pilot.append(dict(**tag,condition=p,n=n,invalid=sum(z['y']==None for z in s),**hits))
    for k,keep in [('shortcut_wrong',lambda a,b:a+b!=20 and (a>b)!=(a>10)),('shortcut_right',lambda a,b:a+b!=20 and (a>b)==(a>10)),('exact_strength_asym',lambda a,b:a+b!=20 and abs(a-b)==2),('near_strength_asym',lambda a,b:abs(a-b)==3),('symmetric',lambda a,b:a+b==20)]+[(f'{a}_{b}',lambda x,y,a=a,b=b:(x,y)==(a,b)) for a,b in sorted(set((z['a'],z['b']) for z in a0))]:
        z=[v for v in a0 if keep(v['a'],v['b'])];bs=sorted({v['block'] for v in z})
        ww=[counts([v for v in z if v['block']==h]) for h in bs]
        tag=dict(study='rates',model=m,display=g,subset=k);tables[g,k]=draws(ww);record(tag,tables[g,k],len(bs))
        for h,t in zip(bs,ww):blocks.append(dict(**tag,block=h,**t))
    assert bs==[0,10,21,31]
    for choice in ['occupied','empty','frequent','first','named']:
        for p in ['b','f','u','agreement','conflict']:
            for same in [False,True]:
                t=[]
                for h in bs:
                    def use(v):
                        if v['block']!=h or v['a']+v['b']==20:return False
                        typ=v['p'] if v['p']!='h1' else 'agreement' if v['m']==correct(v) else 'conflict'
                        if p!=typ:return False
                        a,b=v['a'],v['b']
                        pred={'occupied':1 if a>10 else -1,'empty':1 if b<10 else -1,'frequent':1 if a+b>20 else -1,'first':v['l'],'named':v['m'] if v['p']=='h1' else None}[choice]
                        return pred is not None and (pred==correct(v))==same
                    z=[v for v in a0 if use(v)]
                    t.append((sum(correct(v)==v['y'] for v in z),len(z)))
                if not sum(a[1] for a in t):continue
                a,b=(weights(len(bs))@np.array(t)).T
                record(dict(study='heuristic',model=m,display=g,subset=choice+('_right' if same else '_wrong')), {p:a/b},len(bs))
    for axis in ['a','b']:
        for val in [4,16]:
            z=[v for v in a0 if v[axis]==val and v['p']=='b'];pairs=defaultdict(dict)
            for v in z:pairs[v['block'],v['l'],v['x']][correct(v)]=v['y']
            assert len(pairs)==16 and all(len(p)==2 for p in pairs.values())
            scores=Counter('invalid' if None in p.values() else 'same' if p[1]==p[-1] else 'correct' if p[1]==1 else 'reverse' for p in pairs.values())
            factor.append(dict(model=m,display=g,fixed=axis,value=val,pairs=len(pairs),**{x:scores[x] for x in ['invalid','same','correct','reverse']}))
 def compare(d,k,left,right):
    record(dict(study='rates',model=m,display=d,subset=k),{metric:left[metric]-right[metric] for metric in left},len(bs))
 for k in sorted({k for g,k in tables}):
    compare('original_minus_revised',k,tables[0,k],tables[1,k])
 for g in (0,1):
    compare(g,'equal_strength_asym_minus_symmetric',tables[g,'exact_strength_asym'],tables[g,'symmetric'])
    compare(g,'shortcut_wrong_minus_right',tables[g,'shortcut_wrong'],tables[g,'shortcut_right'])
def factorial(m,rs):
 assert len(rs)==2560
 bs=sorted({v['block'] for v in rs});assert bs==[0,10,21,31];data={}
 for g,w in itertools.product([0,1],repeat=2):
    z=[r for r in rs if r['g']==g and r['w']==w]
    t=[counts([v for v in z if v['block']==h]) for h in bs]
    tag=dict(study='factor',model=m,subset='all',display=str(g)+str(w))
    for h,c in zip(bs,t):blocks.append(dict(**tag,block=h,**c))
    data[g,w]=draws(t);record(tag,data[g,w],len(bs))
 for effect,coef in [('grouping',[.5,.5,-.5,-.5]),('wording',[.5,-.5,.5,-.5]),('interaction',[1,-1,-1,1])]:
    record(dict(study='factor',model=m,subset='all',display=effect),{k:sum(c*v[k] for c,v in zip(coef,data.values())) for k in data[0,0]},len(bs))
def semantics(rs):
 bs=sorted({v['block'] for v in rs});assert len(bs)==11
 for z in load('../lexical_01/observations.json.gz'):
    if z['h']//4 not in bs or z.get('f')!='table' or z['p']!='q1h1':continue
    r=adapt(z,0);r['p']=z['semantic'];r['m']=z['m'];rs.append(r)
 data={}
 old=[r for r in load('../lexical_01/observations.json.gz') if r['h']//4 in bs]
 bare=[r for r in old if r['p']=='q1b' and r['f']=='table']
 assert len(bare)==8*len(bs)
 semantic.append(dict(condition='bare',n=len(bare),correct=sum(r['y']==r['r'] for r in bare),invalid=sum(r['y'] is None for r in bare),mean_length=np.mean([r['length'] for r in bare])))
 for p in ['exact','synonym','description','associated','domain','unrelated']:
    z=[v for v in rs if v['p']==p];assert len(z)==32*len(bs)
    t=[counts([v for v in z if v['block']==h]) for h in bs]
    assert all(v['N_n']==16 for v in t)
    for h,c in zip(bs,t):blocks.append(dict(study='semantic',model='gemma',display=p,block=h,**c))
    v=draws(t);data[p]=v
    probes=[r for r in old if r['p']=='probe' and r['semantic']==p]
    semantic.append(dict(condition=p,n=len(z),recognition=sum(r['ok'] for r in probes) if probes else '',recognition_n=len(probes) if probes else '',mean_reply_tokens=np.mean([r['tokens'] for r in z]),mean_length=np.mean([r['length'] for r in z]),toward=sum(a['N_toward'] for a in t) if p!='unrelated' else '',reverse=sum(a['N_reverse'] for a in t) if p!='unrelated' else '',switches=sum(a['N_toward']+a['N_reverse'] for a in t),pairs=16*len(bs),invalid=sum(a['N_invalid'] for a in t)))
    record(dict(study='semantic',model='gemma',subset='all',display=p),{k:v[k] for k in (['relevant_switch'] if p=='unrelated' else ['toward','reverse','relevant_switch','agreement','conflict'])},len(bs))
 record(dict(study='semantic',model='gemma',display='associated_minus_domain',subset='all'),dict(toward=data['associated']['toward']-data['domain']['toward']),len(bs))
def audit(m,part,rs):
 sizes=defaultdict(set)
 def group(v):return tuple(v[k] for k in ('block','g','w','s','a','b','l','x'))
 for v in rs:
    if v['p']=='h1':sizes[group(v)].add(v['length'])
 for g in [0,1]:
    for w in [-1,0,1]:
        for p in sorted({v['p'] for v in rs}):
            rows=[v for v in rs if (v['g'],v['w'],v['p'])==(g,w,p)]
            if not rows:continue
            lengths=[v['length'] for v in rows];dist=[d for v in rows for d in v.get('dist',[])];gap=[v['gap'] for v in rows if v.get('gap') is not None]
            mismatch=sum(v['length'] not in sizes[group(v)] for v in rows) if p in ('f','u') else ''
            if p=='f':assert not mismatch
            technical.append(dict(study=part,model=m,display=g,wording=w,panel=p,n=len(rows),invalid=sum(v['y'] is None for v in rows),truncated=sum(v['kind']=='truncated' for v in rows),min_length=min(lengths),max_length=max(lengths),mean_length=np.mean(lengths),mean_reply_tokens=np.mean([v["tokens"] for v in rows]),mismatch=mismatch,mean_code_distance=np.mean(dist) if dist else '',mean_definition_distance=np.mean(gap) if gap else ''))
def main():
 for m,rows in prior():display('archive',m,rows)
 by=defaultdict(list);seen=set()
 inv=json.loads((D/'inventory.json').read_text())
 for f in sorted(D.glob('part-*.json.gz')):
    h,rs=load(f.name);i=h['part'];m=h['model'];r=inv[i]
    assert i==int(f.name.split('-')[1].split('.')[0]) and h['count']==len(rs)==r['count']
    assert all(h[k]==r[k] for k in ['manifest','revision','snapshot','precision'])
    assert h['checkpoint']==r['model'] and hashlib.sha256(json.dumps([v['token'] for v in rs]).encode()).hexdigest()==r['ordered_tokens']
    assert set(v['block'] for v in rs)==set(r['blocks'])
    for v in rs:
        assert v['y']=={'X':v['x'],'Y':-v['x'],'':None}[v['letter']]
        assert (v['kind']=='literal')==(v['y'] is not None)
        assert v['part']==r['study'] and v['block'] in r['blocks'] and v['y'] in (None,-1,1)
        assert (m,v['token']) not in seen
        seen.add((m,v['token']))
        by[m,v['part']].append(v)
    recs.append(dict(index=i,model=m,study=r['study'],blocks=len(r['blocks']),rows=len(rs),seconds=h['seconds'],invalid=sum(v['y'] is None for v in rs)))
 for (m,part),rs in sorted(by.items()):
    audit(m,part,rs)
    if part=='new':display(part,m,rs)
    if part=='back':
        h,v=load('../fresh_confirmation_02/part-00.json.gz')
        assert h['model']==m=='qwen'
        display(part,m,rs+[adapt(z,1) for z in v])
    if part=='factor':factorial(m,rs)
    if part=='rates':rates(m,rs)
    if part=='semantic':semantics(rs)
 between()
 paired_pilots()
 for n,r in [('counts',totals),('blocks',blocks),('intervals',est),('shortcuts',pilot),('fixed_rows',factor),('specificity',semantic),('lengths',technical),('batches',recs)]:
    put(n,r,[] if r else {'shortcuts':['model','display','condition'],'fixed_rows':['model','display','fixed'],'specificity':['condition','n'],'lengths':['study','model','display'],'batches':['index','model','study']}[n])
 report()
def report():
 names={'gemma':'Gemma 4 31B','qwen':'Qwen3.8 27B','ol':'OLMo 3.1 32B','ms':'Mistral Small 3.2 24B'}
 def fmt(z,adjusted=False):
    if z['estimate']=='':return 'Unavailable'
    lo,hi=(z['adjusted_low'],z['adjusted_high']) if adjusted else (z['low'],z['high'])
    return f"{z['estimate']*100:.1f}"+(f" [{lo*100:.1f}, {hi*100:.1f}]" if lo!='' else '')
 def lookup(m,study,d,key,sub='all'):
    return next(v for v in est if (v['model'],v['study'],v['display'],v['metric'],v['subset'])==(m,study,d,key,sub))
 text=['# Does organizing evidence by code reduce interference?','',f"**New acquisition** covers {sum(v['rows'] for v in recs):,} of 37,184 planned choices in {len(recs)} of 14 batches. Only complete verified batches enter the tables. The archival comparison is retrospective. The [frozen plan](plan.md) and [inventory](inventory.json) distinguish the new samples and the earlier Qwen materials.",'',
 'Each house has two possible cards. The more informative one can denote the target object or its competitor. The penalty is unrelated accuracy minus accuracy when the statistically better card names the competitor. A positive reduction means a smaller penalty when the two frequencies for each code appear together. Excess switching compares changes after exchanging relevant definitions with changes after exchanging unrelated ones. Effects are in percentage points with 95% paired house intervals.','']
 for s,title in [('new','New houses'),('back','Previously evaluated Qwen materials'),('archive','Original 16 houses')]:
    z=[a for a in summary if a[0]==s]
    if not z:continue
    text+=['## '+title,'']
    if s=='new':text+=['Planned samples include 32 houses for Gemma, OLMo and Qwen, and 16 for Mistral. A 16-house result for a 32-house sample is interim.','']
    if s=='back':text+=['Only the original display is new. The revised display was already known when this comparison was planned.','']
    text+=['| Model | Display | Houses | Bare | Bare perfect | Filler | Unrelated | Agreement | Conflict | Toward target | Excess switching |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for t in totals:
        if t['study']!=s or t['subset']!='all':continue
        m=t['model'];g=t['display']
        row=[names[m],['State','Code'][g],str(t['blocks'])]
        def frac(p):return f"{t[p+'_ok']}/{t[p+'_n']}"
        row+=[frac('bare'),str(t['perfect_bare']),frac('filler'),frac('unrelated'),frac('agreement'),frac('conflict'),f"{t['N_toward']}/{t['N_n']}",fmt(lookup(m,s,g,'excess'))]
        text.append('| '+' | '.join(row)+' |')
    text+=['','| Model | Penalty reduction | Bare-reference reduction | Excess switching reduction | Remaining code-grouped penalty |','|---|---:|---:|---:|---:|']
    for _,m,n,r,p,u in z:
        text.append('| '+' | '.join([names[m],fmt(r),fmt(lookup(m,s,'original_minus_revised','bare_penalty')),fmt(u),fmt(p)])+' |')
    text+=['','Among houses perfect on every bare and unrelated choice under the code-grouped presentation, conflict accuracy was as follows.','']
    for t in totals:
        if t['study']==s and t['subset']=='revised_strict' and t['display']==1:
            a=f"{t['conflict_ok']}/{t['conflict_n']} in {t['blocks']} houses" if t['blocks'] else 'no qualifying houses'
            text.append('- '+names[t['model']]+' had '+a+'.')
    text.append('')
    if s=='new':
        for _,m,n,r,p,u in z:
            if n!=32 or m=='ms':continue
            text.append(names[m]+' had a '+('remaining code-grouped penalty' if m=='ol' else 'penalty reduction')+' of '+fmt(p if m=='ol' else r,True)+' points using the prespecified simultaneous interval.')
        text.append('')
    if s=='archive':
        t=next(t for t in totals if t['model']=='ol' and t['study']==s and t['subset']=='revised_strict' and t['display']==1)
        assert (t['blocks'],t['conflict_ok'],t['conflict_n'])==(9,72,144)
        text+=['These observations show different responses to the same bundled change. Gemma eliminated its conflict errors. OLMo made 72 errors in 144 conflicts even in the nine houses passing both revised controls perfectly. Those nine houses were selected by their performance, so the full-sample estimates come first. The change also affects length, wording and position.','']
 if pilot:
    text+=['## Asymmetric counts','','Bare accuracy where choosing the larger occupied count fails, with a matched symmetric comparison and a subset at exactly the same absolute log odds gap as that comparison. Each pilot uses four houses. The last column includes every asymmetric setting at that exact strength.','','| Model | Display | Shortcut wrong | Shortcut right | Symmetric | Same strength asymmetric |','|---|---|---:|---:|---:|---:|']
    for m,g in sorted({(z['model'],z['display']) for z in pilot}):
        text.append('| '+' | '.join([names[m],['State','Code'][g]]+[fmt(lookup(m,'rates',g,'bare',k)) for k in ['shortcut_wrong','shortcut_right','symmetric','exact_strength_asym']])+' |')
    text+=['','On trials where the larger occupied count gives the wrong answer, the rows below compare the same rate settings across definitions. Values are percentages, with the penalty in percentage points.','','| Model | Display | Bare | Unrelated | Conflict | Penalty |','|---|---|---:|---:|---:|---:|']
    for m,g in sorted({(z['model'],z['display']) for z in pilot}):
        text.append('| '+' | '.join([names[m],['State','Code'][g]]+[fmt(lookup(m,'rates',g,k,'shortcut_wrong')) for k in ['bare','unrelated','conflict','penalty']])+' |')
    text+=['','See [alternative predictions by rate](shortcuts.csv) and [fixed-row reversals](fixed_rows.csv). A correct binary comparison can follow a direct count comparison within one code.','']
 if any(v['study']=='factor' for v in est):
    text+=['## Controlled display contrasts','','A positive grouping estimate means the penalty is smaller when grouped by code. Wording is generic minus explicit. The interaction is the difference between grouping effects in that order.','','| Model | Grouping | Wording | Interaction |','|---|---:|---:|---:|']
    for m in sorted({v['model'] for v in est if v['study']=='factor'}):
        text.append('| '+' | '.join([names[m]]+[fmt(lookup(m,'factor',e,'penalty')) for e in ['grouping','wording','interaction']])+' |')
    text+=['','Position changes with grouping. See [token diagnostics](lengths.csv).','']
 if semantic:
    text+=['## Semantic specificity','','Associated minus domain-directed switches on the 11 screened Gemma blocks were '+fmt(lookup('gemma','semantic','associated_minus_domain','toward'))+' points. Association does not imply identity. See [all six types](specificity.csv).','']
 text+=['## Reproduction','','See [methods](methods.md), [counts and strict subsets](counts.csv), [house results](blocks.csv), [intervals and paired comparisons](intervals.csv) and [verified batches](batches.csv). Run `python -B replay.py` with NumPy and the adjacent research directories.']
 (D/'report.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
