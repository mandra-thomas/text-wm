"""Replay the eight-house paired pilot on both checkpoints, including ties and missing outcomes."""
from pathlib import Path
import gzip,json,itertools,collections as c
import numpy as np
root=Path(__file__).resolve().parent
def score(lp):return round(round(lp[0],6)*1e6)-round(round(lp[1],6)*1e6)
def info(d):
 return {k:dict(mean=float(np.mean(a)),n=len(a),omit=[float(np.mean(a[:j]+a[j+1:])) for j in range(len(a))] if len(a)>1 else []) for k,a in d.items() if a}
def differences(rows,first,second):
 t=c.defaultdict(list)
 for k,a in rows.items():
    if k[0]!=first or (second,*k[1:]) not in rows:continue
    b=rows[second,*k[1:]]
    for metric in a.keys()&b.keys():t['/'.join([k[2],metric])].append(b[metric]-a[metric])
 return info(t)
def analyze(cells):
 rows={};metrics=c.defaultdict(list);gaps=[];rng=[18,2]
 for (mode,h),v in sorted(cells.items()):
    for listing,orders in [('A','A'),('B','B'),('mean','AB')]:
        d={}
        for m,r in itertools.product(('aligned','swapped','bare'),rng):
            keys=[(m,r,o,t,p) for o in orders for t in 'AB' for p in 'sf']
            if all(v.get(k)!=None for k in keys):
                d[m,r]=sum(v[k]*(1 if (k[3]=='A')==(k[4]=='s') else -1) for k in keys)/(2*len(orders)*(1 if mode.endswith('answers') else 1e6))
                gaps.append([mode,h,listing,m,r,d[m,r]])
        a={}
        for m in ['aligned','swapped','bare']:
            for r in rng:
                if (m,r) in d:
                    x=d[m,r];j=m+str(r);a[j+'_correct']=int(x*(r-10)>0);a[j+'_tie']=int(x==0)
            if all((m,r) in d for r in rng):
                f,b=d[m,18],d[m,2];a[m+'_joint']=int(f>0>b);a[m+'_M']=(f+b)/2;a[m+'_O']=(f-b)/2
        for r in rng:
            if ('aligned',r) not in d or ('swapped',r) not in d:continue
            x,y=d['aligned',r],d['swapped',r]
            a['B'+str(r)]=(x-y)/2
            for k,flag in dict(directed=x>0>y,reverse=x<0<y,stable_positive=x>0 and y>0,stable_negative=x<0 and y<0,tied=x*y==0).items():a[k+str(r)]=int(flag)
        if 'B18' in a and 'B2' in a:
            a['B_M']=(a['B18']+a['B2'])/2;a['B_O']=(a['B18']-a['B2'])/2
            a['agree']=(a['aligned18_correct']+a['swapped2_correct'])/2
            a['conflict']=(a['aligned2_correct']+a['swapped18_correct'])/2
            a['penalty']=a['agree']-a['conflict']
            for k in ('directed','reverse','stable_positive','stable_negative','tied'):a[k]=(a[k+'18']+a[k+'2'])/2
        rows[mode,h,listing]=a
        for k,x in a.items():metrics[mode+'/'+listing+'/'+k].append(x)
 return dict(gaps=gaps,summary=info(metrics),thinking_minus_archived=differences(rows,'archived','on'),thinking_minus_short=differences(rows,'off','on'),answers_change=differences(rows,'off_answers','on_answers'))

for model in ('gemma','qwen'):
 cells=c.defaultdict(dict);meta=c.defaultdict(c.Counter);diff=[]
 rows=json.load(gzip.open(root/(model+'.json.gz')))
 assert len(rows)==768
 for r in rows:
    m=r['mode'];key=r['arm'],r['rule'],r['first'],r['cue'],r['pol']
    def add(name,value):
        dst=cells[name,r['i']]
        assert key not in dst
        dst[key]=value
    x=score(r['logprobs']) if r['available'] else None
    add(m,x)
    if m=='off':
        z=score(r['archived_logprobs']);add('archived',z);diff.append(abs(z-x)/1e6)
    t=meta[m];t['rows']+=1;t['available']+=int(x!=None)
    t['generated_tokens']+=r['tokens'];t['truncated']+=int(r['truncated']);t['terminated']+=int(r['terminated']);t['strict']+=int(r['choice']!=None);t['closed']+=r['closed'];t['visible_over_100_chars']+=int((r['plain_length'] or 0)>100)
    add(m+'_answers',r['choice'])
 out=analyze(cells);out.update(stages=['U','V','W','X'],prefill_absolute_differences=diff,coverage=meta)
 (root/(model+'.json')).write_text(json.dumps(out,indent=1,sort_keys=True,allow_nan=False)+'\n')
