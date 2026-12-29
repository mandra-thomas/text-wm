"""Compare matched rankings and completed answers. Run in the released directory."""
from pathlib import Path
from itertools import product
from collections import Counter
import json,gzip,math,csv
import numpy as np
p=Path(__file__).resolve().parent
def read(f):return json.load(gzip.open(f))
def write(name,values):
 with (p/name).open('w',newline='') as f:
    c=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in values for k in x)),lineterminator='\n')
    c.writeheader();c.writerows(values)
def dist(v):
 return dict(zip(['min','p10','median','p90','max'],np.quantile(v,[0,.1,.5,.9,1]).tolist()))|dict(mean=float(np.mean(v)))
def mass(d):return math.exp(float(np.logaddexp(*d['logprobs'])))
def mi(s):return round(s['score']*1e6)
def sign(d):return 'correct' if d>0 else 'inverted' if d<0 else 'score_tie'
def response(a,b,r):
 if not a or not b:return 'unresolved'
 if a==b:return 'both_'+a
 return 'correct' if (a=='Yes')==(r==18) else 'inverted'
def summary(rows):
 n=len(rows);t=[v['tokens'] for v in rows];z=[v['ok'] for v in rows]
 return dict(n=n,correct=z.count(True),incorrect=z.count(False),unresolved=z.count(None),accuracy_resolved=z.count(True)/(n-z.count(None)) if z.count(None)<n else None,truncated=sum(v['truncated'] for v in rows),tokens=sum(t),seconds=sum(v['seconds'] for v in rows),**dist(t))
def length(m,study,mode,rows):
 for lo,hi in [(0,16384),(0,2),(3,256),(257,512),(513,1024),(1025,2048),(2049,4095),(4096,4096),(4097,8192),(8193,16384)]:
    sel=[x for x in rows if lo<=x['tokens']<=hi]
    if sel:costs.append(dict(model=m,study=study,mode=mode,token_bin='all' if lo==0 and hi==16384 else f'{lo}-{hi}',**summary(sel)))
draw=np.random.default_rng(291296).integers(0,96,(20000,96))
def ci(v):
 assert len(v)==96
 x=np.array(v,float);z=x[draw].mean(1)
 return dict(mean=float(x.mean()),low=float(np.quantile(z,.025)),high=float(np.quantile(z,.975)))
pairs=[];full=[];costs=[];cross=[];boot=[];allmetrics={}
for m in ['gemma','qwen']:
 cost=read(p/(m+'-cost.json.gz'))
 raw=read(p.parent/'response_modes'/m/'observations.json.gz')['records']
 assert len(raw)==768
 grid={};data={};out={}
 for x,v in raw:
    i,r,j,c=x['family'],x['rule'],x['first'],x['cue']
    assert x['gold']==((c=='A')==(r==18))
    grid[i,r,j,c]=v
    for k in 'BCD':
        d=v[k];a=d['answer']
        assert a in ['Yes','No',''] and (not d['truncated'] or not a)
        if k=='B':
            assert a and d['tokens']==2 and not d['truncated'] and d['first']==d['top']
            assert (mi(d)>0)==(a=='Yes') or mi(d)==0
        data[i,r,j,c,k]=dict(**d,seconds=cost['seconds'][f'{i}/{r}/{j}/{c}/{k}'],ok=(a==('Yes' if x['gold'] else 'No')) if a else None)
 assert len(grid)==768
 for k,rule,j,c in product('BCD',[18,2],['A','B','both'],['A','B','both']):
    subset=[v for (h,r,o,u,t),v in data.items() if t==k and r==rule and j in (o,'both') and c in (u,'both')]
    stats=summary(subset);labels=Counter(v['answer'] for v in subset)
    row=dict(model=m,mode=k,rule=rule,listing=j,request=c,**stats,yes=labels['Yes'],no=labels['No'],malformed=labels['']-stats['truncated'],histogram=json.dumps(dict(sorted(Counter(x['tokens'] for x in subset).items()))))
    if k=='B':row.update({'mass_'+k2:x for k2,x in dist([mass(v) for v in subset]).items()})
    full.append(row)
 for k in 'BCD':length(m,'original96',k,[v for t,v in data.items() if t[-1]==k])
 for on,method in product([True,False],['strict','reviewed']):
    s48=[dict(tokens=t,seconds=s,truncated=tr,ok=literal if method=='strict' else reviewed) for f,b,o,target,t,s,tr,literal,reviewed in cost['reviewed48'] if o==on]
    assert len(s48)==192
    length(m,'fresh48',('on_' if on else 'off_')+method,s48)
 panel=[]
 for i,r,j in product(range(96),[18,2],'AB'):
    a,b=[grid[i,r,j,c] for c in 'AB'];sgn=1 if r==18 else -1
    d=(mi(a['B'])-mi(b['B']))*sgn
    paired=d-(mi(a['failure'])-mi(b['failure']))*sgn
    row=dict(model=m,house=i,rule=r,listing=j,prefill=sign(d),complementary=sign(paired))
    for k in 'BCD':row[k]=response(a[k]['answer'],b[k]['answer'],r)
    for k in 'BCD':row[k+'_possible']=all(data[i,r,j,c,k]['ok'] is not False for c in 'AB')
    panel.append(row)
 pairs+=panel
 for r,j in product([18,2,'both'],['A','B','both']):
    block=[v for v in panel if r in (v['rule'],'both') and j in (v['listing'],'both')]
    for source,target in [('prefill','B'),('complementary','B'),('B','C'),('B','D'),('C','D'),('prefill','C'),('prefill','D')]:
        cc=Counter((v[source],v[target]) for v in block)
        kinds=['correct','inverted','both_Yes','both_No','unresolved']
        for old in (['correct','inverted','score_tie'] if source in ['prefill','complementary'] else kinds):
            cross.append(dict(model=m,rule=r,listing=j,source=source,target=target,initial=old,n=sum(cc[old,u] for u in kinds),**{u:cc[old,u] for u in kinds}))
    for k in ['B','C','D','prefill','complementary']:
        freq=Counter(v[k] for v in block)
        out[str(r)+'/'+j+'/'+k]=dict(n=len(block),**freq)
        if j!='both':continue
        for state in ['correct','inverted','both_Yes','both_No','unresolved','score_tie']:
            boot.append(dict(model=m,rule=r,contrast=k+'_'+state,**ci([np.mean([t[k]==state for t in block if t['house']==i]) for i in range(96)])))
    if j=='both':
        for k in 'CD':
            for bound in ['observed_success','optimistic']:
                boot.append(dict(model=m,rule=r,contrast=k+'_minus_B_'+bound,**ci([np.mean([int(t[k]=='correct' or (bound=='optimistic' and t[k+'_possible']))-int(t['B']=='correct') for t in block if t['house']==i]) for i in range(96)])))
 for k in 'BCD':
    out[k+'_all_eight']=sum(all(t[k]=='correct' for t in panel if t['house']==i) for i in range(96))
    out[k+'_all_four']={o:sum(all(t[k]=='correct' for t in panel if t['house']==i and t['listing']==o) for i in range(96)) for o in 'AB'}
    out[k+'_all_eight_upper']=sum(all(t[k+'_possible'] for t in panel if t['house']==i) for i in range(96))
 allmetrics[m]=out
 assert [sum(t['ok'] is True for key,t in data.items() if key[-1]=='B' and key[1]==r) for r in (18,2)]==([383,86] if m=='gemma' else [261,157])
write('strata.csv',full);write('transitions.csv',cross);write('pairs.csv',pairs);write('intervals.csv',boot);write('length.csv',costs)
(p/'comparisons.json').write_text(json.dumps(allmetrics,indent=1,sort_keys=True)+'\n')
