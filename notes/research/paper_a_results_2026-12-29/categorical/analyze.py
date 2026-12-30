"""Retrospective first-token audit. Python 3 and NumPy. No inference."""
import csv, gzip, hashlib, itertools as it, json, math, statistics
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
parent=root.parent
forms=['count','percent','table','tickets']
arms=['bare','aligned','swapped']
pairs=['YN','NY','YY','NN']
orders=['AA','AB','BA','BB']
rules=[18,2]
S=2**149   # Exact integer scaling for finite float32 values, including subnormals.
def exact(v):
    a,b=v.as_integer_ratio()
    assert S%b==0 and float(np.float32(v))==v
    return a*(S//b)
def sign(v):return int(v>0)-int(v<0)
def directed(x,y):return int(x>0>y)
def votes(a,b):return ('Y' if a>0 else 'N')+('Y' if b>0 else 'N')
def write(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def dump(name,obj):
    (root/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=1)+'\n')
def load(p):return json.load(gzip.open(p))
def load_case(m):
    src=parent/'update_2026-12-30'/(m+'-responses.json.gz')
    winners=load(root/(m+'-winners.json.gz'))
    y,n=json.loads((root/(m+'-record.json')).read_text())['candidates']
    old={}
    if m=='gemma':
        for v in load(parent/'formats/gemma-formats.json.gz'):
            old[v['form'],v['i'],v['rule'],v['first'],v['entry'],v['arm'],v['cue']]=v
    data=defaultdict(dict)
    audit=defaultdict(Counter)
    masses=defaultdict(list)
    errors=defaultdict(list)
    for r in load(src):
        k=r['id']
        if k not in winners:continue
        group,mode,i,arm,rule,l,d,c,*rest=k.split('/')
        form=rest[0] if group=='format' else 'short'
        key=int(i),int(rule),l,d,arm,c
        assert key not in data[form]
        top,first,answer=winners[k]
        assert r['top_binary']==(top in [y,n])
        aa=audit[form];aa['prompts']+=1
        aa['outside']+=int(top not in (y,n))
        u,v=map(exact,r['logits']);a,b=map(exact,r['lp'])
        lp=a-b;raw=u-v
        micro=round(round(r['lp'][0],6)*1e6)-round(round(r['lp'][1],6)*1e6)
        assert r['values']['immediate' if form=='short' else form]==micro
        aa['ties']+=int(lp==0)
        aa['logit_ties']+=int(raw==0)
        aa['rounded_ties']+=int(micro==0)
        errors[form].append(abs(lp-raw)/S)
        assert abs(sum(map(math.exp,r['lp']))-r['mass'])<1e-12
        masses[form].append(r['mass'])
        if lp!=0 and top in (y,n):assert (lp>0)==(top==y)
        if m=='gemma' and form!='short':
            t=old.pop((form,*key))
            assert t['logits']==r['logits'] and t['logprobs']==r['lp'] and t['mass']==r['mass'] and t['binary_top']==r['top_binary']
        if form=='short':
            assert first==top and answer in ('Yes','No') and not r['truncated']
            aa['observed_yes']+=int(first==y)
            aa['top_matches_first']+=int(first==top)
            aa['first_matches_answer']+=int((first==y)==(answer=='Yes'))
            aa['strict_matches_first']+=int((lp>0)==(first==y))
            aa['strict_matches_answer']+=int((lp>0)==(answer=='Yes'))
            aa['tie_observed_yes']+=int(lp==0 and first==y)
        data[form][key]=(lp,raw,micro,int(lp>0),int(top==y))
    assert not old and sum(len(v) for v in data.values())==len(winners)==12800
    for f,t in data.items():
        assert len(t)==2560 and not audit[f]['outside']
        if f!='short':assert not audit[f]['ties'] and not audit[f]['logit_ties']
        audit[f].update(min_mass=min(masses[f]),max_discrepancy=max(errors[f]))
    assert data['count'].keys()==data['short'].keys()
    audit['short']['count_fp32_agreement']=sum(v[4]==data['count'][k][3] for k,v in data['short'].items())
    return data,audit

def values(t,i,r,o,arm,index):
    # 'both' requests a mean. The same divisor applies to A and B, so signs use sums.
    l,d=o
    dd=['none'] if arm=='bare' else ('AB' if d=='*' else d)
    return tuple(sum(t[i,r,a,b,arm,c][index] for a in ('AB' if l=='*' else l) for b in dd) for c in 'AB')
def summarize(t,o,ix):
    out=Counter()
    for i in range(64):
        gap={}
        for r in rules:
            for arm in arms:
                x,y=values(t,i,r,o,arm,ix)
                gap[r,arm]=x-y
            x,y=gap[r,'aligned'],gap[r,'swapped']
            out['directed']+=directed(x,y);out['reverse']+=directed(y,x)
            out['any_tie']+=int(x*y==0)
        for arm in arms:out[arm+'_joint']+=directed(gap[18,arm],gap[2,arm])
    return dict(out)
def distribution(v):
    t=np.asarray(v,dtype=float)
    return dict(mean=t.mean(),mean_abs=np.abs(t).mean(),sd=t.std(ddof=1),
      **dict(zip(['min','p05','p25','median','p75','p95','max'],np.quantile(t,[0,.05,.25,.5,.75,.95,1]))))
def basic(x,y,r):
    # Twice the center and the full gap are exact integers.
    c=x+y;d=x-y;h=abs(d)-abs(c);direction=sign(r-10)
    assert c+d==2*x and c-d==2*y
    assert (h>0)==(x*y<0)
    assert (direction*d>abs(c))==((x>0>y) if r==18 else (y>0>x))
    return c,d,h
def exchange(t,i,r,o):
    vals=[values(t,i,r,o,a,0) for a in arms]
    (p,q),(a,b),(u,v)=vals
    assert all(k!=0 for pair in vals for k in pair)
    c,d,h=basic(a,b,r);k,e,g=basic(u,v,r);dc=c-k;dd=d-e
    assert dc+dd==2*(a-u) and dc-dd==2*(b-v)
    x,y=votes(a,b),votes(u,v)
    def gap(w):return int(w[0]=='Y')-int(w[1]=='Y')
    gx,gy=gap(x),gap(y);s=sign(r-10)
    assert (gx!=0)==(h>0) and (gy!=0)==(g>0)
    category=('directed' if gx>0>gy else 'reverse' if gy>0>gx else
              'both_tied' if gx==gy==0 else 'one_tied' if gx*gy==0 else
              'invariant_correct' if gx==s else 'invariant_wrong')
    conflict=(gy if r==18 else gx)*s
    z=dict(house=i,block=i//4,rule=r,listing=o[0],entry=o[1],bare=votes(p,q),
        aligned=x,swapped=y,continuous=directed(d,e),categorical=directed(gx,gy),
        category=category,correct_bare=int(gap(votes(p,q))==s),conflict=conflict,
        center_aligned=c/(2*S),gap_aligned=d/S,margin_aligned=h/(2*S),
        center_swapped=k/(2*S),gap_swapped=e/S,margin_swapped=g/(2*S),
        delta_center=dc/(2*S),delta_gap=dd/S,delta_A=(a-u)/S,delta_B=(b-v)/S,
        common_larger=int(abs(dc)>abs(dd)),gap_larger=int(abs(dc)<abs(dd)),
        changes=0,common_alone=0,gap_alone=0,either_alone=0,requires_both=0,hybrid_zero=0)
    # Change swapped to aligned. Count only observed threshold crossings.
    for start,end,inc in [(u,a,dd),(v,b,-dd)]:
        if sign(start)==sign(end):continue
        z['changes']+=1
        ch,gh=2*start+dc,2*start+inc
        if ch*gh==0:z['hybrid_zero']+=1;continue
        ok1=sign(ch)==sign(end);ok2=sign(gh)==sign(end)
        z['either_alone' if ok1 and ok2 else 'common_alone' if ok1 else 'gap_alone' if ok2 else 'requires_both']+=1
    assert z['categorical']<=z['continuous']
    if x!=y and gx==gy==0:assert z['common_larger'] and z['changes']==2
    if gx*gy<0:assert z['gap_larger'] and z['changes']==2
    return z

def stratum(rows):
    count=Counter(z['category'] for z in rows)
    both=lambda z:(z['aligned'],z['swapped'])
    bare=[z for z in rows if z['correct_bare']]
    moved=[z for z in rows if z['continuous'] and not z['categorical']]
    totals=['continuous','categorical','changes','common_alone','gap_alone','either_alone','requires_both','hybrid_zero','common_larger','gap_larger']
    return dict(n=len(rows),**{k:sum(z[k] for z in rows) for k in totals},
        **{k:count[k] for k in ['directed','reverse','invariant_correct','invariant_wrong','one_tied','both_tied']},
        YY_NN=sum(both(z)==('YY','NN') for z in rows),NN_YY=sum(both(z)==('NN','YY') for z in rows),
        bare_correct=len(bare),conflict_wrong=sum(z['conflict']==-1 for z in bare),
        conflict_tied=sum(z['conflict']==0 for z in bare),conflict_correct=sum(z['conflict']==1 for z in bare),
        ranking_only=len(moved),ranking_only_one_tied=sum(z['category']=='one_tied' for z in moved),
        ranking_only_both_tied=sum(z['category']=='both_tied' for z in moved),
        ranking_only_together=sum(z['changes']==2 for z in moved),
        positive_aligned=sum(z['margin_aligned']>0 for z in rows),
        positive_swapped=sum(z['margin_swapped']>0 for z in rows))
def main():
    audit={};by=[];cont=[];dist=[];agg=[];houses=[];blocks=[];omissions=[];paired=[];allrows=[];precision=[]
    w=np.random.default_rng(291529).multinomial(16,[1/16]*16,size=10000)/16
    for m in ['gemma','qwen']:
        data,audit[m]=load_case(m)
        for f in forms+['short']:
            t=data[f];base=dict(model=m,form=f)
            for o in orders+['A*','B*','*A','*B','**']:
                for j,kind in enumerate(['continuous','logits','rounded','categorical','winner']):
                    agg.append(dict(**base,order=o,method=kind,**summarize(t,o,j)))
            for ix,method in [(1,'logits'),(2,'rounded')]:
                dif=Counter()
                for i,r,o in it.product(range(64),rules,orders):
                    a,b=[values(t,i,r,o,arm,0) for arm in arms[1:]]
                    c,d=[values(t,i,r,o,arm,ix) for arm in arms[1:]]
                    diff=lambda z:z[0]-z[1]
                    dif['gap_sign_changes']+=sum(sign(diff(x))!=sign(diff(y)) for x,y in [(a,c),(b,d)])
                    dif['switch_changes']+=int(directed(diff(a),diff(b))!=directed(diff(c),diff(d)))
                    dif['choice_changes']+=sum((x>0)!=(y>0) for x,y in zip(a+b,c+d))
                precision.append(dict(**base,method=method,**dif))
            if f=='short':continue
            rows=[exchange(t,i,r,o) for i,r,o in it.product(range(64),rules,orders)]
            allrows.extend([dict(**base,**z) for z in rows])
            for rr,ll,ee in it.product(['*',18,2],'*AB','*AB'):
                sub=[z for z in rows if rr in ('*',z['rule']) and ll in ('*',z['listing']) and ee in ('*',z['entry'])]
                key=dict(**base,rule=rr,listing=ll,entry=ee)
                by.append(dict(**key,**stratum(sub)))
                for nm,keep in [('all',sub),('continuous',[z for z in sub if z['continuous']])]:
                    table=Counter((z['aligned'],z['swapped']) for z in keep)
                    for x in pairs:cont.append(dict(**key,subset=nm,aligned=x,**{y:table[x,y] for y in pairs}))
            for v in ['center_aligned','center_swapped','gap_aligned','gap_swapped','margin_aligned','margin_swapped','delta_center','delta_gap','delta_A','delta_B']:
                dist.append(dict(**base,variable=v,**distribution([z[v] for z in rows])))
            for i in range(64):
                part=[z for z in rows if z['house']==i]
                houses.append(dict(**base,house=i,block=i//4,**{v:sum(z[v] for z in part) for v in ['continuous','categorical']}))
        tab={}
        for block in range(16):
            for f in forms:
                sub=[h for h in houses if h['model']==m and h['block']==block and h['form']==f]
                assert len(sub)==4
                row=dict(model=m,block=block,form=f)
                for name in ('continuous','categorical'):
                    row[name]=sum(z[name] for z in sub)/32
                    tab.setdefault(f+'_'+name,[]).append(row[name])
                blocks.append(row)
        vals={k:np.array(v) for k,v in tab.items()}
        for name in ('continuous','categorical'):
            vals[name+'_difference']=vals['tickets_'+name]-vals['table_'+name]
        vals['interaction']=vals['categorical_difference']-vals['continuous_difference']
        for name,v in vals.items():
            lo,hi=np.quantile(w@v,[.025,.975])
            omit=(v.sum()-v)/15
            paired.append(dict(model=m,measure=name,mean=v.mean(),low=lo,high=hi,omit_min=omit.min(),omit_max=omit.max()))
            for b,x in enumerate(omit):omissions.append(dict(model=m,measure=name,omitted=b,estimate=x))
    for name,rows in [('strata',by),('pairs',cont),('distributions',dist),('orders',agg),('houses',houses),('blocks',blocks),
                      ('omissions',omissions),('paired',paired),('precision',precision)]:write(name,rows)
    (root/'exchanges.json.gz').write_bytes(gzip.compress(json.dumps(allrows,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    dump('audit',audit)
    print(len(allrows),'matched exchanges')
if __name__=='__main__':main()
