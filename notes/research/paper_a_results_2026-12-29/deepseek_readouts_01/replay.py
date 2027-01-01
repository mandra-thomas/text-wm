"""CPU replay for DeepSeek-V4-Pro response formats and the partial goal comparison."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, gzip, json, math, runpy
import numpy as np

root = Path(__file__).resolve().parent
rows = json.load(gzip.open(root / 'observations.json.gz'))
fac = runpy.run_path(str(root.parent / 'factorial/replay.py'))
panels = {'Dpair':192, 'Dthreshold':192, 'Dlabels':416, 'C32':12288}
assert Counter(r['panel'] for r in rows) == panels

def save(file, data):
    (root/file).write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False)+'\n')

def write(file, data):
    with (root/file).open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(data)

def avg(values):
    values = list(values)
    return math.fsum(values)/len(values) if values and None not in values else None

def subtract(a,b):
    return a-b if a is not None and b is not None else None

def classify(a,b,rule):
    if a is None or b is None: return 'missing'
    if not a or not b: return 'tie'
    if a>0>b: return 'directed'
    if b>0>a: return 'opposite'
    if rule==10: return 'invariant'
    return 'correct' if (a>0)==(rule==18) else 'incorrect'

def summary(pairs, seed):
    per = defaultdict(list)
    for h,value in pairs:
        if value is not None: per[h].append(value)
    hh = sorted(per)
    a = np.array([avg(per[h]) for h in hh])
    z = dict(total=len(pairs), resolved=sum(map(len,per.values())), houses=len(hh),
             mean=float(a.mean()) if hh else None, ci95=None, by_house=dict(zip(hh,a.tolist())))
    if len(hh)>=4:
        sim = np.random.default_rng(seed).choice(a, (10000,len(a))).mean(1)
        z['ci95'] = np.quantile(sim, [.025,.975]).tolist()
    return z

def binary(values):
    success = sum(v is True for v in values)
    missing = values.count(None)
    return dict(total=len(values),resolved=len(values)-missing,success=success,
                possible_successes=[success,success+missing])

seen=set()
delivery=Counter()
for r in rows:
    key=tuple(r[k] for k in 'panel house first entry pol arm rule cue goal question readout'.split())
    assert key not in seen
    seen.add(key)
    lp=r['logprobs']
    assert r['status'] in ('completed','truncated','unsent')
    assert (lp is None)==(r['status']=='unsent')
    if lp is not None:
        assert len(lp)==2 and all(math.isfinite(v) and v<=0 for v in lp)
        assert abs(sum(map(math.exp,lp))-r['mass'])<1e-10
    assert r['exact'] in (1,-1,None) and r['relaxed'] in (1,-1,None)
    assert r['status']=='completed' or r['exact']==r['relaxed']==None
    r['score']=None if lp is None else (lp[0]-lp[1])*(1 if r['pol']=='s' else -1)
    r['truth']=None if r['rule']==10 else (1 if (r['cue']=='A')==(r['rule']==18) else -1)
    kind=r['status'] if r['status']!='completed' else ('literal' if r['exact'] is not None else 'nonliteral')
    delivery[r['panel'],r['readout'],r['goal'],r['question'],kind]+=1
write('delivery.csv',[dict(panel=p,readout=r,goal=g,question=q,outcome=k,slots=v)
      for (p,r,g,q,k),v in sorted(delivery.items())])

def units(panel, records, field, pooled):
    groups=defaultdict(list)
    for r in records:
        if r['readout'].startswith('check'): continue
        order='pooled' if pooled else ','.join([r['first'],r['entry'] if panel=='C32' else '-',
              r['pol'],r['readout'] if panel=='Dlabels' else '-'])
        groups[r['house'],r['goal'],r['question'],order,r['rule'],r['arm'],r['cue']].append(r[field])
    results={}
    for k in sorted({key[:-2] for key in groups}):
        h,g,q,order,rule=k
        z=dict(panel=panel,field=field,house=h,goal=g,question=q,order=order,rule=rule)
        for arm in ('bare','aligned','exchanged'):
            a,b=[avg(groups.get(k+(arm,cue),[])) for cue in 'AB']
            gap=subtract(a,b)
            if panel=='Dpair' and gap is not None: gap/=2
            z[arm]=gap
        z['exchange']=classify(z['aligned'],z['exchanged'],rule)
        results[k]=z
    return results

def analyze(us,seed):
    informative=[v for v in us.values() if v['rule']!=10]
    counts=Counter(v['exchange'] for v in informative)
    result=dict(counts=counts,directed_fraction=summary([(v['house'],None if v['exchange']=='missing'
                else int(v['exchange']=='directed')) for v in informative],seed))
    for event in ('directed','opposite','correct','incorrect','tie'):
        result[event]=binary([None if v['exchange']=='missing' else v['exchange']==event for v in informative])
    for which in ('agreement','conflict'):
        def correct(v):
            a='aligned' if (v['rule']==18)==(which=='agreement') else 'exchanged'
            return None if v[a] is None else (v[a]>0 if v['rule']==18 else v[a]<0)
        result[which]=binary([correct(v) for v in informative])
    per=defaultdict(list)
    for k,v in us.items():
        if k[-1]!=18: continue
        h=k[0]
        mid={}
        for arm in ('aligned','exchanged','bare'):
            if arm=='bare' and v['panel']=='C32': continue
            a,b=v[arm],us[k[:-1]+(2,)][arm]
            m=avg([a,b])
            delta=subtract(a,b)
            response=delta/2 if delta is not None else None
            joint=None if m is None else a>0>b
            mid[arm]=(m,response,joint)
            for metric,value in zip(('midpoint','response','both_correct'),mid[arm]):
                per[arm+'/'+metric].append((h,value))
        for j,metric in enumerate(('midpoint','response','both_correct')):
            diff=subtract(mid['aligned'][j],mid['exchanged'][j])
            per['aligned_minus_exchanged/'+metric].append((h,diff))
            if j<2:
                per['mapping/'+metric].append((h,diff/2 if diff is not None else None))
                per['common/'+metric].append((h,avg([mid['aligned'][j],mid['exchanged'][j]])))
        if 'bare' in mid:
            for arm in ('aligned','exchanged'):
                for j,metric in enumerate(('midpoint','response','both_correct')):
                    per[arm+'_minus_bare/'+metric].append((h,subtract(mid[arm][j],mid['bare'][j])))
    result['effects']={k:summary(v,seed) for k,v in per.items()}
    result['joint_counts']={k:binary([x for h,x in v]) for k,v in per.items() if k.split('/')[0] in
                            ('bare','aligned','exchanged') and k.endswith('both_correct')}
    return result

measures={}
all_units=[]
for panel in panels:
    records=[v for v in rows if v['panel']==panel]
    seed=281229 if panel=='C32' else 291229
    measures[panel]={'states':Counter(v['status'] for v in records)}
    for field in ('score','exact','relaxed'):
        out=measures[panel][field]={}
        for readout in sorted({v['readout'] for v in records}):
            for arm in sorted({v['arm'] for v in records if v['readout']==readout}):
                subset=[v for v in records if v['readout']==readout and v['arm']==arm and v['truth'] is not None]
                out[readout+'/'+arm]=binary([None if v[field] is None else v[field]*v['truth']>0 for v in subset])
        for pooled in (False,True):
            us=units(panel,records,field,pooled)
            all_units.extend(us.values())
            view='pooled' if pooled else 'individual'
            out[view]={}
            for g,q in sorted({k[1:3] for k in us}):
                part={k:v for k,v in us.items() if k[1:3]==(g,q)}
                out[view][g+'/'+q]=analyze(part,seed)
# Each alternative uses the same eight houses. Compare matched exchanges
# at the same listing, averaging the two label assignments before pairing.
paired={}
for field in ('score','exact','relaxed'):
    shared={}
    for panel in ('Dpair','Dlabels','Dthreshold'):
        rs=[dict(r) for r in rows if r['panel']==panel and not r['readout'].startswith('check')]
        for r in rs:
            if panel=='Dlabels': r['readout']='outcome'
        groups=units(panel,rs,field,False)
        shared[panel]={(k[0],k[3][0],k[-1]):v for k,v in groups.items()}
        assert len(shared[panel])==32
    for left,right in [('Dpair','Dthreshold'),('Dlabels','Dthreshold'),('Dlabels','Dpair')]:
        transitions=Counter()
        pairs=[]
        for key,a in sorted(shared[left].items()):
            b=shared[right][key]
            x,y=a['exchange'],b['exchange']
            transitions[x+' to '+y]+=1
            pairs.append((key[0],None if 'missing' in (x,y) else int(x=='directed')-int(y=='directed')))
        paired[field+'/'+left+'_minus_'+right]=dict(left_to_right=transitions,
            difference_in_directed_fraction=summary(pairs,291229))
measures['paired_alternatives']=paired
save('metrics.json',measures)
with (root/'units.csv.gz').open('wb') as f:
    import io
    data=io.StringIO()
    w=csv.DictWriter(data,fieldnames=list(all_units[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(all_units)
    f.write(gzip.compress(data.getvalue().encode(),mtime=0))

# Use the shared, six-decimal factorial analysis. Keep both candidate values
# so an alternative replay can omit rounding before the polarity contrast.
design=[]
observations={}
for i,r in enumerate(rows):
    if r['panel']!='C32': continue
    design.append(dict(r,id=i,i=r['house'],mapping=int(r['arm']=='exchanged')))
    observations[i]=dict(available=r['logprobs'] is not None,logprobs=r['logprobs'])
ids,slots,gaps=fac['assemble'](design,observations)
assert len(ids)==32 and all(z==fac['orders'] for z in slots.values())
weights=fac['boot'](len(ids))
def ranking_changes(x):
    # Equal weight for both mappings in joint success, both rules in switching.
    f,rev=x[...,0],x[...,2]
    joint=np.where(np.isfinite(f+rev),((f>0)&(rev<0)).astype(float),np.nan)
    def switched(v):
        return np.where(np.isfinite(v[:,0]+v[:,1]),((v[:,0]>0)&(v[:,1]<0)).astype(float),np.nan)
    rates={'joint':joint.mean(1),'directed':(switched(f)+switched(rev))/2}
    z={}
    for name,value in rates.items():
        diff=value[:,1]-value[:,0]
        z[name]=dict(interaction=diff[:,1]-diff[:,0],goal_action=diff[:,1],goal_state=diff[:,0])
    changes={}
    for m,arm in enumerate(('aligned','exchanged')):
        for q,question in enumerate(('state','action')):
            x0,x1=joint[:,m,0,q],joint[:,m,1,q]
            changes[arm+'/'+question]=Counter('missing' if not np.isfinite(a+b) else f'{int(a)} to {int(b)}'
                                             for a,b in zip(x0,x1))
    return dict(contrasts=fac['measure']({k:{n:a*1e6 for n,a in v.items()} for k,v in z.items()},ids,weights),
                explore_to_retrieve=changes)

def effects(gaps):
    pooled=gaps.mean(1)
    def calculate(x):
        return dict(effects=fac['measure'](fac['decompose'](x),ids,weights),ranking=fac['rank'](x),ranking_changes=ranking_changes(x))
    return dict(pooled=calculate(pooled), by_order={name:calculate(gaps[:,j]) for j,name in enumerate(fac['orders'])})
factor={'rounded':effects(gaps)}
fac['assemble'].__globals__['lp']=lambda v: (v['logprobs'][0]-v['logprobs'][1])*1e6 if v['available'] else np.nan
factor['unrounded']=effects(fac['assemble'](design,observations)[2])
for field in ('exact','relaxed'):
    # The stored decisions already face the success/presence direction.
    rec={i:dict(available=r[field] is not None,
        logprobs=[(r[field] or 0)*(-1 if r['pol']=='f' else 1),0]) for i,r in enumerate(rows) if r['panel']=='C32'}
    factor[field]=effects(fac['assemble'](design,rec)[2])
save('factorial.json',factor)
print('Replayed',len(rows),'slots,',sum(r['status']!='unsent' for r in rows),'attempts')
