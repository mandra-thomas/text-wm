"""Run python -B balance.py ../sensitivity . qwen from this directory."""
import collections,copy,gzip,json,sys
from pathlib import Path
from statistics import mean
import numpy as np
src,dest=map(Path,sys.argv[1:3])
sys.path.insert(0,str(src.resolve()))
import scale,matched,readout
cells=[('explore','state'),('retrieve','state'),('explore','action'),('retrieve','action')]
def ratio(v):
    if not v:return None
    k=mean(x['K'] for x in v);o=[x['O'] for x in v];a=mean(o)
    return dict(n=len(v),K=k,O=a,R=k/a if a else None,B=k/(abs(k)+abs(a)) if k or a else None,
        accuracy=mean(x['accuracy'] for x in v),min_O=min(o),max_O=max(o),mixed=min(o)<0<max(o),
        near_zero_mean=abs(a)<.1,small_individual=sum(abs(x)<.1 for x in o))
def panel(rows):
    sets={}
    for kind in ['immediate','native']:
        gap,joint,sw,mt,kv,_=matched.pairs(rows,kind)
        sets[kind]={}
        for key,x in kv.items():
            sets[kind][key]=dict(**x,accuracy=mean(int(joint[key+(m,)]) for m in (0,1)))
    keys=set.intersection(*(set(s) for s in sets.values()))
    houses=sorted({k[:2] for k in keys if all(k[:2]+c in keys for c in cells)})
    def summary(h):
        both={}
        for kind,s in sets.items():
            cs=[ratio([s[i+c] for i in h]) for c in cells]
            inter={}
            if h:
                for name in ['K','O','R','B','accuracy']:
                    v=[x[name] for x in cs]
                    inter[name]=None if None in v else float(scale.diff(np.array(v)))
                inter['excess_loss_points']=-100*inter['accuracy']
            both[kind]=dict(cells=dict(zip(scale.labels,cs)),interaction=inter)
        a,b=[v['interaction'] for v in both.values()]
        both['change']={k:b[k]-a[k] if None not in (a[k],b[k]) else None for k in a}
        both['houses']=h
        return both
    return dict(common=summary(houses),leave_one_out={h[0]:summary([j for j in houses if j!=h]) for h in houses},
        available={kind:{label:ratio([s[k] for k in sorted(keys) if k[2:]==c]) for label,c in zip(scale.labels,cells)} for kind,s in sets.items()})
def evaluate(rs,labels):
    def mask(answer=False,expanded=False):
        data=copy.deepcopy(rs)
        for r in data:
            n=r['native']
            if n is not None and expanded:n['answer']=labels[r['id']][1]
            if not n or ('lp' not in n if not answer else not n['answer']):r['immediate']=None
        return data
    out=dict(coverage=matched.report(rs)['coverage'],classifications=dict(collections.Counter(labels[r['id']][0] for r in rs if r['native'])))
    for name in ('native','literal','expanded'):
        paired=mask(name!='native',name=='expanded')
        entry={};out[name]=entry
        raw=[]
        for tag,kind in [('before','immediate'),('after','native' if name=='native' else 'literal')]:
            entry[tag],idx=matched.measure(paired,kind)
            raw.append(idx)
            if name=='native':
                entry[tag]['mapping_cells']={'/'.join(map(str,k)):dict(M=v['M'],O=v['O'],J=v['H']) for k,v in idx[3].items()}
                entry[tag]['paired_mappings']={'/'.join(k):v for k,v in idx[4].items()}
                entry[tag]['gaps']={'/'.join(map(str,k)):v for k,v in matched.pairs(paired,kind)[0].items()}
        entry['change']=matched.contrast(*raw)
        for k in ['joint','favorable','reversed','agree','conflict']:
            assert entry['before'][k]['resolved']==entry['after'][k]['resolved']
        if name=='native':
            common=sorted(raw[0][3].keys()&raw[1][3].keys())
            entry['change']['M']=matched.describe([raw[1][3][k]['M']-raw[0][3][k]['M'] for k in common])
    return out
def numeric(m):
    z=json.load(gzip.open(src/('readout-'+m+'.json.gz')))
    assert readout.summary(z['data'])==z['metrics']
    nums=[r for r in z['data'] if r['mode']=='number']
    assert len(nums)==192
    full=[];pairs=[]
    for i in sorted({r['i'] for r in nums}):
        d={(r['arm'],r['rule'],r['first'],r['cue']):r['s'] for r in nums if r['i']==i}
        assert len(d)==24
        if None not in d.values():full.append(i)
        for rule in [18,2]:
            gaps=[]
            for arm in ['aligned','swapped']:
                v=[d[arm,rule,o,c] for o in 'AB' for c in 'AB']
                gaps.append(None if None in v else (sum(v[::2])-sum(v[1::2]))/2)
            x,y=gaps
            status=('missing' if None in gaps else 'directed' if x>0>y else 'reverse' if x<0<y else 'tied' if x*y==0 else 'stable_correct' if (rule-10)*x>0 else 'stable_wrong')
            pairs.append(dict(house=i,rule=rule,gaps=gaps,status=status))
    def count(p):
        c=collections.Counter(t['status'] for t in p)
        c['resolved']=len(p)-c['missing']
        c['conflict']=sum((t['gaps'][1]>0 if t['rule']==18 else t['gaps'][0]<0) for t in p if t['status']!='missing')
        return dict(c)
    allpairs=count(pairs)
    assert all(v==z['metrics']['percentage/AB'].get(k,0) for k,v in allpairs.items() if k!='missing')
    return dict(full_houses=full,complete=count([p for p in pairs if p['house'] in full]),individual=allpairs,pairs=pairs)
for m in sys.argv[3:]:
    f=dest/(m+'.json.gz')
    rows=json.load(gzip.open(f if f.is_file() else src/f.name))
    labels=json.loads((dest/(m+'-labels.json')).read_bytes())
    assert len(rows)==len({x['id'] for x in rows})==768
    assert set(labels)=={x['id'] for x in rows if x['native']}
    assert all(v in ('Yes','No','') and bool(v)==(cat in ['literal','explicit_start','explicit_end']) for cat,v in labels.values())
    assert all((labels[x['id']][1] if labels[x['id']][0]=='literal' else '')==x['native']['answer'] for x in rows if x['native'])
    groups=collections.defaultdict(list)
    for r in rows:groups[r['id'].split('/')[0]].append(r)
    assert len(groups)==8 and all(len(v)==96 and len({r['id'].split('/')[5]+r['id'].split('/')[6] for r in v})==1 for v in groups.values())
    out=dict(numeric=numeric(m),panel=panel(rows),pooled=evaluate(rows,labels),houses={})
    for i,v in groups.items():
        out['houses'][i]=dict(panel=panel(v)['available'],**evaluate(v,labels))
    out['by_condition']={label:evaluate([r for r in rows if tuple(r['id'].split('/')[3:5])==c],labels) for label,c in zip(scale.labels,cells)}
    (dest/(m+'-balance.json')).write_text(json.dumps(out,sort_keys=True,indent=1,allow_nan=False)+'\n')
