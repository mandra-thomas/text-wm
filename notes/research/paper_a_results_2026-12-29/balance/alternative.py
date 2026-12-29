"""Replay archived readouts, paired leave-one-house-out ranges and numerical completeness."""
import sys, json, gzip, collections, itertools
from pathlib import Path
source,dest=map(Path,sys.argv[1:])
sys.path.insert(0,str(source.resolve()))
import readout
def replay(m):
    z=json.load(gzip.open(source/('readout-'+m+'.json.gz')))
    assert readout.summary(z['data'])==z['metrics']
    data=collections.defaultdict(lambda:collections.defaultdict(float))
    for r in z['data']:
        mode=r['mode']
        if mode.startswith('check'):continue
        k=(r['i'],r['arm'],r['rule'],r['first'],r['cue'])
        if mode=='archived':
            y,n=r['logprobs']
            data['archived'][k]+=(1 if r['pol']=='s' else -1)*(round(round(y,6)*1e6)-round(round(n,6)*1e6))/2e6
        elif mode.startswith('label'):data['balanced'][k]+=r['sign']*r['s']/2
        elif mode=='sequence':data[mode][k]=r['s']
        elif mode=='number':data['percentage'][k]=r['s']
        else:raise ValueError(mode)
    out={}
    for mode,values in data.items():
        assert len(values)==192
        single={}
        for i in sorted({k[0] for k in values}):
            g={};counts=collections.Counter()
            for arm,rule in itertools.product(['aligned','swapped','bare'],[18,2]):
                x=[values[i,arm,rule,o,c] for o in 'AB' for c in 'AB']
                if None not in x:g[arm,rule]=(sum(x[::2])-sum(x[1::2]))/2
            for arm in ['bare','aligned','swapped']:
                if all((arm,r) in g for r in [18,2]):
                    counts[arm+'_resolved']+=1
                    counts[arm+'_joint']+=int(g[arm,18]>0>g[arm,2])
            for r in [18,2]:
                x,y=g.get(('aligned',r)),g.get(('swapped',r))
                if x is None or y is None:continue
                counts['resolved']+=1
                counts['directed' if x>0>y else 'reverse' if x<0<y else 'tied' if x*y==0 else 'stable_correct' if (r-10)*x>0 else 'stable_wrong']+=1
                counts['conflict']+=int(y>0 if r==18 else x<0)
                counts['agreement']+=int(x>0 if r==18 else y<0)
            single[i]=(len(g)==6,counts)
        def pool(idx):
            c=collections.Counter()
            for i in idx:c.update(single[i][1])
            return dict(c)
        full=[i for i,(ok,c) in single.items() if ok]
        total=pool(single)
        assert collections.Counter(total)==collections.Counter(z['metrics'][mode+'/AB'])
        out[mode]=dict(all_available=total,complete=pool(full),full_houses=full,by_house=single,
            omit_one={i:pool(set(single)-{i}) for i in single})
    return out
out={m:replay(m) for m in ['gemma','qwen']}
(dest/'alternative.json').write_text(json.dumps(out,sort_keys=True,indent=1)+'\n')
