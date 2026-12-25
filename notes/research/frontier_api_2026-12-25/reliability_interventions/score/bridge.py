"""Compare matched independent readouts and test whether margin changes forecast utility."""
import argparse,json
from pathlib import Path
import numpy as np
import sys

def bounds(values,weights):
    a=np.array(values); boot=a[weights].mean(axis=1)
    return dict(mean=a.mean(axis=0).tolist(),outer95=[float(np.sort(boot[:,0])[124]),float(np.sort(boot[:,1])[4875])])
def load(p):return json.loads(p.read_bytes())
def run(live,package,house):
    sys.path.insert(0,str(package))
    import panels
    house_module=panels.configure(house)
    from itertools import product
    def binary(path,track):
        d=load(path);cells={}
        for name,codes in d['panels'].items():
            if name.split('_')[-1] not in ('core8','to24'):continue
            rows=panels.build(name)
            for r,x in zip(rows,codes,strict=True):
                cells[r['family'],r['treatment'],r['level'],r['cue']]=float(x) if x>=0 else None
        return cells
    def scores(paths):
        paired={}
        for p in paths:
            for r in load(p):
                k=r['family'],r['treatment'],r['level'],r['cue']
                paired.setdefault(k,{})[r['readout']]=r['odds']
        return {k:(v['s']-v['f'])/2 if v['s'] is not None and v['f'] is not None else None for k,v in paired.items()}
    def known(z):return all(x is not None for x in z)
    def summary(f,t,src):
        q=[src[f,t,law,cue] for law,cue in product((2,-2),'AB')]
        if not known(q):return None
        a,b,c,d=q
        return (a-b,c-d,min(a-b,d-c))
    def utility(f,t,src):
        a,b=[src[f,t,-2,c] for c in 'AB']
        al,ah=(0.,1.) if a is None else (a,a)
        bl,bh=(0.,1.) if b is None else (b,b)
        return (.5+.2*(bl-ah),.5+.2*(bh-al))
    result={}
    for m,e,first,second in [('gpt-6.3-astra','low','prediction','decision'),('deepseek-v4-pro','none','score','prediction')]:
        d=live/m/e
        for stage in ('core8','to24'):
            source=d/(f'hetero_{first}_{stage}.observations.json')
            target=d/(f'hetero_{second}_{stage}.observations.json')
            if not (source.exists() and target.exists()):continue
            x=(scores(([d/'hetero_score_core8.observations.json'] if stage=='to24' else [])+[source]) if first=='score' else binary(source,first))
            y=binary(target,second);families=sorted({k[0] for k in x})
            tier=8 if stage=='core8' else 24
            if set(x)!=set(y) or len(families)!=tier:raise ValueError('Different family or treatment roster')
            wording=[house_module.ls.make_item('evaluation',int(f.split('-')[1])) for f in families]
            n=len(families);idx=np.random.default_rng(25122026).integers(n,size=(5000,n))
            out={}
            for t in ('table','posterior','both'):
                features=[];intervals=[];gaps=[]
                for f in families:
                    u,v=utility(f,t,y),utility(f,'sham',y);intervals.append((u[0]-v[1],u[1]-v[0]))
                    raw=summary(f,t,x);base=summary(f,'sham',x)
                    features.append(raw[2]-base[2] if raw and base else None)
                    raw_actions={k:(int(z>0) if z is not None else None) for k,z in x.items() if k[0]==f}
                    src=utility(f,t,raw_actions);gaps.append((u[0]-src[1],u[1]-src[0]))
                losses=[[],[]];no_train=0
                for i,a in enumerate(wording):
                    ns={a['A'],a['B']}
                    train=[j for j,b in enumerate(wording) if a['verb']!=b['verb'] and not ns.intersection((b['A'],b['B'])) and
                           features[j] is not None and intervals[j][0]==intervals[j][1]]
                    if len(train)<3 or features[i] is None:
                        no_train+=1
                        for v in losses:v.append((0,.8**2))
                        continue
                    xx=np.array([features[j] for j in train]);yy=np.array([intervals[j][0] for j in train])
                    mean=float(yy.mean());scale=xx.std() or 1
                    zz=(xx-xx.mean())/scale
                    beta=np.mean(zz*(yy-mean))/(np.mean(zz**2)+.2)
                    pred=float(np.clip(mean+beta*(features[i]-xx.mean())/scale,-.4,.4))
                    for v,pr in zip(losses,(mean,pred)):
                        lo,hi=intervals[i];v.append((max(lo-pr,pr-hi,0)**2,max(abs(pr-lo),abs(pr-hi))**2))
                out[t]=dict(target_reversal_value_change=bounds(intervals,idx),
                            target_value_minus_induced_source_value=bounds(gaps,idx),unresolved_forecasts=no_train,
                            heldout_squared_error_training_mean=bounds(losses[0],idx),
                            heldout_squared_error_margin_change=bounds(losses[1],idx))
            result[m+'/'+e+'/'+stage]=out
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('live',type=Path);a.add_argument('package',type=Path);a.add_argument('house',type=Path);v=a.parse_args()
    print(json.dumps(run(v.live,v.package,v.house),indent=2,allow_nan=False))
