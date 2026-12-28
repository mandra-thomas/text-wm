"""Check primary outcomes independently from the compact measurements."""
import json,gzip,math,sys
from pathlib import Path
from statistics import mean
def check(stage,rows,data,res):
    def gap(r):return data[r['id']]['logits'][0]-data[r['id']]['logits'][1]
    if stage=='A':
        from panel import panel
        rows=[r for r in panel() if r['split']=='pilot']
        for arm in ['examples','frequency','mechanism']:
            x={(r['family'],r['t'],r['c'],r['v'],r['pol']):gap(r) for r in rows if r['arm']==arm}
            hits=[]
            for f in sorted(set(r['family'] for r in rows)):
                hits.append(all(sum(x[f,t,c,v,p]*(-1 if (c!=t)^(p=='f') else 1) for c in (0,1) for p in 'sf')*(1-2*v)>0 for t in (0,1) for v in (0,1)))
            assert sum(hits)==res['paired'][arm]['joint_n']
        return
    if stage=='B':
        for a in ['hist','count','rel','explicit','supplied']:
            for w in ['state','outcome']:
                g=[r for r in rows if r['source']=='diag' and r['primary'] and r['kind']==w and r['arm']==a and r['n']==8 and not r['perm'] and r['rule']!='N']
                assert len(g)==128
                hits=[]
                for i in range(16):
                    hits.append(all(sum(gap(r)*(-1 if (r['cue']!=r['target'])^(r['pol']=='f') else 1) for r in g if r['i']==i and r['rule']==v)*(1 if v=='F' else -1)>0 for v in 'FR'))
                assert mean(hits)==res['joint'][a+'/8/'+w+'/paired']['joint']['mean']
        for k in ['decision','forecast']:
            for a in ['hist','count','rel','explicit']:
                g=[r for r in rows if r['arm']==a and r['kind']==k];assert len(g)==64
                def payoff(r):
                    z=data[r['id']]['answer']
                    attempt=z is not None and (z==r['try_label'] if k=='decision' else z>50)
                    return r['p'] if attempt else .5
                assert math.isclose(mean(map(payoff,g)),res['policy'][a+'/8/both/'+k]['payoff']['mean'])
    else:
        for k in (['paired','choice','short'] if stage=='C' else ['deliberate']):
            g=[r for r in rows if r['rule']!='N' and r['mode']==('score' if k=='paired' else k)]
            rewards=[];orders=[]
            for i in sorted({r['i'] for r in g}):
                for o in [0,1]:
                    ok=True
                    for v in 'FR':
                        pts=[]
                        for m in (True,False):
                            z=[r for r in g if (r['i'],r['order'],r['rule'],r['match'])==(i,o,v,m)]
                            if k=='paired':t=sum(gap(r)*(1 if r['pol']=='s' else -1) for r in z)
                            else:
                                a=data[z[0]['id']]['answer']
                                t=None if a is None else int(a==z[0].get('try_label','Yes'))
                            pts.append(t)
                            take=t is not None and t>0
                            rewards.append(.5 if not take else .9 if (v=='F')==m else .1)
                        ok=ok and None not in pts and ((pts[0]>pts[1]) if v=='F' else (pts[0]<pts[1]))
                    orders.append(ok)
            assert mean(orders)==res['joint'][k]['joint']['mean']
            assert math.isclose(mean(rewards),res['policy'][k+'/informative']['payoff']['mean'])
if __name__=='__main__':
    st,snap,folder=sys.argv[1:];snap=Path(snap);folder=Path(folder)
    sys.path.insert(0,str(snap))
    rows=[] if st=='A' else list(map(json.loads,gzip.open(snap/(st+'.jsonl.gz'))))
    check(st,rows,json.loads((folder/'data.json').read_bytes()),json.loads((folder/'metrics.json').read_bytes()))
    print('Primary results reproduced')
