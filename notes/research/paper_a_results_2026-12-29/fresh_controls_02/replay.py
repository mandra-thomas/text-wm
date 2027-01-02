"""All counts are per checkpoint. Four ordered presentations are averaged within each fixed setting."""
from collections import defaultdict,Counter
import numpy as np,itertools,csv,json,gzip
from pathlib import Path
signs=(-1,1)
class Stats:
 def __init__(self,blocks=16):
    self.n=blocks;self.data=defaultdict(lambda:np.zeros((blocks,2)))
 def add(self,b,f,sub,cond,metric,val,keep=True,w=1):
    for fmt in [f,'both'] if f!='probe' else [f]:
        a=self.data[fmt,sub,cond,metric]
        if keep:a[b]+=[float(val)*w,w]
 def export(self,d):
    d.mkdir(exist_ok=True,parents=True)
    weights=np.random.default_rng(291529).multinomial(self.n,[1/self.n]*self.n,10000)
    with (d/'estimates.csv').open('w') as f,(d/'blocks.csv').open('w') as g:
        out=csv.writer(f,lineterminator='\n').writerow;block=csv.writer(g,lineterminator='\n').writerow
        head=['format','subset','context','metric'];out(head+['sum','n','blocks','estimate','lower','upper','empty_draws']);block(head+['block','sum','n','without_block'])
        for k,a in sorted(self.data.items()):
            s,t=a.sum(axis=0);u,v=(weights@a).T;ok=v>0
            ci=np.quantile(u[ok]/v[ok],[.025,.975]) if t else ['','']
            out([*k,s,t,int((a[:,1]>0).sum()),s/t if t else '',*ci,int((~ok).sum())])
            for b,(x,y) in enumerate(a):block([*k,b,x,y,(s-x)/(t-y) if t>y else ''])
def analyze(obs,links):
 rows=[z for z in obs if z['p'] in ('q1b','q1h1','q1u','q1f')]
 assert Counter(z['p'] for z in rows)==dict(q1b=512,q1h1=2048,q1u=2048,q1f=512)
 byid={v['id']:v for v in rows};assert len(rows)==len(byid)==len({v['token'] for v in rows})
 index={(v['h'],v['f'],v['l'],v['x'],v['r'],v['d'],v['p'],v['m'] or v['perm']):v for v in rows}
 assert len(index)==len(rows)
 stats=Stats(32);settings={(v['h'],v['f'],v['l'],v['x']) for v in rows};assert len(settings)==256
 for h,f,l,x in sorted(settings):
    b=h//4
    def group(r,d,m,L=l,X=x):
        def g(p,j,u):return index[h,f,L,X,r,j,p,u]
        t=g('q1h1',d,m);fill=byid[links[t['id']]];u=g('q1u',d,int(m==-1))
        assert fill['id']==g('q1f',0,None)['id'] and t['length']==fill['length']
        return dict(bare=g('q1b',0,None),filler=fill,unrelated=u,relevant=t)
    strict=all(group(i,1,1)['bare']['y']==i for i in signs)
    for sub,keep in [('all',True),('bare_pass',strict)]:
        def add(c,z,v,ok=True,w=1):stats.add(b,f,sub,c,z,v,keep and ok,w)
        for d,m in itertools.product(signs,signs):
            seq=[group(i,d,m) for i in signs]
            B={k:int(all(row[k]['y']==i for i,row in zip(signs,seq))) for k in seq[0]}
            for k,v in B.items():add(k,'strict',v,w=.25)
            same=all(v['relevant']['length']==v['unrelated']['length'] for v in seq)
            add('relevance','exact_length_pairs',same,w=.25)
            add('relevance','strict_loss_exact_length',B['unrelated']-B['relevant'],same,w=.25)
            for key,a,c in [('length','bare','filler'),('structure','filler','unrelated'),('relevance','unrelated','relevant')]:
                add(key,'strict_loss',B[a]-B[c],w=.25)
                add(key,'lost_pass',B[a] and not B[c],w=.25);add(key,'gained_pass',B[c] and not B[a],w=.25)
            for i,row in zip(signs,seq):
                X=group(i,d,m,X=-x);L=group(i,d,m,L=-l);other=group(i,d,-m)
                for k,v in row.items():
                    y=v['y'];ok=y==i;w=.25 if k in ('bare','filler') else 1
                    add(k,'accuracy',ok,w=w)
                    for z in ('literal','malformed','truncated','unresolved'):add(k,z,v['kind']==z,w=w)
                    add(k,'chose_X',y==x,w=w);add(k,'chose_first',y==l,w=w)
                    for name,j in [('label',X),('listing',L)]:
                        z=j[k]['y'];valid=None not in (y,z)
                        add(k,name+'_changed',valid and y!=z,w=w);add(k,name+'_unresolved',not valid,w=w)
                    if k=='relevant':add(k,'agreement' if i==m else 'conflict',ok)
                    if k=='unrelated':
                        delta=v['length']-row['relevant']['length'];add(k,'length_difference_tokens',delta)
                        add(k,'length_mismatch',delta!=0);add(k,'absolute_length_difference',abs(delta))
                    if m==1 and k in ('relevant','unrelated'):
                        z=other[k]['y'];valid=None not in (y,z)
                        add(k,'exchange_changed',valid and y!=z);add(k,'exchange_unresolved',not valid)
                        if k=='relevant':add(k,'directed',y==1 and z==-1)
                for a,c in [('bare','filler'),('bare','unrelated'),('bare','relevant'),('filler','unrelated'),('unrelated','relevant')]:
                    u,v=row[a]['y'],row[c]['y'];name=a+'_to_'+c;w=.25 if c=='filler' else 1
                    for lab,flag in [('correct_to_wrong',u==i and v==-i),('wrong_to_correct',u==-i and v==i),('correct_to_invalid',u==i and v is None),('invalid_to_correct',u is None and v==i),('either_invalid',None in (u,v))]:add(name,lab,flag,w=w)
 return stats

if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    with gzip.open(root/'observations.json.gz') as stream:
        rows=json.load(stream)
    links=json.loads((root/'links.json').read_text())
    analyze(rows,links).export(root)
