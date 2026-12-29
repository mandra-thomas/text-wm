"""Matched inference from a complete verified off-diagonal file and the two historical panels."""
from replay import *
def effects(archive,new):
 d={}
 for st,m,i,b,arm,o,e,n,c,t,v,y,no,_ in archive:
    if st not in ['original','reference64'] or m!='gemma' or arm!='bare' or n not in ('F','R'):continue
    if st=='reference64' and i!=i%32+(32 if i%4 in (1,2) else 0):continue
    f=int(st=='reference64');d[i%32,f,f,o,n,c,t]=v
 assert len(d)==1024 and len(new)==1024
 for r in new:
    i=r['pair'];f=int(r['context']=='reference64')
    assert r['i']==i+int(f and i%4 in (1,2))*32
    k=i,f,1-f,r['first'],{18:'F',2:'R'}[r['rule']],r['cue'],r['pol']
    y,n=r['logprobs'];assert k not in d;d[k]=round(round(y,6)*1e6)-round(round(n,6)*1e6)
    assert abs(d[k]/1e6-r['score'])<1e-8
 obs=defaultdict(list)
 for i in range(32):
    for h,c in product(range(2),repeat=2):
        def gap(o,n):
            def s(t):return d[i,h,c,o,n,t,'s']-d[i,h,c,o,n,t,'f']
            return s('A')-s('B')
        z=measures([gap(o,r) for o,r in product('AB','FR')])
        for k,v in z.items():
            if not k.startswith('class'):obs[k].append(v)
 rng=np.random.default_rng(291229);weights={n:rng.multinomial(n,[1/n]*n,size=10000)/n for n in (8,32)}
 out={}
 for k,x in obs.items():
    a,b,c,d1=np.array(x).reshape(32,4).T
    y=dict(original_original=a,original_fresh=b,fresh_original=c,fresh_fresh=d1,diagonal=d1-a,code_original=b-a,code_fresh=d1-c,house_original=c-a,house_fresh=d1-b,code=(b-a+d1-c)/2,house=(c-a+d1-b)/2,interaction=d1-c-b+a)
    assert np.allclose(y['code']+y['house'],y['diagonal'],rtol=0,atol=1e-12)
    out[k]={}
    for label,v in y.items():
        b=v.reshape(8,4).mean(1)
        out[k][label]=dict(mean=v.mean(),blocks=b.tolist(),linked_ci=np.percentile(weights[8]@b,[2.5,97.5]).tolist(),pair_ci=np.percentile(weights[32]@v,[2.5,97.5]).tolist(),omit=((sum(b)-b)/7).tolist())
 return out
if __name__=='__main__':
 dump('controlled.json',effects(load(root.parent/'counts/scores.json.gz'),load(root/'crossed.json.gz')))
