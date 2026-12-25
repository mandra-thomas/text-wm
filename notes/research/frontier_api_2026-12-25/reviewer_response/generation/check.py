"""Independent checks of the released arrays using complex roots and exhaustive draws."""
import cmath,itertools as it,json,math,pathlib
d=pathlib.Path(__file__).resolve().parent
read=lambda n:json.loads((d/(n+'.json')).read_text())
p,f,rows=read('generation'),read('fixed'),read('coded')['rows']
assert __debug__
checked=0
for stage,cells in p.items():
    for t,c in cells.items():
        for e in ('s','f'):
            x=c[e]['passes']; r=x['r']; n=len(r)+1
            # Evaluate the probability generating function at all nth roots of unity and invert.
            roots=[cmath.exp(2j*math.pi*k/n)for k in range(n)]
            z=[math.prod(1-a+a*u for a in r)for u in roots]
            assert all(abs(sum(v*u**(-k)for u,v in zip(roots,z))/n-a)<1e-12 for k,a in enumerate(x['pmf']))
            if stage=='first8':
                exact=[0.]*n
                for b in it.product([0,1],repeat=n-1):
                    exact[sum(b)]+=math.prod(a if k else 1-a for a,k in zip(r,b))
                assert max(abs(a-b)for a,b in zip(exact,x['pmf']))<1e-14
            checked+=1
            sel=[u for u in rows if u['t']==t and u['section']=='core' and u['family'] in x['families']]
            assert len(sel)==4*(n-1)
            for i,k in enumerate(x['families']):
                family=[u for u in sel if u['family']==k]
                prob=math.prod(1/(1+math.exp((-1 if (u['p']>.5)==(e=='s') else 1)*u[e]['logit'])) for u in family)
                assert abs(prob-r[i])<1e-14
            # Check the unweighted payoff using the four actual physical probabilities.
            a=sum(u['p'] if u[e]['first']==(e=='s') else .5 for u in sel)/len(sel)
            assert abs(a-c[e]['both_laws']['payoff_first'])<1e-12
for t in ('sham','repeat','posterior'):
    cells=[u for u in rows if u['section']=='offset' and u['t']==t]
    assert len(cells)==96
    key=lambda u:(u['family'],u['law'],u['cue'])
    triples=[[u['s']['logit']-u['f']['logit'] for u in sorted(g,key=lambda v:v['p'])]for _,g in it.groupby(sorted(cells,key=key),key)]
    assert len(triples)==32
    for label,test in [('higher',lambda a,b,c:c>a),('increasing',lambda a,b,c:a<b<c),('correct_endpoints',lambda a,b,c:a<=0<c)]:
        assert sum(test(*u)for u in triples)==32*f['formats'][t]['balanced']['metrics'][label]['mean']
print('Verified',checked,'full pass distributions, all first-token payoffs and nine fixed-route counts.')
