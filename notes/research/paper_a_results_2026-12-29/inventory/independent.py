import gzip, json, statistics as st
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent/'counts'
def read(k):
    return json.load(gzip.open(ROOT/(k+'.json.gz')))
scores=read('scores')
answers=read('answers')

def check(panel,n,calc):
    raw={}
    for p,m,h,b,a,o,d,r,c,w,q,y,no,z in scores:
        if (p,m,a)==(panel,'gemma','bare') and r in 'FR':
            assert (h,o,r,c,w) not in raw and d=='-'
            raw[h,o,r,c,w]=[q,y-no,z][calc]
    assert len(raw)==16*n
    rows=defaultdict(list)
    classes=defaultdict(Counter)
    def label(f,r):
        if f==0 or r==0:return 'tied'
        return {(True,False):'correct',(True,True):'fixedA',(False,False):'fixedB',(False,True):'inverted'}[f>0,r>0]
    patterns=Counter()
    for h in range(n):
        pair={(o,r,c):(raw[h,o,r,c,'s']-raw[h,o,r,c,'f'])/2 for o,r,c in product('AB','FR','AB')}
        # Two scales, one for the cue difference and one for its half.
        gap={(o,r):pair[o,r,'A']-pair[o,r,'B'] for o,r in product('AB','FR')}
        if calc==0:
            gap={k:v/1e6 for k,v in gap.items()}
            pair={k:v/1e6 for k,v in pair.items()}
        vals=[]
        names=[]
        for o in 'AB':
            f,r=gap[o,'F'],gap[o,'R']
            names.append(label(f,r))
            if min(f,-r)==0 or (calc==1 and abs(min(f,-r))<1e-5): print('boundary',h,o,f,r)
            vals.append(((f+r)/2,(f-r)/2,min(f,-r)))
            rows['listing'].append(min(f,-r))
            rows['F'].append(f)
            rows['-R'].append(-r)
            rows['mid'].append((f+r)/2)
            rows['abs mid'].append(abs(f+r)/2)
            rows['resp'].append((f-r)/2)
            rows['joint literal'].append(min(pair[o,'F','A'],-pair[o,'F','B'],-pair[o,'R','A'],pair[o,'R','B']))
        (u,s,g),(v,t,i)=vals
        patterns[('+' if g>0 else '0' if g==0 else '-')+('+' if i>0 else '0' if i==0 else '-')]+=1
        ens=min((gap['A','F']+gap['B','F'])/2,-(gap['A','R']+gap['B','R'])/2)
        for col,name in zip(['class1','class2'],names):
            classes[col][name]+=1
            classes['both_listings'][name]+=1
        classes['pair']['|'.join(names)]+=1
        classes['number_correct'][str(names.count('correct'))]+=1
        classes['class_avg'][label(gap['A','F']+gap['B','F'],gap['A','R']+gap['B','R'])]+=1
        rows['margin'].append((g+i)/2)
        rows['ens'].append(ens)
        rows['abs stable'].append(abs(u+v)/2)
        rows['abs pos'].append(abs(u-v)/2)
        rows['abs resp pos'].append(abs(s-t)/2)
        rows['resp invariant'].append((s+t)/2)
        rows['gain'].append(ens-(g+i)/2)
        assert abs(ens-(g+i)/2 - max(0,(abs(u-v)-abs(u+v))/2))<1e-10
    print(panel,calc,patterns)
    if calc==0:
        d=json.load(open(Path(__file__).resolve().parent/'distribution.json'))['gemma/bare/'+panel]
        for k,c in classes.items():
            assert d[k]==dict(c),(k,c,d[k])
        print(classes['both_listings'],classes['class_avg'])
        for k,key in zip(['abs stable','abs pos','resp invariant','margin','ens','gain','abs resp pos','listing','resp','mid','abs mid'],['abs_invariant','abs_position','response','margin','ensemble','gain','abs_Oposition','H_listings','O_listings','M_listings','abs_M_listings']):
            v=rows[k]
            # Linear interpolation of order statistics
            x=sorted(v)
            def quant(p):
                a,b=divmod((len(v)-1)*p,4)
                return (x[a]*(4-b)+x[a+1]*b)/4
            stats=dict(n=len(v),mean=st.mean(v),min=x[0],max=x[-1],q1=quant(1),median=quant(2),q3=quant(3))
            assert all(abs(val-d[key][field])<1e-11 for field,val in stats.items()),(k,stats,d[key])
            print(k,round(st.mean(v),7))
        assert all(v>0 for v in rows['gain'])
        assert all(v>0 for v in rows['ens'])
if __name__=='__main__':
    for p,n in [('original',32),('reference64',64)]:
        for calc in range(3 if n==32 else 2): check(p,n,calc)
    ans={(h,o,r,c):a for m,d,h,o,r,c,a in answers if m=='qwen' and d=='deliberate' and r in 'FR'}
    assert len(ans)==128
    print('qwen',Counter(ans.values()),Counter((r,c,a) for (h,o,r,c),a in ans.items()))
    print('qwen per listing: FA FB RA RB',Counter(tuple(ans[h,o,r,c] for r in 'FR' for c in 'AB') for h,o in product(range(16),'AB')))
    assert sum(m=='qwen' and d=='deliberate' and r in 'FR' for m,d,h,o,r,c,a in answers)==128
    assert all(ans[h,o,r,c]=='No' for h,o in product(range(16),'AB') for r,c in [('F','B'),('R','A')])
    assert Counter((ans[h,o,'F','A'],ans[h,o,'R','B']) for h,o in product(range(16),'AB'))=={('No','No'):9,('Yes','Yes'):9,('No','Yes'):8,('Yes','No'):6}
