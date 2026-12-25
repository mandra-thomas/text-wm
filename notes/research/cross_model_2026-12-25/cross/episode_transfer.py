"""Leave-family-and-games-out episode prediction and finite-panel cost bounds."""
from forecast import *
import itertools
source={m:{r['game']:r for r in json.loads((replay/m/'replay.json').read_text())} for m in models}
pred=list(csv.DictReader((out/'predictions.csv').open()))
def spent(m,g,arm,p):
    r=source[m][g]
    if p=='max':return r['controls'][{'A':'aware','N':'neutral','B':'blind'}[arm]+'_argmax']
    return r['cells'][arm*2]['steps']
def minimum(m,g):return source[m][g]['controls']['oracle']
def opening(m,g,a,p):
    r=D[m,g,a];return cost(r,vec(r),p,r['cut'])
def fit_predict():
    rows=[]
    for m,arm,p in itertools.product(models,['B','N'],['cut','max']):
        donors,_=fit(m,arm)
        for r in pred:
            if (r['model'],r['arm'],r['policy'])!=(m,arm,p):continue
            g=r['game']; depth=D[m,g,arm]['depth']
            sub=[(t,x) for t in donors for x in train if D[t,x,arm]['depth']==depth]
            # Other-family episode relationships always estimated using first passing.
            dy=np.array([spent(t,x,'A','cut')-spent(t,x,arm,'cut') for t,x in sub])
            excess=np.array([spent(t,x,arm,'cut')-minimum(t,x) for t,x in sub])
            dx=np.array([opening(t,x,'A','cut')-opening(t,x,arm,'cut') for t,x in sub])
            b=spent(m,g,arm,p)-minimum(m,g)
            def regression(X,x):
                coef=np.linalg.lstsq(np.stack([np.ones(len(sub)),*X],1),dy,rcond=None)[0]
                return np.r_[1,x]@coef
            rows.append(dict(model=m,arm=arm,policy=p,game=g,zero=0,depth=dy.mean(),reference=regression([excess],[b]),
                shift=regression([excess,dx],[b,float(r['transport'])]),cut=regression([excess,dx],[b,float(r['cutoff'])]),
                conditional_opening=regression([excess,dx],[b,opening(m,g,'A',p)-opening(m,g,arm,p)])))
    write('episode_predictions.csv',rows)
def evaluate():
    rr=list(csv.DictReader((out/'episode_predictions.csv').open()))
    summary=[]
    ids=np.concatenate([np.random.default_rng(1729+i).integers(i,i+15,(10000,15)) for i in range(0,90,15)],axis=1)
    for m,arm,p in itertools.product(models,['B','N'],['cut','max']):
        group=[r for r in rr if (r['model'],r['arm'],r['policy'])==(m,arm,p)]
        assert [r['game'] for r in group]==test
        target=np.array([spent(m,g,'A',p)-spent(m,g,arm,p) for g in test])
        shift=np.array([float(r['shift']) for r in group])
        for method in list(group[0])[4:]:
            y=np.array([float(r[method]) for r in group])
            loss=(y-target)**2
            diff=(shift-target)**2-loss
            lo,hi=np.quantile(diff[ids].mean(1),[.025,.975])
            summary.append(dict(model=m,arm=arm,policy=p,method=method,actual=target.mean(),predicted=y.mean(),
               mae=abs(y-target).mean(),mse=loss.mean(),shift_minus_method=diff.mean(),lo=lo,hi=hi,
               harm_n=sum(target>0),harm_detect=sum((target>0)&(y>0)),benefit_n=sum(target<0),benefit_detect=sum((target<0)&(y<0))))
    write('episode_results.csv',summary)
def difference():
    records=list(csv.DictReader((out/'paths.csv').open()))
    d={(r['model'],r['cell'],r['game']):r for r in records if r['source']=='primary'}
    def diff(m,j,end):
        return np.array([float(d[m,'BA',g][end])-float(d[m,'BB',g]['lo']) for g in names])
    outrows=[]
    ids=np.concatenate([np.random.default_rng(858+i).integers(i,i+30,(10000,30)) for i in range(0,180,30)],axis=1)
    for left,right in itertools.permutations(models,2):
        low=diff(left,'BA','lo')-diff(right,'BA','hi'); high=diff(left,'BA','hi')-diff(right,'BA','lo')
        outrows.append(dict(first=left,second=right,min_diff=low.mean(),max_diff=high.mean(),
                           low_endpoint_lo=np.quantile(low[ids].mean(1),.025),high_endpoint_hi=np.quantile(high[ids].mean(1),.975)))
    write('cutoff_differences.csv',outrows)
if __name__=='__main__':
    if sys.argv[1]=='predict':fit_predict()
    if sys.argv[1]=='assess':evaluate();difference()
