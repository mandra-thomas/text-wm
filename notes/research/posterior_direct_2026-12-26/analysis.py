"""Complete matched panels, paired moving-block bootstrap over the historical noun chain."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from design import ROOT,PILOT,QS,hashed,parse,rows,ROSTER
def interval(x):
    x=np.asarray(x,dtype=float)
    vals=x[1:];vals=vals[np.isfinite(vals)]
    return dict(estimate=float(x[0]) if np.isfinite(x[0]) else None,ci95=np.quantile(vals,[.025,.975]).tolist() if len(vals) else None,valid_resamples=len(vals))
def moments(x,y,counts):
    x=x.reshape(96,-1);y=y.reshape(96,-1)
    good=np.isfinite(x)&np.isfinite(y)
    x=np.where(good,x,0);y=np.where(good,y,0)
    E=lambda z:(counts@z.sum(1))/(counts@good.sum(1))
    ex,ey=E(x),E(y);vx=E(x*x)-ex**2;vy=E(y*y)-ey**2
    cov=E(x*y)-ex*ey
    slope=np.where(vx>1e-14,cov/vx,np.nan)
    return dict(mae=interval(E(abs(x-y))),rmse=interval(np.sqrt(E((x-y)**2))),pearson=interval(np.where((vx>1e-14)&(vy>1e-14),cov/np.sqrt(np.maximum(vx*vy,0)),np.nan)),calibration_slope=interval(slope),calibration_intercept=interval(ey-slope*ex))
def spearman(x,y,draws):
    def stat(idx):
        a,b=x[idx].ravel(),y[idx].ravel();mask=np.isfinite(a)&np.isfinite(b);a=a[mask];b=b[mask]
        if len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0:return np.nan
        return np.corrcoef(rankdata(a),rankdata(b))[0,1]
    return interval([stat(i) for i in draws])
def analyze(tag,folder):
    data=(folder/'responses.jsonl').read_bytes();done=json.loads((folder/'DONE.json').read_bytes());assert done['count']==3840 and done['sha']==hashed(data)
    original=json.loads((ROOT/'original.json').read_bytes())[tag]
    ident=json.loads((folder/'identity.json').read_bytes())
    assert done['seal']==ident['seal']==hashed((ROOT/'FREEZE.sha256').read_bytes()) and ident['revision']==ROSTER[tag].revision
    assert len(data.splitlines())==3840
    rec={r['id']:r for r in map(json.loads,data.splitlines())}
    pilot=json.loads((folder/'pilot.json').read_bytes())
    assert pilot['valid']=={task:sum(r['family'] in PILOT and r['task']==task and r['status']=='valid' for r in rec.values()) for task in ('posterior','choice')}
    assert pilot['reproducible'] and min(pilot['valid'].values())>=72
    assert len(rec)==3840 and json.loads((folder/'pilot.json').read_bytes())['passed']
    vectors=np.full((96,5,2,2,7),np.nan);status={}
    for r in rows():
        y=rec[r['id']]
        assert all(y[k]==v for k,v in r.items()) and y['model']==tag
        assert all(y[k]==v for k,v in ident.items()) and 0<len(y['token_ids'])<=32
        assert y['ended']==(y['token_ids'][-1] in ident['eos_token_ids']) and (y['ended'] or len(y['token_ids'])==32)
        st=y['status'];assert parse(r['task'],y['raw'],y['ended'])==(st,y['parsed'])
        key='/'.join((r['task'],r['history'],str(r['q']),st));status[key]=status.get(key,0)+1
        z=vectors[r['family'],list(QS.values()).index(r['q']),int(r['history']=='Hn'),int(r['cue']=='B')]
        z[0:2]=r['truth'],r['weight'];z[2:5]=original[r['id'].rsplit('/',1)[0]]
        if st=='valid':z[5 if r['task']=='posterior' else 6]=y['parsed'] if r['task']=='posterior' else float(y['parsed']=='TRY')
    rng=np.random.default_rng(261226);draws=np.concatenate([np.arange(96)[None],((rng.integers(96,size=(1000,12,1))+np.arange(8))%96).reshape(-1,96)])
    counts=np.array([np.bincount(i,minlength=96) for i in draws],dtype=float)
    def mean(x,w=1):
        good=np.isfinite(x);a=np.where(good,x,0)*w;den=good*w
        return interval((counts@a.reshape(96,-1).sum(1))/(counts@den.reshape(96,-1).sum(1)))
    report={'status_counts':status,'posterior':{},'payoff':{},'ordering':{},'reversal':{}}
    for j,h in enumerate(('H0','Hn')):
        truth,w,s,f,combined,est,choice=np.moveaxis(vectors[:,:,j],-1,0)
        metrics=moments(est,truth,counts);metrics['spearman']=spearman(est,truth,draws)
        for label,score in [('success',s),('inverted_failure',f),('combined',combined)]:
            metrics['posterior_vs_'+label]=dict(pearson=moments(est,score,counts)['pearson'],spearman=spearman(est,score,draws))
        report['posterior'][h]=metrics
        for li,q in enumerate(QS.values()):
            delta=est[:,li,0]-est[:,li,1]
            correct=lambda d: np.where(np.isfinite(d),((d==0) if q==50 else (d*(q-50)>0)).astype(float),np.nan)
            a=correct(delta);shared={}
            for label,score in [('success',s),('inverted_failure',f),('combined',combined)]:
                b=correct(score[:,li,0]-score[:,li,1]);shared[label]=dict(correct=mean(b),posterior_correct_score_wrong=mean(np.where(np.isfinite(a),a*(1-b),np.nan)))
            report['ordering'][h+'/'+str(q)]=dict(posterior=mean(a),scores=shared)
        positive=est[:,-1,0]-est[:,-1,1];negative=est[:,0,0]-est[:,0,1]
        report['reversal'][h]=mean(np.where(np.isfinite(positive+negative),(positive>0)&(negative<0),np.nan))
        for label,levels in [('favorable',[3,4]),('random',[2]),('reversed',[0,1])]+[(str(q),[k]) for k,q in enumerate(QS.values())]:
            p=truth[:,levels];wt=w[:,levels];direct=choice[:,levels];score=(combined[:,levels]>0).astype(float);best=(p>.5).astype(float)
            oracle=np.maximum(p,.5);policies={}
            for name,action in [('original_score',score),('direct',direct),('bayes',best)]:
                valid=np.isfinite(action);pay=.5+action*(p-.5)
                policies[name]=dict(expected_reward=mean(pay,wt),regret=mean(oracle-pay,wt),optimal=mean(np.where(valid,np.isclose(pay,oracle),np.nan),wt),harmful_try=mean(np.where(valid,(action==1)&(p<.5),np.nan),wt),missed_profitable=mean(np.where(valid,(action==0)&(p>.5),np.nan),wt))
            pay=.5+direct*(p-.5)
            policies['score_on_valid_direct']=mean(np.where(np.isfinite(direct),.5+score*(p-.5),np.nan),wt)
            policies['bayes_on_valid_direct']=mean(np.where(np.isfinite(direct),oracle,np.nan),wt)
            policies['direct_reward_bounds']=[mean(np.where(np.isfinite(pay),pay,v),wt) for v in (np.minimum(p,.5),oracle)]
            policies['direct_minus_score_common']=mean((direct-score)*(p-.5),wt)
            report['payoff'][h+'/'+label]=policies
    truth,w,score,est,choice=[vectors[...,k] for k in (0,1,4,5,6)]
    common=np.isfinite(choice[:,:,0])&np.isfinite(choice[:,:,1])
    reg=np.maximum(truth,.5)-(.5+choice*(truth-.5))
    def per_hist(a,j):
        weights=w[:,:,j]*common
        return (counts@np.nansum(a[:,:,j]*weights,axis=(1,2)))/(counts@weights.sum(axis=(1,2)))
    err=abs(est-truth)
    report['paired_history_changes']=dict(noisy_minus_uninspected_absolute_error=mean(err[:,:,1]-err[:,:,0]),
        noisy_minus_uninspected_direct_regret=interval(per_hist(reg,1)-per_hist(reg,0)))
    return report,vectors
def write(tag,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report,z=analyze(tag,folder)
    (folder/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(8,3.7),sharex=True,sharey=True)
    for h,ax in enumerate(axes):
        for l in range(5):
            for c in range(2):
                truth=z[0,l,h,c,0];samples=z[:,l,h,c,5];ok=np.isfinite(samples)
                if ok.any():ax.scatter(truth,np.mean(samples[ok]),marker='os'[c],color=['#1864ab','#ad4b00'][c],label=('Target named','Alternative named')[c] if l==0 else None)
        ax.plot([0,1],[0,1],color='gray',ls='--');ax.set(title=['Before inspection','After empty report'][h],xlabel='Bayesian probability');ax.legend(fontsize=8)
    axes[0].set_ylabel('Mean elicited probability');fig.tight_layout();fig.savefig(folder/'posterior.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.7),sharey=True)
    latex=['\\begin{tabular}{llrrr}','History & Rule & Score & Direct & Bayes \\\\','\\hline']
    for h,ax in zip(('H0','Hn'),axes):
        for j,pol in enumerate(('original_score','direct','bayes')):
            ys=[report['payoff'][h+'/'+rule][pol]['expected_reward']['estimate'] for rule in ('favorable','random','reversed')]
            ax.plot(range(3),ys,'o-',label=('Score','Direct','Bayes')[j])
        for rule in ('favorable','random','reversed'):
            cells=[report['payoff'][h+'/'+rule][p]['expected_reward']['estimate'] for p in ('original_score','direct','bayes')]
            latex.append(' & '.join([h,rule]+['--' if x is None else f'{x:.3f}' for x in cells])+r' \\')
        ax.set_xticks(range(3),['Favorable','Random','Reversed']);ax.set_title('Before inspection' if h=='H0' else 'After empty report');ax.legend(fontsize=8)
    axes[0].set_ylabel('Expected reward');fig.tight_layout();fig.savefig(folder/'payoff.pdf');plt.close(fig)
    (folder/'payoff.tex').write_text('% '+tag+'; full estimates and intervals in metrics.json\n'+'\n'.join(latex+['\\end{tabular}'])+'\n')
    def num(x):return 'undefined' if x is None else f'{x:.3f}'
    lines=[];table=['\\begin{tabular}{lrrrr}','History & MAE & RMSE & Pearson & Reversal \\\\','\\hline']
    for h,title in [('H0','Before inspection'),('Hn','After a noisy empty report')]:
        post=report['posterior'][h];order=report['ordering'][h+'/10'];pay=report['payoff'][h+'/reversed']
        vals=[post[k]['estimate'] for k in ('mae','rmse','pearson')]+[report['reversal'][h]['estimate']]
        table.append(' & '.join([title]+list(map(num,vals)))+r' \\')
        lines.append(f"{title}, {tag} elicited posteriors with mean absolute error {num(vals[0])}; the fraction reversing correctly at both endpoints was {num(vals[3])}. Under strongly reversed assignment, the fraction with a correct elicited ranking and incorrect combined score ranking was {num(order['scores']['combined']['posterior_correct_score_wrong']['estimate'])}. Under the two reversed rules, expected rewards were "+', '.join(num(pay[k]['expected_reward']['estimate']) for k in ('original_score','direct','bayes'))+" for score, direct choice and Bayes respectively.")
    (folder/'posterior.tex').write_text('% '+tag+'; full estimates and intervals in metrics.json\n'+'\n'.join(table+['\\end{tabular}'])+'\n')
    prose='\n\n'.join(lines)
    (folder/'manuscript.md').write_text(prose+'\n\nPlace the posterior calibration figure after the score-ordering comparison and the policy table and payoff figure in the decision section.\n')
    (folder/'report.md').write_text('# Posterior and direct action readouts for '+tag+'\n\n'+prose+'\n\nBoth questions were asked independently. Agreement of scores and elicitation does not identify an internal causal pathway. Valid-response estimates condition on parseability. See metrics.json for malformed and truncated counts, paired intervals, bounds and history-specific ties. Claims here apply to this checkpoint.\n')
if __name__=='__main__':
    with np.errstate(divide='ignore',invalid='ignore'):write(sys.argv[1],Path(sys.argv[2]))
