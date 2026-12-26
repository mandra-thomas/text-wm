"""Statistical core for complete, qualified, identifier-keyed score rows.

Use summarize(rows, data, stage). Each row has id, family, arm, rate (18, 10,
2), target and cue (each 0 or 1), and pol (s or f). The input data dictionary
is keyed by id and stores the raw Yes minus No logit in s. Omit unqualified
arms entirely. Retain all rows of every qualified arm.
"""
import itertools
import math
import numpy as np

arms = ['assigned','quoted','unrelated','mark','quoted_other','name']
laws = [18,10,2]


def ceiling(scores,gain):
    # Equal cue, target and law weights. Cutoff above the highest score declines all.
    values, groups = np.unique(scores.ravel(),return_inverse=True)
    curve = np.bincount(groups,weights=np.broadcast_to(gain,scores.shape).ravel())
    return .5 + max(0.,np.cumsum(curve[::-1]).max())/scores.size

def outcomes(x):
    # family, rate (18, 10, 2), target, cue aligned with target or alternative
    d = x[:,:,:,0]-x[:,:,:,1]
    fav,base,rev = d.transpose(1,0,2)
    return dict(joint=((fav>0)&(rev<0)).all(axis=1).astype(float),
                joint_adjusted=((fav>base)&(rev<base)).all(axis=1).astype(float),
                reversed_correct=(rev<0).all(axis=1).astype(float),
                favorable_correct=(fav>0).all(axis=1).astype(float),
                reversed_target_share=(rev<0).mean(axis=1), reversed_target_ties=(rev==0).mean(axis=1),
                favorable_gap=fav.mean(axis=1),baseline_gap=base.mean(axis=1),
                reversed_gap=rev.mean(axis=1),reverse_change=(rev-base).mean(axis=1),
                favorable_change=(fav-base).mean(axis=1),response=(fav-rev).mean(axis=1))

def aggregate(values, draws):
    return {k:{'mean':float(v.mean()),'interval':np.quantile(v[draws].mean(1),[.025,.975]).tolist()} for k,v in values.items()}

def summarize(rows, data, stage):
    families = sorted(set(r['family'] for r in rows))
    n = len(families)
    assert n==dict(pilot=24,confirmation=48)[stage]
    draws = np.random.default_rng(260126).integers(n,size=(4000,n))
    result = {}
    paired = {}
    for arm in arms:
        lookup = {(r['family'], r['rate'], r['target'],r['cue'],r['pol']):data[r['id']]['s'] for r in rows if r['arm']==arm}
        if not lookup:
            continue
        assert len(lookup)==n*24
        scores = np.array([lookup[i,a,t,t^j,p]*(1 if p=='s' else -1)
                           for i,a,t,j,p in itertools.product(families,laws,range(2),range(2),'sf')]).reshape(n,3,2,2,2)
        result[arm] = {}
        for name,x in [('success',scores[...,0]),('failure',scores[...,1]),('paired',scores.mean(-1))]:
            values = outcomes(x)
            if name=='paired':
                paired[arm] = values
            gain = np.array([[[.4,-.4]],[[-.4,.4]]])
            report = aggregate(values,draws)
            report['joint_count'] = int(values['joint'].sum())
            report['cue_means_matched_alternative'] = x.mean(axis=(0,2)).tolist()
            report['ceiling'] = dict(favorable=ceiling(x[:,0],gain[0]),reversed=ceiling(x[:,2],gain[1]),
                                     both=ceiling(x[:,[0,2]],gain))
            result[arm][name] = report
    comparisons = {}
    contrasts = [('mark_minus_assigned',{'mark':1,'assigned':-1}),
                 ('name_minus_mark',{'name':1,'mark':-1}),
                 ('assigned_minus_quoted',{'assigned':1,'quoted':-1}),
                 ('assigned_minus_unrelated',{'assigned':1,'unrelated':-1}),
                 ('role_by_relevance',{'assigned':1,'quoted':-1,'unrelated':-1,'quoted_other':1})]
    for label,coefficients in contrasts:
        if all(k in paired for k in coefficients):
            diff = {k:sum(c*paired[a][k] for a,c in coefficients.items()) for k in paired['mark' if label=='name_minus_mark' else 'assigned']}
            comparisons[label] = aggregate(diff,draws)
            if label=='mark_minus_assigned':
                pos,neg = (int((diff['joint']==i).sum()) for i in (1,-1))
                comparisons[label]['discordances_mark_assigned']=[pos,neg]
                if stage=='confirmation':
                    comparisons[label]['p_two_sided']=min(1.,2*sum(math.comb(pos+neg,i) for i in range(min(pos,neg)+1))/2**(pos+neg))
    return dict(stage=stage,n=n,arms=result,contrasts=comparisons)
