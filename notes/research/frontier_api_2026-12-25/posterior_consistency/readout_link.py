"""Held-out family forecast from independently elicited predictions to decisions."""
from collections import defaultdict
import re
import numpy as np

def nouns(row):
    text=row['messages'][-1]['content']
    # Both target and alternative are named in the assignment description.
    found=set(re.findall(r'"pick up the ([^"]+)"',text))
    if len(found)!=2:return None
    return found

def study(groups,names):
    """Learn within one model, effort, posterior level and presentation."""
    reports={}
    for cell,channel in groups.items():
        if set(channel)!={'prediction','decision'}:continue
        pred,dec=channel['prediction'],channel['decision']
        if pred.keys()!=dec.keys():raise ValueError('Readout family mismatch')
        if any(len(names.get(f) or ())!=2 for f in pred):
            reports[cell]={'status':'noun purge unverified'};continue
        if any(a!=b for a,b in [*pred.values(),*dec.values()]):
            reports[cell]={'status':'unidentified discrepancy on at least one family','families':len(pred)};continue
        folds=[]
        for f in sorted(pred):
            train=[k for k in pred if k!=f and names[f].isdisjoint(names[k])]
            if len(train)<4:break
            x=np.array([pred[k][0] for k in train]);y=np.array([dec[k][0] for k in train])
            # Fixed regularizer, common [0,1] scale and an unpenalized intercept.
            xc=x-x.mean();b=xc.dot(y-y.mean())/(xc.dot(xc)+1)
            baseline=float(y.mean());observed=dec[f][0]
            estimate=float(np.clip(baseline+b*(pred[f][0]-x.mean()),0,1))
            folds.append(dict(family=f,training=len(train),estimated=estimate,baseline=baseline,
                              observed=observed,prediction_disagreement=pred[f][0]))
        if len(folds)!=len(pred):
            reports[cell]={'status':'insufficient purged training support'};continue
        mse=lambda k:np.mean([(r[k]-r['observed'])**2 for r in folds]).item()
        reports[cell]=dict(status='retrospective held-out families',folds=folds,
                           mse=mse('estimated'),training_mean_mse=mse('baseline'),
                           prediction_disagreement_range=np.ptp([v[0] for v in pred.values()]).item())
    return reports
