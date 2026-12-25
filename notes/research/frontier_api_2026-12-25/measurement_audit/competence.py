"""Reconstruct four cross-setting pilots and quantify their sensitivity to a single label."""
import gzip,json,itertools,math
from pathlib import Path
from scipy.stats import beta
def sensitivity(n,correct,valid):
    out={'n':n,'correct':correct,'valid':valid}
    out['illustrative_independent_95_lower']=float(beta.ppf(.025,correct,n-correct+1)) if correct else 0.
    out['illustrative_independent_95_upper']=float(beta.ppf(.975,correct+1,n-correct)) if correct<n else 1.
    return out
def generate(folder):
    annotations=json.loads(gzip.decompress((folder/'scientific_design.json.gz').read_bytes()))
    cohorts={}
    for line in gzip.open(folder/'observations.jsonl.gz','rt'):
        r=json.loads(line);s=r['panel']
        if s not in ('alf_pilot','craft_pilot','source_pilot','matched_pilot'):continue
        cohorts.setdefault((r['model'],r['effort'],s),[]).append(r)
    out={}
    for key,rows in sorted(cohorts.items()):
        m,e,stem=key
        if len(rows)!=8:continue
        vals=[]
        for r in rows:
            t=int(annotations[stem][r['id']]['truth']);outcome=r['answer']
            ok=outcome in ('Yes','No') and r['status']=='completed'
            lo,hi=r['log_odds_bounds']
            sign=(lo is not None and lo>0) if t else (hi is not None and hi<0)
            vals.append([t,ok and (outcome=='Yes')==t,ok,sign,r['aligned'],r['answer_mass_bounds'][0],annotations[stem][r['id']]['unit']])
        def tally(v):return [sum(row[1] for row in v if row[0]==t) for t in (0,1)]
        def passes(v,min_total):
            scores=tally(v);return all(row[2] for row in v) and min(scores)>=3 and sum(scores)>=min_total
        thresholds={str(k):passes(vals,k) for k in (6,7,8)}
        flips=0
        for i in range(8):
            copied=[list(v) for v in vals];copied[i][1]=not copied[i][1]
            if copied[i][2] and passes(copied,7)!=thresholds['7']:flips+=1
        o=sensitivity(8,sum(x[1] for x in vals),sum(x[2] for x in vals))
        o.update(independent_units=len(set(x[-1] for x in vals)),correct_per_class=tally(vals),frozen=thresholds['7'],
            sensitivity_only_min_total=thresholds,single_valid_answer_flips_reversing_gate=flips,
            certified_score_signs_per_class=[sum(x[3] for x in vals if x[0]==t) for t in (0,1)])
        out['/'.join(key)]=o
    return out
