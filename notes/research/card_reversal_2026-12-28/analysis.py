"""Retrospective numerical comparison on the earlier 32 matched houses.

Input is the private aligned gap projection, with no model generation required.
The two keys are gemma and qwen. Each maps historical, matched and instruction
to 32 aligned triples of integer listing-averaged gap numerators (quarter
micro-nats). The script exports aggregate statistics only.
"""
from pathlib import Path
import sys,json
from statistics import mean

def analyze(data):
    out={}
    for model in ('gemma','qwen'):
        raw=data[model];d=out[model]={}
        assert set(raw)=={'historical','matched','instruction'}
        for arm in ('historical','matched','instruction'):
            rows=raw[arm]
            assert len(rows)==32 and all(len(row)==3 and all(type(x) is int for x in row) for row in rows)
            f,b,v=[mean(x)/4000000 for x in zip(*rows)]
            joint=lambda r:r[0]>0>r[2]
            stronger=lambda x,y:y[0]-y[2]>x[0]-x[2]
            pairs=list(zip(raw['historical'],rows,strict=True))
            lost=[(x,y) for x,y in pairs if joint(x) and not joint(y)]
            d[arm]=dict(mean_gap_nats=[f,b,v],favorable_minus_random=f-b,reversed_minus_random=v-b,
                midpoint=(f+v)/2,half_difference=(f-v)/2,joint_correct=sum(map(joint,rows)),
                reversed_ties=sum(r[2]==0 for r in rows),lost_vs_bare=len(lost),
                stronger_vs_bare=sum(stronger(*a) for a in pairs),stronger_among_lost=sum(stronger(*a) for a in lost),
                mean_absolute_random_to_reversal=mean(abs(c-b) for a,b,c in rows)/4000000,
                reversal_increases=sum(c>b for a,b,c in rows),
                reversal_decreases=sum(c<b for a,b,c in rows),
                reversal_increases_among_lost=sum(y[2]>y[1] for x,y in lost),
                smaller_absolute_movement=sum(abs(y[2]-y[1])<abs(x[2]-x[1]) for x,y in pairs),
                midpoint_up_vs_bare=sum(y[0]+y[2]>x[0]+x[2] for x,y in pairs))
    return out

if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_bytes())
    print(json.dumps(analyze(data),sort_keys=True,indent=2,allow_nan=False))
