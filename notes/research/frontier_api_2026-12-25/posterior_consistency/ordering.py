"""Native-unit paired ordering and common increasing-cutoff payoff, per presentation."""
from collections import defaultdict
from itertools import product

def ceiling(pairs,reverse):
    # All houses have two equally frequent cues. Relative to passing at .5, a
    # beneficial attempt earns .4 and an adverse attempt costs .4.
    n=len(pairs)
    known=[(a,(-1 if reverse else 1)*sign) for pair in pairs for a,sign in zip(pair,[1,-1]) if a is not None]
    counts=defaultdict(int)
    for x,sign in known:counts[x]+=sign
    cum=best=0
    for x in sorted(counts,reverse=True):
        cum+=counts[x];best=max(best,cum)
    adverse=sum(1 for pair in pairs if pair[0 if reverse else 1] is None)
    benefit=sum(1 for pair in pairs if pair[1 if reverse else 0] is None)
    return [max(.5,.5+.2*(best-adverse)/n),min(.7,.5+.2*(best+benefit)/n)]

def run(rows):
    groups=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        cell=groups[r['treatment']][r['family']].setdefault((r['level'],r['cue']),{})
        if r['readout'] in cell:raise ValueError('Duplicate score polarity')
        cell[r['readout']]=r['odds']
    out={}
    for t,gs in groups.items():
        units=[];positive=[];reverse=[]
        for f,g in sorted(gs.items()):
            scores={}
            for k in product([2,-2],'AB'):
                a,b=g[k]['s'],g[k]['f']
                scores[k]=None if a is None or b is None else (a-b)/2
            pos=[scores[2,c] for c in 'AB'];rev=[scores[-2,c] for c in 'AB']
            positive.append(pos);reverse.append(rev)
            entry={'family':f,'positive':pos,'reversed':rev}
            dp=None if None in pos else pos[0]-pos[1]
            dm=None if None in rev else rev[0]-rev[1]
            if dp is not None and dm is not None:
                b,r=(dp+dm)/2,(dp-dm)/2
                entry.update(B=b,R=r,M=min(dp,-dm),strict=dp>0 and dm<0)
            else:entry['strict']=False if (dp is not None and dp<=0) or (dm is not None and dm>=0) else None
            units.append(entry)
        out[t]=dict(units=units,joint_strict_count=[sum(a['strict'] is True for a in units),sum(a['strict'] is not False for a in units)],
                    positive_increasing_ceiling=ceiling(positive,False),reversed_increasing_ceiling=ceiling(reverse,True))
    return out
