"""Equal-posterior routes in the law intervention primary panels."""
from collections import defaultdict
from fractions import Fraction
from itertools import product

def measures(rows,bits,summary):
    groups=defaultdict(dict)
    for row,v in zip(rows,bits,strict=True):
        p=Fraction(*row['posterior']);prior=Fraction(*row['prior'])
        if row['hist']!='H0' or prior!=Fraction(1,2): raise ValueError('core route scope')
        likelihood=Fraction(9 if row['level']==2 else 1,10)
        if row['cue']=='B':likelihood=1-likelihood
        if likelihood!=p:raise ValueError('core physical posterior')
        key=row['family'],row['treatment'],p
        if row['cue'] in groups[key]:raise ValueError('duplicate posterior route')
        groups[key][row['cue']]=[v] if v in (0,1) else [0,1]
    out=defaultdict(lambda:defaultdict(list))
    for (fam,t,p),g in sorted(groups.items()):
        if set(g)!={'A','B'}:raise ValueError('incomplete routes')
        possible=list(product(g['A'],g['B']))
        for field,fn in [('disagreement',lambda a,b:abs(a-b)),('target_minus_other',lambda a,b:a-b),
                         ('correct_fraction',lambda a,b:((a==int(p>0.5))+(b==int(p>0.5)))/2)]:
            values=[fn(a,b) for a,b in possible]
            out[t+'/'+str(p)][field].append([min(values),max(values)])
    return {cell:{metric:summary(rows) for metric,rows in data.items()} for cell,data in out.items()}
