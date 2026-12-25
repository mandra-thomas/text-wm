"""Supplemental utility, numerical robustness and response-curve calculations."""
from collections import defaultdict
import csv
import gzip
import numpy as np
from analyze import BASE, FREQ, HIST, SCALE, load_cells, write


def utility(matrices, laws, hist, quarters):
    # Conditional joint counts for all law/family/cue triples, equal law weights.
    present, empty = HIST[hist]
    scores = np.concatenate(matrices)
    weights = []
    for law in laws:
        a, b = FREQ[law]
        positive = (4-quarters)*present*np.array([a,20-a])
        negative = quarters*empty*np.array([b,20-b])
        weights.append(positive-negative)
    weights = np.repeat(np.stack(weights), len(matrices[0]), axis=0)
    denominator = 4*20*(present+empty)*len(scores)
    decline = quarters/4
    blind = max(decline,present/(present+empty))
    oracle = decline+np.maximum(weights,0).sum()/denominator
    result = dict(decline=decline,blind=blind,oracle=oracle)
    grid = np.r_[scores.min()-1,np.unique(scores)]
    curve = (scores.ravel()[None,:] > grid[:,None]) @ weights.ravel()
    rules = {'zero':weights[scores>0].sum(),'up':curve.max(),'down':weights.sum()-curve.min()}
    for name, gain in rules.items():
        payoff = decline+gain/denominator
        result[name] = payoff
        result[name+'_regret'] = max(0,oracle-payoff)
        result[name+'_recovery'] = (payoff-blind)/(oracle-blind) if oracle>blind+1e-14 else ''
    return result


def stress(scores, level, hist):
    a,b = FREQ[level]
    present,empty = HIST[hist]
    weights = np.array([a,20-a])*present-np.array([b,20-b])*empty
    den = 40*(present+empty)*len(scores)
    direction = np.sign(weights)
    def payoff(data):
        numbers = np.unique(data)
        grid = np.r_[numbers.min()-1,numbers]
        counts = [len(scores)-np.searchsorted(np.sort(x),grid,side='right') for x in data.T]
        return .5+np.max(weights @ np.array(counts))/den
    result = dict(distinct=len(np.unique(scores)),ties_zero=int((scores==0).sum()),
                  marginal_ties=int((scores[:,0,None]==scores[:,1]).sum()),
                  marginal_near=int((abs(scores[:,0,None]-scores[:,1])<=4).sum()))
    for epsilon, suffix in [(2,'micro'),(2000,'milli')]:
        for sgn, label in [(-1,'low'),(1,'high')]:
            change = epsilon*sgn*direction
            result['up_'+suffix+'_'+label] = payoff(scores+change)
            result['down_'+suffix+'_'+label] = payoff(-scores+change)
            result['zero_'+suffix+'_'+label] = .5+((scores+change>0)*weights).sum()/den
    return result


def binary_check():
    # Conventional binary64 reconstruction of stored decimal log-probabilities.
    cells = defaultdict(list)
    with gzip.open(BASE/'inputs.csv.gz','rt') as file:
        for row in csv.DictReader(file):
            if row['level']=='m':
                continue
            scores = []
            for x in 'AB':
                sy,sn,fy,fn = (int(row[q+x+'_'+t])/1e6 for q in 'sf' for t in ['yes','no'])
                scores.append(((sy-sn)-(fy-fn))*.5)
            cells[row['model'],row['arm'],row['level'],row['hist']].append(scores)
    return {key:np.array(v) for key,v in cells.items()}


def main():
    cells = load_cells()
    binary = binary_check()
    utility_rows, precision, shape = [], [], []
    for (model,arm,level,hist,direction), matrix in cells.items():
        if direction != 'S' or level == 'm':
            continue
        index = dict(model=model,arm=arm,level=level,hist=hist)
        result = stress(matrix,level,hist)
        fp = binary[model,arm,level,hist]
        fp_value = utility([fp],[level],hist,2)
        result.update(binary_zero=fp_value['zero'],binary_up=fp_value['up'],binary_down=fp_value['down'],
                      binary_zero_flips=int(((fp>0)!=(matrix>0)).sum()),
                      binary_pair_flips=int((np.sign(fp[:,0]-fp[:,1])!=np.sign(matrix[:,0]-matrix[:,1])).sum()))
        precision.append(dict(**index,**result))
        sets = [[level]]
        if level in ('1','2'):
            sets.append(['-'+level,level])
        for laws in sets:
            matrices = [cells[model,arm,s,hist,direction] for s in laws]
            for quarters in range(1,4):
                utility_rows.append(dict(model=model,arm=arm,laws='/'.join(laws),hist=hist,
                                         **utility(matrices,laws,hist,quarters)))
        if level=='2':
            levels = ['-2','0','2'] if arm=='card' else ['-2','-1','0','1','2']
            scores = np.stack([cells[model,arm,s,hist,direction] for s in levels])/SCALE
            contrasts = scores[:,:,0]-scores[:,:,1]
            slopes = np.diff(contrasts,axis=0)/(8*np.log(3)/(len(levels)-1))
            for l,r,slope in zip(levels,levels[1:],slopes):
                shape.append(dict(model=model,arm=arm,hist=hist,left=l,right=r,
                                  mean_slope=slope.mean(),positive=int(sum(slope>0)),ties=int(sum(slope==0)),
                                  all_segments_positive=int(sum(np.all(slopes>0,axis=0)))))
    write('precision',precision)
    write('utilities',utility_rows)
    write('segments',shape)


if __name__ == '__main__':
    main()
