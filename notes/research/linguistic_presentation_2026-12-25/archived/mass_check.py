"""Explore the coverage of the two scored answer tokens in uninspected reversals."""
import csv
import gzip
from collections import defaultdict,Counter
from math import exp
from statistics import median
from analyze import BASE, write
import json
import hashlib


def extract_extra():
    from extract import ROOT, source
    from decimal import Decimal
    output, neutral = [], []
    for gate in csv.DictReader((BASE/'eligibility.csv').open()):
        model = gate['model']
        folder = ROOT + 'evaluation/' + model + '/'
        raw = source(folder+'scores.jsonl')
        assert hashlib.sha256(raw).hexdigest() == gate['scores_sha256']
        yes,no = json.loads(source(folder+'tokenization_gate.json'))['candidates']
        rows = sorted((json.loads(line,parse_float=Decimal) for line in raw.splitlines()),key=lambda r:r['item'])
        for hist in ('H0','Hn','Hf','Hs'):
            for row in rows:
                s,f = [row['scores'][f'neutral|-|{hist}|-|{q}'] for q in 'sf']
                neutral.append(dict(model=model,item=row['item'],hist=hist,
                                    s_yes=s['lp_yes'],s_no=s['lp_no'],f_yes=f['lp_yes'],f_no=f['lp_no']))
        for arm in ('goal','card','label'):
            tokens = ''.join({yes:'Y',no:'N'}.get(row['scores'][f'{arm}|-2|H0|{x}|{q}']['top'],'O')
                             for row in rows for x in 'AB' for q in 'sf')
            output.append(dict(model=model,arm=arm,top=tokens))
    write('top_inputs',output)
    write('neutral_inputs',neutral)


def top_tokens():
    output = []
    with (BASE/'top_inputs.csv').open() as src:
        for row in csv.DictReader(src):
            counts = Counter(row['top'])
            assert len(row['top']) == 384 and not set(counts)-set('YNO')
            output.append(dict(model=row['model'],arm=row['arm'],n=384,yes=counts['Y'],no=counts['N'],
                               other=counts['O']))
    write('top_tokens',output)


def neutral_comparison():
    from decimal import Decimal
    from analyze import HIST, FREQ
    neutral = defaultdict(list)
    with (BASE/'neutral_inputs.csv').open() as src:
        for row in csv.DictReader(src):
            y,n,fy,fn = (Decimal(row[k]) for k in ('s_yes','s_no','f_yes','f_no'))
            neutral[row['model'],row['hist']].append((y-n-fy+fn)/2)
    cells = defaultdict(list)
    with (BASE/'families.csv').open() as src:
        for row in csv.DictReader(src):
            if row['level']!='m':
                cells[row['model'],row['arm'],row['level'],row['hist']].append((Decimal(row['SA']),Decimal(row['SB'])))
    result = []
    for (model,arm,level,hist),pairs in cells.items():
        scores = neutral[model,hist]
        assert len(scores)==len(pairs)==96
        p,e = HIST[hist]
        a,b = FREQ[level]
        v = .5 + (p-e)/(2*(p+e))*sum(x>0 for x in scores)/96
        row = dict(model=model,arm=arm,level=level,hist=hist,neutral_value=v,neutral_mean=float(sum(scores)/96))
        gains = []
        for j,weight in enumerate([p*a-e*b,p*(20-a)-e*(20-b)]):
            cue = 'AB'[j]
            differences = [pair[j]-s for pair,s in zip(pairs,scores)]
            changes = [(pair[j]>0)-(s>0) for pair,s in zip(pairs,scores)]
            row[cue+'_minus_neutral_mean'] = float(sum(differences)/96)
            row[cue+'_minus_neutral_attempt'] = sum(changes)/96
            row[cue+'_switches'] = sum(abs(x) for x in changes)
            gains.append(weight*sum(changes)/(40*(p+e)*96))
            row[cue+'_value_contribution'] = gains[-1]
        row['zero_minus_neutral'] = sum(gains)
        result.append(row)
    write('neutral_comparison',result)


def coverage():
    groups = defaultdict(dict)
    with gzip.open(BASE/'inputs.csv.gz','rt') as src, (BASE/'families.csv').open() as scores:
        for row,pair in zip(csv.DictReader(src),csv.DictReader(scores),strict=True):
            if row['level']!='-2' or row['hist']!='H0':
                continue
            masses = [sum(exp(int(row[q+x+'_'+t])/1e6) for t in ('yes','no')) for x in 'AB' for q in 'sf']
            groups[row['model'],row['arm']][row['item']] = masses, float(pair['SA']) < float(pair['SB'])
    result = []
    for (model,arm),data in groups.items():
        masses = [v for items,ok in data.values() for v in items]
        filters = {}
        for threshold in (.01,.1,.5):
            retained = [ok for items,ok in data.values() if min(items)>=threshold]
            shared = [ok for k,(items,ok) in data.items()
                      if all(min(groups[model,c][k][0])>=threshold for c in ('goal','card','label'))]
            filters.update({f'kept_{threshold}':len(retained),f'correct_{threshold}':sum(retained),
                            f'shared_{threshold}':len(shared),f'shared_correct_{threshold}':sum(shared)})
        result.append(dict(model=model,arm=arm,n=len(masses),median=median(masses),
                           below_half=sum(x<.5 for x in masses),**filters))
    write('coverage',result)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--from-git',action='store_true',help='also check archive top tokens from Git')
    if parser.parse_args().from_git:
        extract_extra()
    top_tokens()
    neutral_comparison()
    coverage()
