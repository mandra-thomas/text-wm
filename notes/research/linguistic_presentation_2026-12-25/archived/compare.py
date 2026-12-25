"""Optional external verification. Run from a checkout with the four source commits."""
import csv
import json
import subprocess
from collections import defaultdict
from decimal import Decimal
from statistics import mean
import numpy as np
from analyze import BASE, write

LS = '53ed938770a03bed451658777fa12f51c3a43f18:notes/research/LS_analysis/'
REPLAY = '55f2ba692f2cb5e6c2ae26e2e4cec98412549733:notes/research/decision_supplements_2026-12-25/house/results/'
CAL = '4328251a16c10eef3afc86cd3fcfc098053f5335:notes/research/calibration_decisions_2026-12-25/house/results/'
BOUND = '30174c3e4c7107b8745f556dd94f7dd009608bc8:notes/research/decision_verification_2026-12-25/bound/'


def get(file):
    return subprocess.check_output(['git','show',file],text=True)


def previous(file):
    return csv.DictReader(get(file).splitlines())


def current(file):
    return list(csv.DictReader((BASE/(file+'.csv')).read_text().splitlines()))


def main():
    checked = defaultdict(list)
    def compare(tag, first, second, tolerance=1e-12):
        diff = abs(float(first)-float(second))
        checked[tag].append(diff)
        assert diff <= tolerance,(tag,first,second)
    scores = {(r['model'],r['hist'],r['level'],int(r['item'])):r for r in current('families') if r['arm']=='goal'}
    for r in previous(REPLAY+'paired_scores.csv'):
        row = scores[r['model'],r['history'],r['level'],int(r['item'].split('-')[1])]
        for x in 'AB':
            assert Decimal(row['S'+x]) == Decimal(r['L_'+x])
            compare('paired_scores.csv',row['S'+x],r['L_'+x])
    values = {(r['model'],r['arm'],r['hist'],r['level'],r['direction']):r for r in current('values')}
    utility = {(r['model'],r['arm'],r['hist'],r['laws'],float(r['decline'])):r for r in current('utilities')}
    for file, names in [('cells',{'utility':'zero','regret':'zero_regret','oracle':'oracle','blind':'blind'}),
                        ('threshold_summary',{'max_utility':'up'})]:
        for r in previous(REPLAY+file+'.csv'):
            level = r['level']
            if level.startswith('pair'):
                level = '-'+level[-1]+'/'+level[-1]
            row = utility[r['model'],'goal',r['history'],level,float(r['payoff'])]
            for field, name in names.items():
                compare(file+'.csv',row[name],r[field])
    for r in previous(CAL+'utility.csv'):
        arm = r['readout']
        direction = {'success_only':'s','failure_only':'f'}.get(arm,'S')
        if direction != 'S':
            arm = 'goal'
        if arm not in ('goal','card','label'):
            continue
        row = values[r['model'],arm,'H0',r['level'],direction]
        for field,name in [('useful','correct'),('tie','tied'),('zero','zero'),('maximum','up')]:
            compare('utility.csv',row[name],r[field])
    for r in previous(CAL+'shared.csv'):
        if r['readout']=='goal':
            level = r['magnitude']
            row = utility[r['model'],'goal','H0','-'+level+'/'+level,.5]
            compare('shared.csv',row['up'],r['pooled_max'])
            compare('shared.csv',row['zero'],r['original'])
    for r in previous(BOUND+'bounds.csv'):
        if r['readout']=='question':
            level = {'reversed':'-2','positive':'2','shared':'-2/2'}[r['condition']]
            row = utility[r['model'],'goal','H0',level,.5]
            for field,name in [('zero_value','zero'),('best_value','up'),('decreasing_best','down')]:
                compare('bounds.csv',row[name],r[field],5.1e-10)
    for model, record in json.loads(get(LS+'analysis_preferred/metrics.json'))['models'].items():
        def delta(arm, level, hist):
            return float(values[model,arm,hist,str(level),'S']['delta'])
        def slope(arm):
            levels = [-2,0,2] if arm == 'card' else [-2,-1,0,1,2]
            return np.polyfit(np.array(levels)*2*np.log(3),
                              [mean(delta(arm,k,h) for h in ('H0','Hn')) for k in levels],1)[0]
        for field,arm in [('P1_informativeness_slope','goal'),('S1_label_slope','label'),('S1_card_slope','card')]:
            compare('LS slopes',slope(arm),record['estimands'][field]['estimate'])
        compare('LS announced',mean(delta('goal','v',h) for h in ('H0','Hn')),
                record['estimands']['P2_announced_random_open']['estimate'])
    write('verification',[dict(source=name, comparisons=len(v), largest_abs_difference=max(v))
                          for name,v in checked.items()])


if __name__ == '__main__':
    main()
