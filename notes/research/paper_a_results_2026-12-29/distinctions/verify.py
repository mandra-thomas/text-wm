"""Cross-check two separate reconstructions and both factorial snapshots."""
from replies import root,load,source,patterns,states,status
import math,csv,json,collections
def read(f):return json.loads(f.read_bytes())
def table(f):return list(csv.DictReader((root/(f+'.csv')).open()))
def key(x):return x['model'],x['cohort'],x['mode']
def check_interval(row,d,sign=1):
    assert float(row['estimate'])==sign*d['mean']
    assert all(math.isclose(float(row[j]),sign*v,abs_tol=1e-12) for j,v in zip(['lower','upper'],d['ci95'][::sign]))
ref=read(root/'check.json');ests={(*key(x),x['metric']):x for x in table('estimates') if x['parser']=='literal'}
for row in table('counts'):
    m,t,mode=key(row);c=row['condition']
    x=ref[m]['cohorts']['short' if t=='all' else t];control=x[mode][c]
    assert int(row['n'])==control['total'] and all(int(row[k])==control['status'][k] for k in states)
    assert all(int(row[k])==control['AB'][k] for k in patterns)
    assert int(row['unresolved'])==0
    check_interval(ests[m,t,mode,'gap_correct'],x[mode]['agreement_minus_conflict'])
    if mode!='short':
        check_interval(ests[m,t,mode,'all_gap_reduction'],x['comparison_minus_short_gap'],-1)
        y=ests[m,t,mode,'fixed_bare_recovered_loss'];a=x['from_short_bare_success']
        assert int(y['denominator'])==a['short_conflict_losses'] and float(y['numerator'])==a['conflict_recoveries']
for model in ('gemma','qwen'):
    exported=load(source/(model+'-comparative.json.gz'))
    assert len(exported)==sum(r['rows'] for r in read(root/'source_checks.json')[model]['receipts'].values())
    assert all(x['explicit']==x['literal'] and x['literal'] in (0,1) for x in exported)
    assert status('Y?',18)=='unresolved' and status('NN',2)=='tied'
for loc in (root.parent/'reasoning_2026-12-30',source):
    data=list(csv.DictReader((loc/'margins.csv').open()))
    for x in data:
        f=lambda k:float(x[k])
        assert math.isclose(f('margin_change'),f('O_change')-f('abs_M_change'),abs_tol=1e-9)
        for t in ('before','after'):
            a,b=f('F_'+t),f('R_'+t)
            assert math.isclose(min(a,-b),f('margin_'+t),abs_tol=1e-9)
            assert (a>0>b)==bool(f('joint_'+t))
    for m in ['gemma','qwen']:
        rows=[x for x in data if x['model']==m]
        gain=[x for x in rows if int(x['joint_change'])==1]
        print(loc.name,m,len(rows),'rescued',len(gain),'increased absolute midpoint',sum(float(x['abs_M_change'])>0 for x in gain))
print('Matched literal counts, all patterns, intervals and fixed recovery verified')
# Recompute the fixed eligible set from individual presentation IDs, never from later bare answers.
grouped=collections.defaultdict(list)
for r in table('presentations'):
    if r['parser']=='literal':grouped[key(r)].append(r)
for (model,group,mode),rs in grouped.items():
    keys={(r['house'],r['rule'],r['listing'],r['dictionary_order']) for r in rs}
    assert len(keys)==len(rs)
    eligible=[r for r in rs if status(r['short_bare'],int(r['rule']))=='correct']
    assert all(int(r['eligible'])==(r in eligible) for r in rs)
    assert len(eligible)==2*len({(r['house'],r['rule'],r['listing']) for r in eligible})
    for cond in ('agreement','conflict'):
        for state in states[:3]:
            obs=sum(status(r[cond],int(r['rule']))==state for r in eligible)
            e=ests[model,group,mode,'fixed_bare_'+cond+'_'+state]
            assert int(e['denominator'])==len(eligible) and int(e['numerator'])==obs
            assert bool(e['estimate'])==bool(eligible)
    for r in rs:
        lost=r in eligible and status(r['initial_conflict'],int(r['rule'])) in ('incorrect','tied')
        assert int(r['eligible_loss'])==lost
        if lost and mode!='short':assert int(r['recovered'])==(status(r['conflict'],int(r['rule']))=='correct')
        else:assert not r['recovered']
print('Identical initially correct bare cases verified by scenario, rule, listing and definition order')
