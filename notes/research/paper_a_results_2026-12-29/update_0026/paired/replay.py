"""Rebuild paired ranking and delivery summaries from previously coded observations."""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[1]
update = out.parent
sys.path.insert(0, str(root / 'reasoning_2026-12-30'))
import exchange as ex

def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')

def prose(model):
    name = model + '-comparative.json.gz'
    prev = ['strict_baseline/native_increment','cross_family/native_increment'] if model=='gemma' else [
        'fresh_formats/native_increment','replication_2026-12-30/native_increment','fresh_formats/worked']
    rows = ex.load(root / 'checkpoint_0520' / name)
    for src in prev:
        rows.extend(ex.load(root / (src+'.json.gz')))
    for directory in [root/'update_1918',root/'update_2252']+([update] if model=='gemma' else []):
        rows.extend(ex.load(directory/'prose'/name))
    assert len({v['id'] for v in rows}) == len(rows) == {'gemma':5440,'qwen':7040}[model]
    candidates = json.loads((root/'update_1918/prose'/(model+'-config.json')).read_bytes())['candidates']
    vals = defaultdict(dict)
    hashes = {}
    houses = defaultdict(set)
    for v in rows:
        k = ex.ids(v)
        mode = v['mode']
        houses[mode].add(k[0])
        if mode != 'worked':
            assert hashes.setdefault(k, v['message_hash']) == v['message_hash']
            vals[mode,'unrounded'][k] = ex.readout(v, candidates, True)['score']
        for field, value in ex.readout(v,candidates).items():
            if mode=='worked' and field in ('top','score'):
                continue
            vals[mode,field][k] = value
    assert len(houses['short']) == 64
    for mode in ('native','worked'):
        assert houses[mode] <= houses['short']
        assert len(houses[mode]) == {'qwen':{'native':64,'worked':48},'gemma':{'native':24,'worked':48}}[model][mode]
    records, effects = [], {}
    for mode in ('native','worked'):
        hs = houses[mode]
        for presentation in ['individual','average',*ex.orders]:
            for field in (['score','unrounded','top','literal','explicit'] if mode=='native' else ['literal','explicit']):
                paired = []
                for arm in ('short', mode):
                    z, flags, joint = ex.measure(vals[arm,field], hs, presentation)
                    records.append(dict(model=model, cohort=mode, presentation=presentation,
                                        condition=arm, readout=field, **z))
                    paired.append((flags,joint))
                (s0,j0),(s1,j1) = paired
                tag = '/'.join([mode,presentation,field])
                effects[tag] = dict(directed=ex.compare(s0,s1))
                for mapping in ex.arms:
                    effects[tag][mapping]=ex.compare({k:v for k,v in j0.items() if k[-1]==mapping},
                                                     {k:v for k,v in j1.items() if k[-1]==mapping})
    ex.write(out/(model+'_rankings.csv'),records)
    save(model+'_paired.json',effects)

    transitions(model, vals, houses, records)

def transitions(model, vals, houses, records):
    """Check each ranking independently using the observed A and B readings."""
    table = []
    by_block = []
    for mode in ('native','worked'):
        for field in (['score','unrounded','literal'] if mode=='native' else ['literal']):
            counts = Counter()
            block_changes = defaultdict(list)
            for h in sorted(houses[mode]):
                for order in ('AA','AB','BA','BB'):
                    for rule in (2,18):
                        def outcome(which):
                            pairs=[]
                            for arm in ('aligned','swapped'):
                                a,b=[vals[which,field][h,arm,*order,c,rule] for c in 'AB']
                                if a is None or b is None:
                                    return 'unresolved'
                                pairs.append(1 if a>b else -1 if a<b else 0)
                            if 0 in pairs:return 'tie'
                            if pairs==[1,-1]:return 'directed'
                            if pairs==[-1,1]:return 'reverse'
                            return 'correct' if (pairs[0]==1)==(rule==18) else 'inverted'
                        before,after = outcome('short'),outcome(mode)
                        counts[before,after]+=1
                        if 'unresolved' not in (before,after):
                            block_changes[h//4].append(int(after=='directed')-int(before=='directed'))
            for idx,condition in enumerate(('short',mode)):
                original,=[r for r in records if r['cohort']==mode and r['presentation']=='individual'
                           and r['readout']==field and r['condition']==condition]
                for state,col in [('tie','tied'),('reverse','reverse'),('directed','directed'),('unresolved','unresolved')]:
                    assert sum(n for k,n in counts.items() if k[idx]==state)==original[col]
            for (before,after),n in sorted(counts.items()):
                table.append(dict(model=model,comparison=mode,readout=field,before=before,after=after,n=n,total=sum(counts.values())))
            for block in sorted(block_changes):
                retained=[v for k,vs in block_changes.items() if k!=block for v in vs]
                by_block.append(dict(model=model,comparison=mode,readout=field,omitted=block,
                                     resolved=len(retained),switch_rate_change=mean(retained)))
    ex.write(out/(model+'_transitions.csv'),table)
    ex.write(out/(model+'_omissions.csv'),by_block)

def native_pairs():
    def read(path, initial=False):
        with gzip.open(path,'rt') as stream:
            rows = [r for r in csv.DictReader(stream) if not initial or r['cohort']=='initial']
        data = {(int(r['house']),int(r['rule']),r['first'],r['question'],r['mapping'],r['card']):r for r in rows}
        assert len(data)==len(rows)==576
        return data
    before = read(root/'deepseek/observations.csv.gz',True)
    after = read(update/'native/native.csv.gz')
    prior = read(root/'update_2252/native/native.csv.gz')
    assert before.keys()==after.keys()==prior.keys()
    assert all(r==after[k] for k,r in prior.items() if r['status']!='unsent')
    assert sum(r['status']!='unsent' for r in after.values())==389
    def value(r, field):
        if field=='score':
            return float(r['yes_logp'])-float(r['no_logp']) if r['yes_logp'] and r['no_logp'] else None
        return int(r[field]) if r[field] else None
    byhouse=[]
    for h in sorted({k[0] for k in after}):
        for polarity in 'sf':
            for panel in ('informative','neutral'):
                keys=[k for k in after if k[0]==h and k[3]==polarity and (k[1]==10)==(panel=='neutral')]
                counts=Counter(after[k]['status'] for k in keys)
                z=dict(house=h,question=polarity,assignment=panel,planned=len(keys))
                for state in ['completed','truncated','uncertain_charge','unsent']:
                    z[state]=counts[state]
                for field in ('strict','relaxed','score'):
                    valid=[k for k in keys if value(after[k],field) is not None]
                    z[field+'_available']=len(valid)
                    if panel=='informative':
                        def correct(k,r):
                            truth = ((k[1]==18)==(k[-1]=='A'))==(k[3]=='s')
                            v=value(r,field)
                            return None if v is None else int(v>0 if truth else v<0)
                        pairs=[(correct(k,before[k]),correct(k,after[k])) for k in valid]
                        z[field+'_paired']=sum(a is not None for a,b in pairs)
                        z[field+'_before']=sum(a for a,b in pairs if a is not None)
                        z[field+'_after']=sum(b for a,b in pairs if a is not None)
                    else:
                        for end in ['paired','before','after']:z[field+'_'+end]=''
                byhouse.append(z)
    ex.write(out/'deepseek_delivery.csv',byhouse)
    outputs=[]
    for field in ('strict','relaxed','score'):
        for question in ('s','f','both'):
            groups=sorted({k[:4] for k in after if k[1]!=10 and question in ('both',k[3])})
            tally=Counter()
            for g in groups:
                def state(data):
                    gaps=[]
                    for m in ('aligned','exchanged'):
                        a,b=[value(data[g+(m,c)],field) for c in 'AB']
                        if None in (a,b):return 'missing'
                        gaps.append((a-b)*(1 if g[3]=='s' else -1))
                    x,y=gaps
                    if x==0 or y==0:return 'tie'
                    if x*y<0:return 'directed' if x>0 else 'reverse'
                    return 'correct' if (x>0)==(g[1]==18) else 'inverted'
                tally[state(before),state(after)]+=1
            for (a,b),n in sorted(tally.items()):
                outputs.append(dict(readout=field,question=question,disabled=a,high=b,count=n,planned=len(groups)))
    ex.write(out/'deepseek_transitions.csv',outputs)

    # Whole-house sensitivity on the paired informative subset. These are
    # descriptive intervals for observed pairs, excluding unavailable readings.
    sensitivity={}
    for field in ('strict','relaxed','score'):
        tab=defaultdict(list)
        for k,y in after.items():
            if k[1]==10:continue
            old,new=value(before[k],field),value(y,field)
            if old is None or new is None:continue
            sign=1 if ((k[1]==18)==(k[-1]=='A'))==(k[3]=='s') else -1
            tab[k[0]].append(int(sign*new>0)-int(sign*old>0))
        ids=sorted(tab)
        values=np.array([mean(tab[h]) for h in ids])
        boot=np.random.default_rng(291229).multinomial(len(ids),[1/len(ids)]*len(ids),10000)
        sensitivity[field]=dict(houses=ids,paired=[len(tab[h]) for h in ids],
            changes=values.tolist(),equal_house_mean=float(values.mean()),
            conditional_interval=np.quantile(boot@values/len(ids),[.025,.975]).tolist(),
            omit_each_house=[float(np.delete(values,i).mean()) for i in range(len(ids))])
    save('deepseek_conditional.json',sensitivity)

if __name__=='__main__':
    for model in ('gemma','qwen'):prose(model)
    native_pairs()
