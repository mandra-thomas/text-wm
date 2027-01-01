"""Replay the matched comparison from numerical observations with Python and NumPy."""
from pathlib import Path
from collections import Counter, defaultdict
import itertools, gzip, json, csv
import numpy as np

root = Path(__file__).resolve().parent
load = lambda p: json.load(gzip.open(p))
design = load(root.parent/'deepseek_choice_31/design.json.gz')['forced']
links = json.loads((root.parent/'open_31/controls/links.json').read_bytes())
bindings = load(root.parent/'open_31/controls/bindings.json.gz')
old = {z['id']:z for z in load(root.parent/'deepseek_evidence_31/observations.json.gz') if z['panel'] in ('EB','E11')}
rows = load(root/'observations.json.gz')
contexts = {'EB':'bare','E11':'relevant','q1f':'filler','q1u':'unrelated'}
cells = {}
delivery = Counter()
for row in rows:
    name,src = row['id'].split('/',1)
    if name=='q1f': src = src.rsplit('/',1)[0]
    t = design[src]
    if name in ('EB','E11'):
        assert old[row['id']] == {k:v for k,v in row.items() if k!='length'}
    else:
        assert row['sha']==bindings[row['id']][0]
        if name=='q1u':
            u = design[links['q1h1/'+src].split('/',1)[1].rsplit('/',1)[0]]
            assert not u['m'] and all(t[k]==u[k] for k in ('form','h','l','x','r'))
    assert bool(t['m'])==(name in ('q1u','E11'))
    c = contexts[name]
    k = (t['h'],t['form'],t['l'],t['x'],t['r'],c,t['d'] or 0,t['m'] or 0)
    assert k not in cells and (row['kind']=='literal')==(row['answer'] is not None)
    cells[k] = row
    delivery[t['form'],c,row['status'],row['kind']] += 1
assert len(cells)==2560
signs = (-1,1)
blocks = sorted({k[0] for k in cells})
assert len(blocks)==16 and len(set(h//4 for h in blocks))==16
complete = [h for h in blocks if all(z['status']!='unsent' for k,z in cells.items() if k[0]==h)]
stats = defaultdict(lambda: np.zeros((16,2)))
names = ('bare','filler','unrelated','relevant')
for field in ('literal','relaxed','candidate'):
    for h,f,l,x in itertools.product(blocks,('table','tickets'),signs,signs):
        def row(c,r,d,m,L=l,X=x):
            return cells[h,f,L,X,r,c,d if c in names[2:] else 0,m if c in names[2:] else 0]
        def y(c,r,d,m,L=l,X=x):
            z = row(c,r,d,m,L,X)
            v = z['answer'] if field=='literal' else z['relaxed']
            if field=='candidate':
                s = z['score']
                v = None if s is None or s==0 else (1 if s>0 else -1)
            return None if v is None else v*X
        def strict(c,d,m):
            return all(y(c,r,d,m)==r for r in signs)
        baseline = strict('bare',0,0)
        def put(c,k,v,ok=True,w=1,scope='matched'):
            for fmt in (f,'both'):
                for group in ('all','bare_pass'):
                    a = stats[field,scope,fmt,group,c,k]
                    if ok and (group=='all' or baseline):
                        a[h//4] += (float(v)*w,w)
        put('bare','strict',baseline,scope='full_baseline')
        if h not in complete: continue
        for d,m in itertools.product(signs,signs):
            passed = {c:int(strict(c,d,m)) for c in names}
            for c in names: put(c,'strict',passed[c],w=.25)
            lengths = all(row('relevant',r,d,m)['length']==row('unrelated',r,d,m)['length'] for r in signs)
            for a,b in itertools.combinations(names,2):
                t = a+'_to_'+b
                put(t,'strict_loss',passed[a]-passed[b],w=.25)
                put(t,'lost_pass',passed[a] and not passed[b],w=.25)
                put(t,'gained_pass',passed[b] and not passed[a],w=.25)
            put('paired','strict_loss_equal_length',passed['unrelated']-passed['relevant'],lengths,w=.25)
            for r in signs:
                values = {c:y(c,r,d,m) for c in names}
                for c,v in values.items():
                    w = .25 if c in names[:2] else 1
                    z = row(c,r,d,m)
                    put(c,'invalid',v is None,w=w)
                    put(c,'accuracy',v==r,w=w)
                    put(c,'chose_X',v==x,w=w)
                    put(c,'chose_first',v==l,w=w)
                    for label,b in [('label',y(c,r,d,m,l,-x)),('listing',y(c,r,d,m,-l,x))]:
                        valid = None not in (v,b)
                        put(c,label+'_changed',valid and v!=b,w=w)
                        put(c,label+'_unresolved',not valid,w=w)
                    if c!='bare':
                        a = values['bare']
                        put(c,'changed_from_bare',None not in (v,a) and a!=v,w=w)
                        put(c,'bare_pair_unresolved',None in (v,a),w=w)
                    if c=='relevant':
                        put(c,'agreement' if r==m else 'conflict',v==r)
                    if c in ('unrelated','filler'):
                        delta = z['length']-row('relevant',r,d,m)['length']
                        put(c,'token_difference',delta)
                        put(c,'size_mismatch',delta!=0)
                        put(c,'absolute_token_difference',abs(delta))
                if m!=1: continue
                changes = []
                valid = []
                for c in names[2:]:
                    pair = (values[c],y(c,r,d,-m))
                    good = None not in pair
                    change = good and pair[0]!=pair[1]
                    changes.append(int(change))
                    valid.append(good)
                    put(c,'changed',change)
                    put(c,'unresolved',not good)
                    put(c,'forward',pair==(1,-1))
                    put(c,'reverse',pair==(-1,1))
                    put(c,'changed_resolved',change,good)
                    put(c,'forward_resolved',pair==(1,-1),good)
                    put(c,'reverse_resolved',pair==(-1,1),good)
                put('unrelated','changed_common',changes[0],all(valid))
                put('relevant','changed_common',changes[1],all(valid))
                put('relevant','directed_common',values['relevant']==1 and y('relevant',r,d,-1)==-1,all(valid))
                gap = changes[1]-changes[0]
                put('paired','change_gap',gap)
                put('paired','change_gap_resolved',gap,all(valid))
                put('paired','change_gap_lower',changes[1]-int(changes[0] or not valid[0]))
                put('paired','change_gap_upper',int(changes[1] or not valid[1])-changes[0])
                equal = all(row('relevant',r,d,j)['length']==row('unrelated',r,d,j)['length'] for j in signs)
                put('paired','change_gap_equal_length',gap,equal)
weights = np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
results = []
omissions = []
fields = ['readout','scope','format','subset','condition','metric']
for k,a in sorted(stats.items()):
    s,n = a.sum(axis=0)
    u,v = (weights@a).T
    ok = v>0
    ci = np.quantile(u[ok]/v[ok],[.025,.975]) if n else ('','')
    results.append([*k,s,n,int((a[:,1]>0).sum()),s/n if n else '',*ci,int((~ok).sum())])
    for b,(x,y0) in enumerate(a):
        omissions.append([*k,b,x,y0,(s-x)/(n-y0) if n>y0 else ''])
def write(name,header,records):
    with (root/name).open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(header)
        out.writerows(records)
write('delivery.csv',['format','condition','status','kind','slots'],[(*k,n) for k,n in sorted(delivery.items())])
write('estimates.csv',fields+['sum','n','blocks','estimate','lower','upper','empty_draws'],results)
write('blocks.csv',fields+['block','sum','n','without_block'],omissions)
