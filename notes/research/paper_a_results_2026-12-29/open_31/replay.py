"""Run with Python and NumPy to regenerate the tables, intervals and omissions."""
import csv,gzip,json
from collections import Counter,defaultdict
from pathlib import Path
import estimate
root=Path(__file__).resolve().parent
def show(a,n):return f'{a}/{n}' if n else ''
def save(name,headers,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(headers.split())
        w.writerows(rows)
base=[];mapped=[]
for model in csv.DictReader((root/'models.csv').open()):
    folder=root/model['folder']
    if not int(model['included_rows']):
        assert not (folder/'observations.json.gz').exists()
        continue
    rows=json.load(gzip.open(folder/'observations.json.gz'))
    assert len(rows)==int(model['included_rows'])
    totals=Counter(v['p'] for v in rows)
    assert totals['q0b']==totals['q1b']==256
    assert totals['q0h0']==totals['q1h1'] in (0,1024)
    assert totals['q1h0']==totals['q0h1'] in (0,1024)
    assert set(totals)<={'q0b','q1b','q0h0','q1h1','q1h0','q0h1','c00','c01','c10','c11'}
    assert all((v['y'] in (1,-1))==(v['kind']=='literal') for v in rows)
    assert all(len({v['h']//4 for v in rows if v['p']==p})==16 for p in totals)
    st=estimate.analyze(rows,{})
    estimate.export(st,folder)
    for fmt in ('table','tickets','both'):
        for q,question in enumerate(('original','explicit')):
            b=f'q{q}b'
            def count(panel,metric,sub='all'):
                return show(*st[fmt,sub,panel,metric].sum(0))
            prefix=[model['checkpoint'],fmt,question]
            bare=[v for v in rows if v['p']==b and fmt in ('both',v['f'])]
            matched=defaultdict(list)
            for v in bare:
                matched[v['h'],v['f'],v['l'],v['x']].append(v['r']==v['y'])
            assert all(len(v)==2 for v in matched.values())
            assert show(sum(map(all,matched.values())),len(matched))==count(b,'both_directions')
            base.append(prefix+[count(b,t) for t in 'accuracy both_directions all_presentations literal malformed truncated unresolved respond_X code_A listed_first consistent_labels label_pair_unresolved'.split()])
            for h,heading in enumerate(('pickup','neutral')):
                p=f'q{q}h{h}'
                if not totals[p]:continue
                for sub in ('all','own','common','every'):
                    get=lambda key:st[fmt,sub,p,key].sum(0)
                    assert get('loss')[0]==get('wrong_literal')[0]+get('invalid')[0]
                    assert get('penalty')[0]==get('agreement')[0]-get('conflict')[0]
                    if sub=='own':assert get('loss')[1]==4*st[fmt,'all',b,'both_directions'].sum(0)[0]
                    mapped.append(prefix+[heading,sub]+[count(p,t,sub) for t in 'agreement conflict wrong_literal invalid penalty names_target follows_exchange stable_correct switch'.split()])
save('baseline.csv','model format question correct strict all_presentations valid malformed truncated unresolved X code_A first_listed label_consistency label_pair_unresolved',base)
save('comparison.csv','model format question heading subset agreement conflict conflict_wrong conflict_invalid penalty names_target follows_exchange stable_correct switch',mapped)

# Descriptive literal-pair comparison and separate retrospective terminal extraction.
aux=json.load(gzip.open(root/'final_letters.json.gz'))
bind=json.load(gzip.open(root/'bindings.json.gz'))
out=[];terminal=[]
for m in csv.DictReader((root/'models.csv').open()):
 model=m['folder']
 if not int(m['included_rows']):continue
 rows=json.load(gzip.open(root/model/'observations.json.gz'))
 for v in rows:assert bind[model+'/'+v['id']][1]==v['token']
 for p in ('q0h0','q0h1','q1h0','q1h1'):
    def setting(v):return (v['h'],v['f'],v['l'],v['x'])
    def passes(q):
        c=Counter(setting(v) for v in rows if v['p']==q+'b' and v['r']==v['y'])
        return {k for k,n in c.items() if n==2}
    own=passes(p[:2]);common=own&passes('q'+str(1-int(p[1])))
    pairs=defaultdict(dict)
    for v in rows:
        if v['p']!=p:continue
        pairs[setting(v)+(v['d'],v['r'])][v['m']==v['r']]=v['y']
    if not pairs:continue
    assert len(pairs)==512
    for fmt in ('table','tickets','both'):
        for sub,keep in [('all',None),('own',own),('common',common)]:
            t=[(i[0],v[True]==i[-1],v[False]==i[-1]) for i,v in pairs.items() if (fmt=='both' or i[1]==fmt) and (keep is None or i[:4] in keep) and None not in v.values()]
            out.append([model,p,fmt,sub,len({h for h,u,v in t}),len(t),sum(u for h,u,v in t),sum(v for h,u,v in t),sum(u and not v for h,u,v in t),sum(u and v for h,u,v in t)])
 if model=='ms':
    for panel in sorted({v['p'] for v in rows}):
        for arm in ['bare','agreement','conflict']:
            z=[v for v in rows if v['p']==panel and ('bare' if not v['m'] else 'agreement' if v['m']==v['r'] else 'conflict')==arm]
            if not z:continue
            letters=[aux['ms/'+v['id']] for v in z]
            terminal.append([model,panel,arm,len(z),sum(v['y']==v['r'] for v in z),sum(bool(x) for x in letters),sum(x==('X' if v['x']==v['r'] else 'Y') for v,x in zip(z,letters))])
 if model=='gemma':
    orig=[v for v in rows if v['p'] in ('q0b','q0h0')]
    assert len(orig)==1280
    for v in orig:
        x,l,_,_=aux['native/'+v['id'].split('/',1)[1]]
        assert x==('X' if v['x']==v['r'] else 'Y')
        assert bool(v['native'])==l
save('paired.csv','model panel format restriction blocks complete agreement_correct conflict_correct directed stable_correct',out)
save('terminal_diagnostic.csv','model panel arm attempts literal_correct extractable extracted_correct',terminal)

import subprocess,sys
subprocess.run([sys.executable,'-B',root/'controls/replay_controls.py'],check=True)
