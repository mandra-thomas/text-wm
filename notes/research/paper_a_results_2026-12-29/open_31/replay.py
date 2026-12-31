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
    assert set(totals)<={'q0b','q1b','q0h0','q1h1','q1h0','q0h1'}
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
