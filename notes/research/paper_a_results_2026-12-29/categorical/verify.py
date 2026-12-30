"""Check joins, independent sign classifications and the preexisting order estimates."""
from pathlib import Path
from collections import Counter
import csv,gzip,hashlib,json
x=Path(__file__).resolve().parent
p=x.parent
def read(f):return list(csv.DictReader(open(f)))
for line in (x/'sources.sha256').read_text().splitlines():
    h,rel=line.split('  ')
    assert hashlib.sha256((x/rel).read_bytes()).hexdigest()==h
z=json.load(gzip.open(x/'exchanges.json.gz'))
assert len(z)==4096
orders=read(x/'orders.csv')
paired=read(x/'paired.csv')
for m in ['gemma','qwen']:
    source=p/'update_2026-12-30'/(m+'-responses.json.gz')
    records=json.load(gzip.open(source))
    winners=json.load(gzip.open(x/(m+'-winners.json.gz')))
    yes,no=json.load(open(x/(m+'-record.json')))['candidates']
    logits={r['id']:r['logits'][0]-r['logits'][1] for r in records}
    for k,(winner,first,answer) in winners.items():
        assert winner in (yes,no)
        assert (logits[k]>0)==(winner==yes)
        if first is not None:assert first==winner and answer==('Yes' if winner==yes else 'No')
    for f in ('count','percent','table','tickets'):
        rows=[t for t in z if t['model']==m and t['form']==f]
        assert len({(v['house'],v['rule'],v['listing'],v['entry']) for v in rows})==len(rows)==512
        for v in rows:
            def pick(arm,c):
                k='format/score/{house}/'.format(**v)+arm+'/{rule}/{listing}/{entry}/'.format(**v)+c+'/'+f
                return logits[k],('Y' if winners[k][0]==yes else 'N')
            (a,t),(b,u),(c,w),(d,y)=[pick(arm,c) for arm in ['aligned','swapped'] for c in 'AB']
            assert v['aligned']==t+u and v['swapped']==w+y
            assert v['continuous']==int(a>b and c<d)
            assert v['categorical']==int(t+u+w+y=='YNNY')
            assert v['changes']==sum(v[k] for k in ('common_alone','gap_alone','either_alone','requires_both','hybrid_zero'))
        for o in ['AA','AB','BA','BB','A*','B*','*A','*B','**']:
            compare=[tuple(v[k] for k in ('directed','bare_joint','aligned_joint','swapped_joint')) for v in orders if v['model']==m and v['form']==f and v['order']==o and v['method'] in ('logits','continuous','rounded')]
            assert len(compare)==3 and len(set(compare))==1
    earlier=read(p/'update_2026-12-30'/(m+'-outcomes.csv'))
    for r in orders:
        if r['model']!=m or r['method'] not in ('rounded','categorical'):continue
        if r['method']=='categorical' and r['form']!='short':continue
        l,d=['both' if v=='*' else v for v in r['order']]
        mode=('short_literal' if r['method']=='categorical' else 'immediate') if r['form']=='short' else r['form']
        vals={(v['arm'],v['outcome']):round(float(v['mean'])*int(v['valid'])) for v in earlier if v['mode']==mode and v['listing']==l and v['entry']==d}
        assert all(int(r[a+'_joint'])==vals[a,'joint'] for a in ('bare','aligned','swapped'))
        assert int(r['directed'])==vals['18','directed']+vals['2','directed']
    print(m,'verified all four formats and earlier presentation estimates')
