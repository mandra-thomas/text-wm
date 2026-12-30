"""Cross-check the published counts against the original completed-answer exports."""
import csv,json,gzip,itertools
from pathlib import Path
p=Path(__file__).resolve().parent
def table(n):return list(csv.DictReader((p/(n+'.csv')).open()))
base=table('compact');fits=table('fits');ex=table('exchanges');mat=table('matrices');cells=table('cells')
for sample,fn in [('original','checkpoint_0520/validation.json.gz'),('fresh','replication_2026-12-30/replication.json.gz')]:
 records=json.load(gzip.open(p.parent/fn));assert len(records)==len({r['input_hash'] for r in records})==5120
 for f in ['table','tickets']:
    a={}
    for r in records:
        _,_,h,m,b,l,d,x,t=r['id'].split('/')
        if t==f:a[h,l,b,d,m,x]='NY'[r['literal']]
    def pair(h,l,b,d,m):return ''.join(a[h,l,b,d,m,x] for x in 'AB')
    H=list(itertools.product(map(str,range(64)),'AB'))
    good={(h,l) for h,l in H if pair(h,l,'18','none','bare')=='YN' and pair(h,l,'2','none','bare')=='NY'}
    for subset,selected in [('all',H),('listing',good),('both',[(h,l) for h,l in good if all((h,j) in good for j in 'AB')])]:
        def group(rows):return [r for r in rows if r['sample']==sample and r['form']==f and r['subset']==subset and r['readout']=='reply' and r['mode']=='short' and r['model']=='gemma']
        v,=group(fits);q,=group(ex)
        c,=[r for r in base if (r['sample'],r['form'],r['subset'])==(sample,f,'one' if subset=='listing' else subset)]
        assert len(selected)==int(v['listings'])==int(c['listings'])
        pairs=[(b,pair(h,l,b,d,'aligned'),pair(h,l,b,d,'swapped')) for h,l in selected for b,d in itertools.product(('18','2'),'AB')]
        assert len(pairs)==int(q['opportunities'])
        for r in group(mat):
            assert int(r['n'])==sum((r['before'],r['after'])==((x,y) if r['orientation']=='aligned' or b=='18' else (y,x)) for b,x,y in pairs)
        assert int(q['individual'])==int(c['changed'])==sum(x!=y for b,p1,p2 in pairs for x,y in zip(p1,p2))
        for label,col in [('together','joint'),('one','one'),('same','same'),('toward','toward'),('away','away'),('conflict_correct','conflict_correct')]:assert q[label]==c[col]
        for label,which in [('xr','correct'),('xm','name'),('rm','agreement')]:
            hits=0
            for b,p1,p2 in pairs:
                for m,answers in enumerate((p1,p2)):
                    for x,answer in enumerate(answers):
                        pred={'xr':x==int(b=='2'),'xm':x==m,'rm':m==int(b=='2')}[label]
                        hits+=pred==(answer=='Y')
            assert int(v[label])==hits
            if subset=='all':assert hits==int(c[which])
print('Reproduced fits and both orientations of every matrix in the twelve main strata.')
