"""Decompose every paired native change in signed ranking margin, preserving legacy fields."""
import csv,json,math
from pathlib import Path
from statistics import mean
from collections import defaultdict
base=Path(__file__).resolve().parent
rows=[];summary=[];sens=[]
def save(name,data):
 with (base/name).open('w',newline='') as f:
    w=csv.DictWriter(f,list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
for model in ['gemma','qwen']:
 data=json.loads((base/(model+'-balance.json')).read_bytes())['pooled']['native']
 before,after=[data[t] for t in ('before','after')]
 assert before['mapping_cells'].keys()==after['mapping_cells'].keys()
 homes=sorted({k.split('/')[0] for k in before['mapping_cells']},key=int)
 sample=[]
 for k in sorted(before['mapping_cells']):
    h,order,goal,q,m=k.split('/')
    x=dict(model=model,house=h,order=order,goal=goal,question=q,mapping=['aligned','exchanged'][int(m)])
    for label,d in [('before',before),('after',after)]:
        cell=d['mapping_cells'][k]
        f,r=[d['gaps'][k+'/'+str(n)] for n in (18,2)]
        mid,o=(f+r)/2,(f-r)/2
        margin=o-abs(mid)
        assert math.isclose(margin,min(f,-r),abs_tol=1e-10) and (margin>0)==(f>0>r)
        assert cell==dict(J=margin,M=mid,O=o)
        u=k.rsplit('/',1)[0]
        pref=(d['mapping_cells'][u+'/0']['M']-d['mapping_cells'][u+'/1']['M'])/2
        assert d['paired_mappings'][u]['K']==pref
        for field,val in dict(F=f,R=r,M=mid,O=o,abs_M=abs(mid),margin=margin,joint=int(margin>0),preference=pref,abs_preference=abs(pref)).items():
            x[field+'_'+label]=val
    for field in ('M','O','abs_M','margin','joint','preference','abs_preference'):
        x[field+'_change']=x[field+'_after']-x[field+'_before']
    assert math.isclose(x['margin_change'],x['O_change']-x['abs_M_change'],abs_tol=1e-10)
    rows.append(x);sample.append(x)
 assert len(sample)==8*len(homes)
 for h in homes+['all']:
    for m in ['aligned','exchanged','both']:
        s=[x for x in sample if (h=='all' or x['house']==h) and (m=='both' or x['mapping']==m)]
        y=dict(model=model,house=h,mapping=m,n=len(s))
        for field in ('M','O','abs_M','margin','joint','preference','abs_preference'):
            for t in ('before','after','change'):
                key=field+'_'+t;y[key]=mean(x[key] for x in s)
        for lab,cond in [('rescued',1),('lost',-1)]:
            y[lab]=sum(x['joint_change']==cond for x in s)
        y['rescued_with_increased_abs_M']=sum(x['joint_change']==1 and x['abs_M_change']>0 for x in s)
        y['rescued_with_increased_abs_preference']=sum(x['joint_change']==1 and x['abs_preference_change']>0 for x in s)
        summary.append(y)
        if m=='both':print(model,h,*(round(y[v],3) for v in ('preference_before','preference_after','abs_preference_before','abs_preference_after','abs_M_before','abs_M_after','O_before','O_after','margin_before','margin_after','joint_before','joint_after','rescued_with_increased_abs_M','rescued_with_increased_abs_preference')))
 for omit in homes:
    s=[x for x in sample if x['house']!=omit]
    sens.append(dict(model=model,omit=omit,**{field:mean(x[field] for x in s) for field in ('preference_change','abs_preference_change','abs_M_change','O_change','margin_change','joint_change','joint_after')}))
save('margins.csv',rows);save('houses.csv',summary);save('omissions.csv',sens)
