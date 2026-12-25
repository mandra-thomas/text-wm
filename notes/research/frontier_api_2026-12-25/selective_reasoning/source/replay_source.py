"""Reproduce aggregate results from the numeric projection and two public Git snapshots."""
import collections,gzip,hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
P='notes/research/frontier_api_2026-12-25/'
REVS=('80dc8025e8cf47b136d54dea45225219995613e1','ea381819a850f701e8747017ead64bbb54e653f4')
def check(ok,why):
    if not ok:raise ValueError(why)
raw=(OUT/'paired_scores.json').read_bytes()
x=json.loads(raw)
check(x['revision']==REVS[-1],'projection release')
result=dict(seed=261225,replicates=5000,projection_sha256=hashlib.sha256(raw).hexdigest(),inputs={},snapshots={})
def read(rev,name):
    b=subprocess.check_output(['git','show',rev+':'+P+name])
    result['inputs'].setdefault(rev,{})[name]=hashlib.sha256(b).hexdigest()
    if name.endswith('.gz'):b=gzip.decompress(b)
    return [json.loads(i) for i in b.splitlines()] if '.jsonl' in name else json.loads(b)
for rev in REVS:
    matrix=read(rev,'matrix.json')
    ext=read(rev,'extensions/milestones.json')['studies']
    estimates=read(rev,'estimates.json')
    design=read(rev,'scientific_design.json.gz')
    rows=read(rev,'observations.jsonl.gz')
    status={}
    for provider in matrix.values():
        for m,profile in provider['models'].items():
            for e,arm in profile['efforts'].items():
                key=m+'/'+e
                q=arm['qualified']
                entry={'source_gate':{k:q['source_'+k] for k in ('behavior','score')},
                       'house_prediction_gate':q['prediction'],'panels':{},'extensions':{}}
                for panel in ('source_1','source_2','prediction_graded','decision_graded','score_graded'):
                    if panel not in design:continue
                    expected=design[panel]
                    actual={z['id']:z for z in rows if (z['model'],z['effort'],z['panel'])==(m,e,panel)}
                    info=arm['panels'].get(panel,{})
                    check(set(actual)<=set(expected),'unexpected prompt')
                    statuses=collections.Counter(r['status'] for r in actual.values())
                    check(len(actual)==info.get('attempted',0),'snapshot row coverage')
                    check(statuses['completed']==info.get('completed',0),'completed')
                    res=dict(roster=len(expected),submitted=len(actual),unrecorded=len(expected)-len(actual),statuses=dict(statuses),
                             valid_binary=sum(r['status']=='completed' and r['answer'] in ('Yes','No') for r in actual.values()),
                             exact_pair=sum(r['aligned'] and len(r.get('exact_candidate_logprobs') or {})==2 for r in actual.values()),
                             censored=sum(r['aligned'] and len(r.get('exact_candidate_logprobs') or {})<2 for r in actual.values()),
                             released=key+'/'+panel in estimates)
                    if panel.startswith('source'):
                        by_cell=collections.defaultdict(collections.Counter)
                        for i,z in expected.items():
                            tag='/'.join(map(str,(z['k'],z['edit'],z['evidence'],z['arm'])))
                            r=actual.get(i,{})
                            by_cell[tag][r.get('status','missing')]+=1
                        res['cells']=dict(by_cell)
                    entry['panels'][panel]=res
                for name in ('sgu_pilot','sgu_primary','sgu_expansion','role_pilot','role_controls','role_primary','role_interaction'):
                    ref=ext.get(key+'/'+name)
                    if ref:
                        entry['extensions'][name]={k:ref.get(k) for k in ('analyzed','attempted','completed','scheduled','gate')}
                status[key]=entry
    result['snapshots'][rev]=status
    result['snapshots'][rev]['graded_roster']=dict(collections.Counter('/'.join(map(str,(v['arm'],v['hist'],v['level']))) for v in design['prediction_graded'].values()))
published=ext['deepseek-flash/none/sgu_primary']['metrics']
for k,group in [('sgu_pilot','pilot'),('sgu_primary','development')]:
    audit=x['audit'][k]; a=published[group]
    for n in ('n','families','aligned','exact','valid','statuses'):
        check(a[n]==audit[n],k+' '+n)
    check(np.allclose(a['median_mass'],audit['median_mass'],atol=1e-11,rtol=0),'mass')
    read(REVS[-1],'sgu_extension/manifests/'+k+'.jsonl')
    check(result['inputs'][REVS[-1]]['sgu_extension/manifests/'+k+'.jsonl']==audit['manifest_sha256'],'manifest hash')
pilot=x['audit']['sgu_pilot']
gate={'score':pilot['aligned']==32 and min(pilot['score_correct_no_yes'])>=12 and pilot['median_mass'][0]>=.5,
      'behavior':pilot['valid']>=30 and min(pilot['behavior_correct_no_yes'])>=12}
check(gate==published['gate']=={'score':True,'behavior':False},'independent gates')
result['gate']=gate
d={k:np.asarray(v,float) for k,v in x['cells'].items()}
check(len(d)==7 and all(v.shape==(16,2) and np.all((v>=0)&(v<=1)) and np.all(v[:,0]<=v[:,1]) for v in d.values()),'family grid')
draws=np.random.default_rng(result['seed']).integers(0,16,(5000,16))
def metric(v):
    check(np.all(v[:,0]<=v[:,1]),'reversed interval')
    means=v[draws].mean(axis=1)
    return dict(n=16,bounds=list(v.mean(axis=0)),identified=int(np.count_nonzero(v[:,0]==v[:,1])),
                outer95=[np.partition(means[:,0],124)[124],np.partition(means[:,1],4875)[4875]])
def sub(a,b):return a-b[:,::-1]
def signs(v):
    pos=int(sum(v[:,0]>0));neg=int(sum(v[:,1]<0));tie=int(sum((v[:,0]==0)&(v[:,1]==0)))
    return dict(positive=pos,negative=neg,tie=tie,unresolved=16-pos-neg-tie)
values={'neutral':d['neutral']};gaps={}
for law in ('helpful','reversed','random'):
    a,b=d[law+'_A'],d[law+'_B']
    values[law+'_target_minus_neutral']=sub(a,d['neutral'])
    values[law+'_alternative_minus_neutral']=sub(b,d['neutral'])
    # Both naming contrasts use the identical neutral draw. Cancel it before bounding.
    gaps[law]=values[law+'_target_minus_alternative']=sub(a,b)
values['helpful_minus_reversed']=sub(gaps['helpful'],gaps['reversed'])
metrics={k:metric(v) for k,v in values.items()}
check(set(metrics)==set(published['score']),'effect set')
for k,calc in metrics.items():
    for field,v in calc.items():
        check(np.allclose(v,published['score'][k][field],rtol=0,atol=1e-12),'mismatch '+k+' '+field)
result['score']=metrics
result['family_signs']={k:signs(v) for k,v in values.items() if k!='neutral'}
result['levels']={k:metric(v) for k,v in d.items()}
a,b=gaps['helpful'],gaps['reversed']
guaranteed=(a[:,0]>0)&(b[:,1]<0)
possible=(a[:,1]>0)&(b[:,0]<0)
result['joint_correct_order']=metric(np.stack((guaranteed,possible),axis=1).astype(float))
result['joint_correct_order'].update(guaranteed=int(sum(guaranteed)),impossible=int(sum(~possible)),unresolved=int(sum(possible&~guaranteed)))
# Known physical source law. Validate the public generator including all source edits.
bench={}
for panel in ('source_1','source_2'):
    for r in design[panel].values():
        evidence=r['evidence']
        value={-90:-math.log(9),-60:-math.log(1.5),0:0,60:math.log(1.5),90:math.log(9)}[evidence]
        shift=(r['k']-2)*math.log(2)*{'aligned':1,'other':-1,'neutral':0}[r['arm']]
        prob=1/(1+math.exp(-value-shift))
        check(abs(prob-r['truth'])<1e-12,'physical posterior')
        bench.setdefault(str(r['k']),{}).setdefault(str(evidence),{})[r['arm']]=prob
result['physical_source_posteriors']=bench
(OUT/'metrics.json').write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
print('verified',len(metrics),'published score summaries and all sensor posteriors')
print(result['joint_correct_order']);print(result['family_signs'])
