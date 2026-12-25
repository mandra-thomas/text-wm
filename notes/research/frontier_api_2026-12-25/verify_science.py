"""Reconcile individual draws and reconstruct released scientific means and intervals."""
from collections import Counter,defaultdict
import contextlib,gzip,hashlib,importlib.util,json,math,sys
from pathlib import Path
from unittest.mock import patch

def check(value,msg):
    if not value:raise ValueError(msg)
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def same(actual,expected,path='result'):
    if isinstance(actual,dict):
        check(isinstance(expected,dict),path)
        for k,v in actual.items():
            check(k in expected,'Unreproduced metric '+path+'/'+k)
            same(v,expected[k],path+'/'+k)
    elif isinstance(actual,list):
        check(isinstance(expected,(list,tuple)) and len(actual)==len(expected),path)
        for i,v in enumerate(actual):same(v,expected[i],path+'/'+str(i))
    elif actual is None:
        check(expected is None or (isinstance(expected,(int,float)) and not math.isfinite(expected)),path)
    elif isinstance(actual,(int,float)):
        check(expected is not None and math.isclose(actual,expected,abs_tol=1e-10,rel_tol=1e-10),path)
    else:check(actual==expected,path)
def verify(folder,annotations=None):
    def read(n):return json.loads((folder/n).read_bytes())
    m,est=map(read,('matrix.json','estimates.json'))
    if annotations is None:annotations=json.loads(gzip.decompress((folder/'scientific_design.json.gz').read_bytes()))
    obs=[json.loads(l) for l in gzip.open(folder/'observations.jsonl.gz','rb')]
    providers={model:p for p,record in m.items() for model in record['models']}
    by=defaultdict(list);truth={}
    for o in obs:
        m1,e,s=o['model'],o['effort'],o['panel']
        panel=m[providers[m1]]['models'][m1]['efforts'][e]['panels'][s]
        if panel['stage']=='main':
            check(m[providers[m1]]['main_admission']['state']=='admitted','Main observation without provider admission')
        ann=annotations[s][o['id']]
        r=dict(ann,id=o['id'],messages=o['id'],result=dict(status=o['status'],text=o['answer'] or '',model=m1,effort=e,
                usage={'output_tokens':o.get('tokens',{}).get('output_tokens',o.get('tokens',{}).get('completion_tokens',0))}),_ob=o)
        by[m1,e,s].append(r);truth[m1,e,s]=m[providers[m1]]['models'][m1]['efforts'][e]
    # Original manifests have a deterministic item order. Restore that order from
    # registered scientific annotations when the analysis uses sorted game/family keys.
    expected_panels=set()
    for provider,prov in m.items():
        for model,record in prov['models'].items():
            for e,det in record['efforts'].items():
                for stem,meta in det['panels'].items():
                    if meta['stage']=='main' and meta.get('finalized') and meta['scheduled']==meta['attempted'] and stem!='pilot_remaining':
                        expected_panels.add('/'.join([model,e,stem]))
                if det.get('closed_loop',{}).get('state')=='complete':
                    expected_panels.add(model+'/'+e+'/closed_loop')
    check(set(est)==expected_panels,'Incorrect inventory of released main results')
    from inventory import project
    shapes=json.loads(gzip.decompress((folder/'scientific_shapes.json.gz').read_bytes()))
    house=folder/'house';worlds=folder/'worlds'
    sys.path[:0]=[str(house),str(worlds)]
    H=load_module('public_house_analysis',house/'analysis.py')
    sys.path.insert(0,str(worlds))
    W=load_module('public_world_analysis',worlds/'analysis.py')
    def extract(row):
        o=row['_ob'];seen=o['exact_candidate_logprobs'];lo,hi=o['log_odds_bounds']
        return dict(odds=(-math.inf if lo is None else lo,math.inf if hi is None else hi),seen=seen,
            aligned=o['aligned'],mass=o['answer_mass_bounds'],variants={},reason='coded',first_token='coded',top_n=len(seen))
    def worows(name,model,e):return by[model,e,name]
    import measure
    with patch.dict(sys.modules,{'analysis':W,'panels':load_module('public_world_panels',worlds/'panels.py')}):
        C=load_module('public_effort_comparison',worlds/'compare.py')
        from downstream import analyze as downstream_analyze
    with patch.object(W,'first',extract),patch.object(H,'first',extract),patch.object(measure,'first',extract):
        for (model,e,stem),rows in by.items():
            if stem not in ('pilot_score','pilot_behavior'):continue
            panel=truth[model,e,stem]['panels'][stem]
            if panel.get('finalized') and 'gate' in panel:
                rec=measure.summarize(rows,stem)
                same(panel['gate'],rec,'house qualification '+stem)
        for (model,e,s),rows in by.items():
            if not s.endswith('_pilot') or s.split('_')[0] not in ('alf','craft','source','matched'):continue
            panel=truth[model,e,s]['panels'][s]
            if panel.get('finalized') and 'gate' in panel:same(panel['gate'],W.gate(rows),'practice '+s)
        for key,values in est.items():
            model,e,s=key.split('/')
            if s=='closed_loop':continue
            channel,tier=s.split('_')
            if channel in ('alf','craft','matched','source'):
                rows=worows(channel+'_1',model,e)+(worows(s,model,e) if tier=='2' else [])
                reconstruct={'behavior':None,'normalized':None,'nats':None}
                method={'alf':W.settled,'craft':W.settled,'source':W.source,'matched':W.matched}[channel]
                qualified=truth[model,e,s]['qualified']
                for ch in reconstruct:
                    if qualified.get(channel+('_behavior' if ch=='behavior' else '_score')):
                        reconstruct[ch]=method(rows,ch)
                if channel=='craft' and qualified.get('craft_behavior'):
                    reconstruct['downstream']=downstream_analyze(rows,W.parse,W.metric)
                if 'higher_minus_lower' in values:
                    low='low' if model in ('gpt-6.2-sol','gpt-6.3-astra') else 'none'
                    lowrows=worows(channel+'_1',model,low)+(worows(s,model,low) if tier=='2' else [])
                    with patch.object(C,'read',side_effect=[((model,low,None),lowrows),((model,e,None),rows)]):
                        reconstruct['higher_minus_lower']=C.compare(channel,[],[])
            else:
                names=[channel+'_core8']
                if tier in ('to24','to96','graded','mitigation'):names.append(channel+'_controls')
                if tier in ('to24','to96'):names.append(channel+'_to24')
                if tier not in ('core8','to24'):names.append(s)
                rows=[r for n in names for r in by[model,e,n]]
                reconstruct=H.run(rows)
                if 'higher_minus_lower' in values:
                    low='low' if model in ('gpt-6.2-sol','gpt-6.3-astra') else 'none'
                    lower=[r for n in names for r in by[model,low,n]]
                    reconstruct['higher_minus_lower']=H.run(lower,rows)['comparison_minus_first']
            expected={}
            for template in ([shapes[channel]] if channel in ('alf','craft','matched','source') else [shapes['score'],shapes['behavior_effort_selectivity']]):
                for field in {'behavior','normalized','nats','downstream','estimates','policy','selectivity','comparison_minus_first'} & reconstruct.keys() & template.keys():
                    projected=project(reconstruct[field],template[field])
                    if isinstance(projected,dict):expected.setdefault(field,{}).update(projected)
            actual={k:v for k,v in values.items() if k!='higher_minus_lower'}
            same(actual,expected,key)
            same(expected,actual,key)
            for field,reported in values.items():
                check(field in reconstruct,'No scientific reconstruction for '+field)
                same(reported,reconstruct[field],key+'/'+field)
    return dict(verified_memberships=len(obs),individual_panel_estimates=sum('/closed_loop' not in k for k in est))
