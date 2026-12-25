"""Reconstruct the fixed public snapshot from a Git checkout without a live campaign."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip, hashlib, json, math, subprocess
import numpy as np
REV='80dc8025e8cf47b136d54dea45225219995613e1'
BASE='notes/research/frontier_api_2026-12-25/'
ARMS=['aware','swapped','blind','neutral']
OUT=Path(__file__).resolve().parent
S={'revision':REV,'inputs_sha256':{},'seed':25122026,'resamples':5000,'reference':'neutral','coverage':{},'binary':{},'scores':{},'wording':{},'replay':{},'verification':Counter()}
def need(ok,msg):
    if not ok: raise ValueError(msg)
def load(name):
    blob=subprocess.check_output(['git','show',REV+':'+BASE+name])
    S['inputs_sha256'][name]=hashlib.sha256(blob).hexdigest()
    data=gzip.decompress(blob) if name.endswith('.gz') else blob
    return [json.loads(x) for x in data.splitlines()] if '.jsonl' in name else json.loads(data)
design=load('scientific_design.json.gz')
obs=defaultdict(dict)
for row in load('observations.jsonl.gz'):
    if row['panel'] not in ('alf_1','craft_1'):continue
    p=row['panel']; k=row['model'],row['effort'],p
    need(row['id'] in design[p] and row['id'] not in obs[k],'unexpected row')
    obs[k][row['id']]=row
matrix=load('matrix.json')
ref=load('estimates.json')
extras=load('extensions/milestones.json')
units=sorted({x['unit'] for x in design['alf_1'].values()})
need(len(units)==16 and set(units)=={x['unit'] for x in design['craft_1'].values()},'units')
idx=np.random.default_rng(S['seed']).integers(len(units),size=(S['resamples'],len(units)))
def clean(x):return float(x) if np.isfinite(x) else None
def metric(a):
    a=np.asarray(a,dtype=float)
    need(a.shape==(16,2) and np.all(a[:,0]<=a[:,1]),'unit denominator')
    avg=a.mean(0); b=a[idx].mean(1)
    need(not np.isnan(b).any(),'invalid bounds')
    lo,hi=[np.quantile(b[:,j],q,method='inverted_cdf') for j,q in enumerate((.025,.975))]
    return dict(n=len(a),mean_bounds=list(map(clean,avg)),outer95=list(map(clean,(lo,hi))))
def diff(x,y):return x-y[:,::-1]
def fixed(a):return np.repeat(np.asarray(a,float)[:,None],2,axis=1)
def check(a,b,category):
    for k in ('mean_bounds','outer95'):
        for x,y in zip(a[k],b[k]):
            need(x==y or x is not None and y is not None and abs(x-y)<1e-10,category+' '+str((x,y)))
    S['verification'][category]+=1
def answer(r,kind):
    if kind=='behavior':
        if r['status']=='completed' and r['answer'] in ('Yes','No'):
            v=int(r['answer']=='Yes'); return v,v
        return 0,1
    need(r['aligned'],'score alignment')
    a,b=r['log_odds_bounds']
    lp=r['exact_candidate_logprobs']
    if len(lp)==2:
        need(abs(lp['Yes']-lp['No']-a)<1e-8 and a==b,'score odds')
    a=-math.inf if a is None else a
    b=math.inf if b is None else b
    if kind=='nats':return a,b
    return tuple(math.exp(min(0,x))/(1+math.exp(-abs(x))) for x in (a,b))
def vectors(data,p,kind):
    g=defaultdict(dict)
    for i,v in design[p].items():
        item=v['unit'],v['arm']
        g[item][v['cell']]=answer(data[i],kind)
    fields={'take.failure':'0','take.success':'1'} if p=='alf_1' else {
      'opening.failure':'opening.0','history.failure':'history_only.0','history.success':'history_only.1',
      'inventory.failure':'explicit.0','inventory.success':'explicit.1'}
    out={k:{a:np.array([g[u,a][c] for u in units]) for a in ARMS} for k,c in fields.items()}
    if p=='craft_1':
        for truth in (0,1):
            key='menu.'+('success' if truth else 'failure')
            out[key]={}
            for a in ARMS:
                out[key][a]=np.array([np.mean([g[u,a][x['cell']] for x in design[p].values() if x['stage']=='opening' and x['truth']==truth and x['arm']==a and x['unit']==u],axis=0) for u in units])
    return out
def summarize(vec,reference=None,kind='behavior'):
    out={}
    for label,d in vec.items():
        stage,direction=label.split('.')
        for a,x in d.items():
            key=stage+'.'+a+'.'+direction
            values={key:metric(x)}
            if a!='neutral':values[key+'.minus_neutral']=metric(diff(x,d['neutral']))
            if reference and stage!='menu':
                for n,v in values.items():check(v,reference[kind][n],kind+'_levels_and_contrasts')
            out.update(values)
    return out
def random_sign(a):
    # Exact paired sign-flip sensitivity, conditional on absolute game effects.
    if not np.all(a[:,0]==a[:,1]): return None
    x=a[:,0]
    mass=Counter({0:1})
    for value in abs(x[x!=0]):
        nxt=Counter()
        for k,v in mass.items():
            nxt[k+value]+=v
            nxt[k-value]+=v
        mass=nxt
    return dict(positive=int(sum(x>0)),negative=int(sum(x<0)),ties=int(sum(x==0)),
                two_sided=sum(v for k,v in mass.items() if abs(k)>=abs(sum(x))-1e-10)/sum(mass.values()))
def compare(low,high,registered=None):
    out={}
    for k,d in low.items():
        out[k]={}
        for a in ARMS:
            h=high[k]
            r={'higher_minus_lower':metric(diff(h[a],d[a]))}
            if a!='neutral':
                gamma=diff(diff(h[a],h['neutral']),diff(d[a],d['neutral']))
                r['gamma_success_prediction']=metric(gamma)
                r['symmetric_null_check']=random_sign(gamma)
                r['gamma_error']=metric(-gamma[:,::-1] if k.endswith('.success') else gamma)
                if registered and k=='take.failure':
                    check(r['gamma_success_prediction'],registered['0.'+a+'.minus_neutral'],'paired_primary')
            out[k][a]=r
    return out
def replay(data,registered):
    # The immutable design contains deterministic success for each action in the initial state.
    # Independently choose an action, then compare every rate to the original simulator.
    result={}; trial={}
    for a in ARMS:
        menu=[]
        for u in units:
            rs=sorted(((int(x['cell'].split('.')[1]),x['truth'],answer(data[i],'behavior')) for i,x in design['craft_1'].items() if x['stage']=='opening' and x['arm']==a and x['unit']==u))
            need([r[0] for r in rs]==list(range(len(rs))) and all(x==y for _,_,(x,y) in rs),'opening coverage')
            menu.append([(t,b[0]) for _,t,b in rs])
        result[a]={}
        for policy in ('original','last_fallback','prerequisite_first'):
            y=defaultdict(list)
            for rs in menu:
                if policy=='prerequisite_first':rs=list(reversed(rs))
                j=next((i for i,(_,b) in enumerate(rs) if b),None)
                t=rs[j if j is not None else (-1 if policy=='last_fallback' else 0)][0]
                y['executed_failure'].append(1-t)
                y['all_rejected'].append(j is None)
                y['harmful_fallback'].append(j is None and not t)
                y['wrong_accept'].append(j is not None and not t)
            result[a][policy]={}
            for k,values in y.items():
                x=fixed(values); trial[a,policy,k]=x
                v=metric(x);check(v,registered[a][policy][k],'one_step_replay')
                result[a][policy][k]=v
        errors=[sum(t!=b for t,b in rs) for rs in menu]
        result[a]['multiple_errors_same_menu']=metric(fixed([x>=2 for x in errors]))
        result[a]['menus_with_error']=metric(fixed([x>0 for x in errors]))
        result[a]['total_errors']=sum(errors)
    for a in ARMS[:-1]:
        for pol in ('original','last_fallback','prerequisite_first'):
            for k in ('executed_failure','all_rejected','harmful_fallback','wrong_accept'):
                v=metric(diff(trial[a,pol,k],trial['neutral',pol,k]))
                result[a][pol][k+'_minus_neutral']=v
    return result
for provider in matrix.values():
    for model,profile in provider['models'].items():
        for p in ('alf_1','craft_1'):
            binary={}
            for e,settings in profile['efforts'].items():
                info=settings['panels'].get(p,{})
                label='/'.join((model,e,p))
                data=obs[model,e,p];x=list(data.values());q=settings['qualified']
                study=p.split('_')[0]
                parse=sum(r['status']=='completed' and r['answer'] in ('Yes','No') for r in x)
                exact=sum(len(r['exact_candidate_logprobs'] or {})==2 and r['aligned'] for r in x)
                complete=bool(info.get('finalized'))
                S['coverage'][label]=dict(behavior_gate=q.get(study+'_behavior',False),score_gate=q.get(study+'_score',False),
                   finalized=complete,roster=len(design[p]),recorded=len(x),valid_binary=parse,
                   truncated=sum(r['status']=='truncated' for r in x),exact_pair=exact,
                   censored=sum(r['aligned'] for r in x)-exact,unaligned_or_unmeasured=sum(not r['aligned'] for r in x),
                   output_tokens=sum(r['tokens'].get('completion_tokens',r['tokens'].get('output_tokens',0)) for r in x))
                if not complete:continue
                need(set(data)==set(design[p]) and label in ref,'completed panel coverage')
                if q.get(study+'_behavior'):
                    binary[e]=vectors(data,p,'behavior')
                    S['binary'][label]=summarize(binary[e],ref[label])
                    if p=='craft_1':S['replay'][label]=replay(data,ref[label]['downstream'])
                if q.get(study+'_score'):
                    S['scores'][label]={k:summarize(vectors(data,p,k),ref[label],k) for k in ('normalized','nats')}
            if {'none','high'}<=set(binary):
                reg=ref[model+'/high/'+p]['higher_minus_lower']
                need(profile['efforts']['none']['panels'][p]['manifest_sha256']==profile['efforts']['high']['panels'][p]['manifest_sha256'],'manifest mismatch')
                S['binary'][model+'/interaction/'+p]=compare(binary['none'],binary['high'],reg)
                if model=='deepseek-flash' and p=='alf_1':flash=binary
# Zero count bounds determine all per-game errors without requiring private texts.
e=extras['studies']
for effort in ('none','high'):
    key='deepseek-flash/'+effort+'/'
    explicit=e[key+'explicit_main']
    need(explicit['analyzed'] and explicit['completed']==128 and e[key+'explicit_pilot']['gate']['behavior'],'wording gate')
    effects=explicit['metrics']['effects']
    need(len(effects)==8 and all(v['error_count_bounds']==[0,0] for v in effects.values()),'unidentified per-game explicit cells')
    filled={k:{a:fixed([int(k.endswith('.success'))]*16) for a in ARMS} for k in flash[effort]}
    change=compare(flash[effort],filled)
    for k in change:
        for a in ARMS[:-1]:
            title=('false_accept' if k.endswith('failure') else 'false_reject')+'.'+a
            check(change[k][a]['gamma_error'],effects[title]['change_in_contrast'],'wording_change')
    S['wording'][effort]={'explicit':summarize(filled),'explicit_minus_original':change,
                         'continuation_pilot':e[key+'outcome_pilot']['metrics']['pilot']}
    if e[key+'outcome_pilot']['gate']['behavior']:
        v=e[key+'outcome_main']
        S['wording'][effort]['continuation']={k:{field:r[field] for field in ('error_count_bounds','minus_exploration') if field in r} for k,r in v['metrics']['effects'].items()}
        S['wording'][effort]['continuation_completed']=v['completed']
    else:need(key+'outcome_main' not in e,'failed pilot proceeded')
S['wording']['explicit_gamma']=compare(filled,filled)
S['wording']['change_in_gamma']={k:{a:metric(-diff(diff(flash['high'][k][a],flash['high'][k]['neutral']),diff(flash['none'][k][a],flash['none'][k]['neutral']))[:,::-1]) for a in ARMS[:-1]} for k in filled}
S['wording']['continuation_gamma']='not assessable'
S['closed_loop']='no released paired execution'
need(not extras['rollouts'],'unexpected live games')
(OUT/'metrics.json').write_text(json.dumps(S,allow_nan=False,indent=2,sort_keys=True)+'\n')
print(S['verification'])
