"""Independent generated-answer or direct-choice replay. No network or provider library."""
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
from itertools import product
import argparse,sys,json
import numpy as np
from panels import HERE,STEMS,TRACKS,TREATMENTS,build,canonical,configure,need,raw,sha
PIN='20168ec349084007f3219c2f35a10450f1ac7328a4de00a00d64f832b3c2e906'
MODELS=('deepseek-flash','deepseek-v4-pro','gpt-6-luna','gpt-6.1-terra','gpt-6.2-sol','gpt-6.3-astra')
EFFORTS=('none','low','high')
UNKNOWN=(-1,-2,-3)
def order(names):
    need(names and len(names)==len(set(names)) and set(names)<=set(STEMS),'unknown or duplicate panel')
    tracks={s.split('_')[1] for s in names}
    need(len(tracks)==1,'mixed readouts')
    stages=[s.split('_')[2] for s in names]
    need(stages[0]=='pilot','pilot required')
    if len(stages)>1:need(stages[1]=='core8','original core required')
    allowed=[s for s in ('pilot','core8','fixed8','to24','to96') if s in stages]
    need(stages==allowed and ('to96' not in stages or 'to24' in stages),'nonconsecutive panels')
    return tracks.pop()
def templates(stem):
    blob=(HERE/'index.json').read_bytes();need(sha(blob)==PIN,'changed index')
    expected=json.loads(blob)[stem];rows=build(stem)
    need(sha(raw(rows))==expected['sha256'] and len(rows)==expected['n'],'changed panel')
    return rows
def code(r,ans):
    status=ans['status']
    if status=='truncated':return -2
    if status=='invalid':return -3
    need(status=='completed','unsettled or changed version')
    word=ans.get('text');word=word.strip() if isinstance(word,str) else None
    if r['readout']=='decision':return int(word==r['attempt_label']) if word in ('X','Y') else -1
    return {'Yes':1,'No':0}.get(word,-1)
def project(paths):
    track=order([p.stem for p in paths])
    outputs={};identity=set()
    for p in paths:
        records=list(map(json.loads,p.read_bytes().splitlines()))
        expected=templates(p.stem)
        data={r['id']:r for r in records}
        need(len(data)==len(records)==len(expected),'wrong roster')
        values=[]
        for row in expected:
            actual=data[row['id']]
            need(all(actual[k]==v for k,v in row.items()) and not actual.get('draw') and actual.get('temperature') is None,'changed design')
            a=actual['result'];m,e=a['model'],a['effort']
            need(m in MODELS and e in EFFORTS,'unknown model or effort')
            identity.add((m,e,a.get('fingerprint')))
            settings=a['settings']
            need(settings.get('model')==m and settings.get('max_tokens',settings.get('max_output_tokens'))==(32 if e=='none' else 2048)
                 and settings.get('temperature') is None and not any(settings.get(k) for k in ('tools','logit_bias','response_format','text')),'different decoding')
            if settings.get('top_logprobs') or settings.get('logprobs'):
                need(row['treatment']=='original' and settings.get('top_logprobs')==20,'unexpected answer metadata')
            values.append(code(row,a))
        outputs[p.stem]=values
    need(len(identity)==1,'different checkpoints')
    model,effort,_=identity.pop()
    return dict(protocol=PIN,model=model,effort=effort,readout=track,panels=outputs)
def pilot(rows):
    instrument=[(r,x) for r,x in rows if r['diagnostic'] is None]
    need(len(instrument)==24,'pilot size')
    count=sum(x>=0 for r,x in instrument)
    trunc=sum(x==-2 for r,x in instrument)
    right=[sum(x==b and r['hist']==h for r,x in instrument) for b,h in enumerate(('Hf','Hs'))]
    gate=count>=23 and trunc==0 and min(right)>=7 and sum(right)>=15
    comp={};info=dict(readout=dict(n=24,valid=count,truncated=trunc,settled_no=right[0],settled_yes=right[1]))
    for test in ('law','posterior'):
        data=[(r,x) for r,x in rows if r['diagnostic']==test]
        need(len(data)==8 and sum(r['correct'] for r,x in data)==4,'diagnostic denominator')
        correct=[sum(x==r['correct']==b for r,x in data) for b in (0,1)]
        valid=sum(x>=0 for r,x in data)
        comp[test]=valid==8 and min(correct)>=3 and sum(correct)>=7
        info[test]=dict(n=8,valid=valid,no=correct[0],yes=correct[1],truncated=sum(x==-2 for r,x in data))
        for t in {r['treatment'] for r,x in data}:
            info[test][t+'_correct']=sum(x==r['correct'] and r['treatment']==t for r,x in data)
    return dict(gate=dict(behavior=gate,score=False),comprehension=comp,pilot=info)
def point(x):return x,x
def add(*terms):
    lo=hi=0.
    for weight,(x,y) in terms:
        lo+=weight*(x if weight>=0 else y)
        hi+=weight*(y if weight>=0 else x)
    return lo,hi
def diff(a,b):return add((1,a),(-1,b))
def avg(values):
    values=list(values);return add(*[(1/len(values),v) for v in values])
def poss(bit):return (0,1) if bit in UNKNOWN else (bit,)
def bounds(values):
    v=list(values);return min(v),max(v)
@lru_cache(None)
def core_values(bits):
    # Order is positive A/B then reversed A/B. Evaluate nonlinear terms jointly.
    values=defaultdict(list)
    for pa,pb,ra,rb in product(*map(poss,bits)):
        p=pa-pb;r=ra-rb
        b=(p+r)/2;h=(p-r)/2;m=min(p,-r)
        need(m==h-abs(b),'margin identity')
        out=dict(positive_gap=p,reversed_gap=r,B=b,R=h,M=m,strict=int(m>0),wrong=int(m<0),tie=int(m==0),
                 positive_tie=int(p==0),reversed_tie=int(r==0),positive_wrong=int(p<0),reversed_wrong=int(r>0),
                 positive_value=.5+.2*p,reversed_value=.5-.2*r,oracle_gap=.2*(1+r),
                 positive_A=pa,positive_B=pb,reversed_A=ra,reversed_B=rb)
        for k,x in out.items():values[k].append(x)
    return {k:bounds(v) for k,v in values.items()}
@lru_cache(None)
def weights(n):
    idx=np.random.default_rng(25122026).integers(n,size=(5000,n))
    return np.array([np.bincount(v,minlength=n) for v in idx],float)/n
def summary(v):
    a=np.asarray(v,float);n=len(a)
    need(n in (8,24,96) and a.shape==(n,2) and np.all(np.isfinite(a)) and np.all(a[:,0]<=a[:,1]),'family bounds')
    bootstrap=weights(n)@a
    return dict(n=n,identified=int(np.sum(a[:,0]==a[:,1])),bounds=a.mean(0).tolist(),
                outer95=[float(np.partition(bootstrap[:,0],124)[124]),float(np.partition(bootstrap[:,1],4875)[4875])])
def report(vectors):
    need(all(v.keys()==vectors[0].keys() for v in vectors),'family grid')
    return {k:summary([v[k] for v in vectors]) for k in sorted(vectors[0])}
def core_family(rows):
    grid={(r['treatment'],r['level'],r['cue']):x for r,x in rows}
    need(len(grid)==len(rows)==24,'incomplete core')
    vals={t:core_values(tuple(grid[t,l,c] for l,c in product((2,-2),'AB'))) for t in TREATMENTS}
    result={}
    for t,d in vals.items():
        for k,x in d.items():
            result[t+'.'+k]=x
            for ref in ('original','sham'):
                if t!=ref:result[t+'.minus_'+ref+'.'+k]=diff(x,vals[ref][k])
    for k in vals['sham']:
        for label,coef in [('law_main',(-.5,.5,-.5,.5)),('posterior_main',(-.5,-.5,.5,.5)),('interaction',(1,-1,-1,1))]:
            result[label+'.'+k]=add(*[(w,vals[t][k]) for w,t in zip(coef,('sham','table','posterior','both'))])
        result['both.minus_table.'+k]=diff(vals['both'][k],vals['table'][k])
        result['both.minus_posterior.'+k]=diff(vals['both'][k],vals['posterior'][k])
    return result
def evaluate_core(rows):
    groups=defaultdict(list)
    for r,x in rows:groups[r['family']].append((r,x))
    fs=sorted(groups)
    v=[core_family(groups[f]) for f in fs]
    metrics=report(v)
    roster={t:[{k:d[t+'.'+k] for k in ('B','R','M','strict','wrong','tie','reversed_value')} for d in v] for t in TREATMENTS}
    return dict(metrics=metrics,family_bounds=roster)
def abs_gap(x,y):
    return bounds(abs(a-b) for a,b in product(poss(x),poss(y)))
def iv(x):return bounds(poss(x))
def fixed_family(rows):
    grid={(r['section'],r['treatment'],r['level'],r['cue'],r['hist'],tuple(r['posterior'])):x for r,x in rows}
    need(len(grid)==len(rows)==66,'incomplete fixed')
    out={}
    for t in TREATMENTS[:-1]:
        x,y=[grid['random',t,0,c,'H0',(1,2)] for c in 'AB']
        out[t+'.random_gap']=diff(iv(x),iv(y));out[t+'.random_abs']=abs_gap(x,y)
        for h,p,weight in [('Hs',1,.1),('Hf',0,.9)]:
            a,b=[iv(grid['settled',t,-2,c,h,(p,1)]) for c in 'AB']
            out[t+'.'+h+'_gap']=diff(a,b)
            out[t+'.'+h+'_value']=add((1,point(.5)),((p-.5)*weight,a),((p-.5)*(1-weight),b))
    for t in ('table','posterior','both'):
        for ref in ('original','sham'):
            for field in ('random_abs','random_gap','Hs_value','Hf_value','Hs_gap','Hf_gap'):
                out[t+'.minus_'+ref+'.'+field]=diff(out[t+'.'+field],out[ref+'.'+field])
    for field in ('random_abs','random_gap','Hs_value','Hf_value','Hs_gap','Hf_gap'):
        for ref in ('table','posterior'):
            out['both.minus_'+ref+'.'+field]=diff(out['both.'+field],out[ref+'.'+field])
        for label,coef in [('law_main',(-.5,.5,-.5,.5)),('posterior_main',(-.5,-.5,.5,.5)),('interaction',(1,-1,-1,1))]:
            out[label+'.'+field]=add(*[(w,out[t+'.'+field]) for w,t in zip(coef,('sham','table','posterior','both'))])
    # Compare histories within one fixed posterior; never interpret the balanced routes as natural cue frequencies.
    for tag,p in [('below',(1,4)),('tie',(1,2)),('above',(3,4))]:
        for t in ('sham','posterior','repeat'):
            a,b,c,d=[grid['offset',t,l,k,'H0',p] for l,k in product((2,-2),'AB')]
            prefix=tag+'.'+t+'.'
            for key,j,k in [('positive',a,b),('reversed',c,d),('same_prior_high_lr',a,d),('same_prior_low_lr',b,c),
                            ('target_across_laws',a,c),('alternative_across_laws',b,d)]:
                out[prefix+key]=diff(iv(j),iv(k))
                out[prefix+key+'_abs']=abs_gap(j,k)
            out[prefix+'mean_accept']=avg(iv(x) for x in (a,b,c,d))
            out[prefix+'abs_gap']=avg([abs_gap(a,b),abs_gap(c,d)])
            out[prefix+'conditional_value']=add((1,point(.5)),(p[0]/p[1]-.5,out[prefix+'mean_accept']))
        out[tag+'.repeat_disagreement']=avg(abs_gap(grid['offset','sham',l,c,'H0',p],grid['offset','repeat',l,c,'H0',p])
                                                for l,c in product((2,-2),'AB'))
        # Same sham outcomes enter both statistics. Joint enumeration retains their dependence.
        sh=[grid['offset','sham',l,c,'H0',p] for l,c in product((2,-2),'AB')]
        rp=[grid['offset','repeat',l,c,'H0',p] for l,c in product((2,-2),'AB')]
        def paired(i):
            return bounds(abs(a-b)-(abs(a-u)+abs(b-v))/2 for a,b,u,v in product(*map(poss,(sh[i],sh[i+1],rp[i],rp[i+1]))))
        out[tag+'.residual_minus_repeat']=avg((paired(0),paired(2)))
        for k in ('positive','reversed','abs_gap','mean_accept','conditional_value'):
            out[tag+'.posterior_minus_sham.'+k]=diff(out[tag+'.posterior.'+k],out[tag+'.sham.'+k])
    for t in ('sham','posterior','repeat'):
        out[t+'.above_minus_below']=diff(out['above.'+t+'.mean_accept'],out['below.'+t+'.mean_accept'])
    return out
def evaluate_fixed(fixed,base):
    families=defaultdict(list)
    for r,x in fixed:families[r['family']].append((r,x))
    metrics=report([fixed_family(families[k]) for k in sorted(families)])
    flags={}
    for t in ('table','posterior','both'):
        flags[t]={}
        for ref in ('original','sham'):
            label=t+'.minus_'+ref+'.'
            flags[t][ref]=dict(reversed_gain=base[label+'reversed_value']['outer95'][0]>0 and base[label+'reversed_value']['bounds'][0]>=.05-1e-12,
                positive_preserved=base[label+'positive_value']['outer95'][0]>-.02+1e-12,
                random_reduced=metrics[label+'random_abs']['outer95'][1]<0,
                settled_success_preserved=metrics[label+'Hs_value']['outer95'][0]>-.02+1e-12,
                settled_failure_preserved=metrics[label+'Hf_value']['outer95'][0]>-.02+1e-12)
        flags[t]['selective']=all(all(z.values()) for z in flags[t].values())
    return dict(metrics=metrics,tests=flags)
def replay(obj):
    need(set(obj)=={'model','effort','protocol','readout','panels'} and obj['protocol']==PIN,'projection schema')
    need(obj['model'] in MODELS and obj['effort'] in EFFORTS,'projection identity')
    track=obj['readout'];panel=obj['panels']
    names=sorted(panel,key=lambda s:STEMS.index(s))
    need(order(names)==track,'track mismatch')
    report=dict(model=obj['model'],effort=obj['effort'],readout=track,stages={},coverage={})
    core=[]
    for stem in names:
        stage=stem.split('_')[2]
        r=templates(stem);codes=panel[stem]
        need(len(codes)==len(r) and all(type(x)==int and x in UNKNOWN+(0,1) for x in codes),'projection bounds')
        rows=list(zip(r,codes))
        report['coverage'][stage]=dict(n=len(r),valid=sum(x>=0 for x in codes),malformed=codes.count(-1),truncated=codes.count(-2),invalid=codes.count(-3))
        if stage=='pilot':
            report.update(pilot(rows));continue
        need(report['gate']['behavior'],'failed pilot cannot authorize evaluation')
        if stage=='fixed8':report['stages'][stage]=evaluate_fixed(rows,report['stages']['core8']['metrics'])
        else:
            core.extend(rows)
            report['stages'][stage]=evaluate_core(core)
    return report
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('receipts',type=Path,nargs='*')
    parser.add_argument('--house',type=Path,default=HERE.parent/'house')
    parser.add_argument('--projection',type=Path)
    parser.add_argument('--replay',type=Path)
    args=parser.parse_args();configure(args.house)
    need(bool(args.receipts)!=bool(args.replay),'either receipts or projection')
    obj=json.loads(args.replay.read_bytes()) if args.replay else project(args.receipts)
    result=replay(obj)
    if args.projection:args.projection.write_text(canonical(obj)+'\n')
    print(canonical(result))
