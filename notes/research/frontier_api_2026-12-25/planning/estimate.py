"""Cost scenarios. No provider calls, credentials or local databases used."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
RATES={
    'gpt-6-luna':(.1,.01,.5), 'gpt-6.1-terra':(1,.05,5),
    'gpt-6.2-sol':(2,.1,10),'gpt-6.3-astra':(8,.4,40),
    'deepseek-flash':(.3,.006,1.2),'deepseek-v4-pro':(1.32,.044,3.96)}
SCORE=('gpt-6-luna','gpt-6.1-terra','deepseek-flash','deepseek-v4-pro')
WORLDS={'alf':['alf_1','alf_2'],'craft':['craft_1','craft_2'],'source':['source_1','source_2'],'matched':['matched_1']}
HOUSE=['core8','to24','to96','controls','graded','mitigation']


def load(path):
    return json.loads(path.read_bytes())


def lower(m):
    return 'none' if m in SCORE else 'low'


def fraction(v):
    return v['cached']['total']/v['input']['total']


def cost(m,effort,n,inp,out,hit,discount):
    x,c,y=RATES[m]
    return round(n*(inp*((1-hit)*x+hit*c)+out*y)*discount/1e6,8)


def gate(q,study,mode):
    if study in WORLDS:
        field=study+'_'+mode
    elif study in ('decision','prediction'):
        field=study
    elif study in ('full_house','practice'):
        field='score'
    elif study=='closed':
        field='craft_behavior'
    else:
        return 'hypothetical'
    if q.get(field) is False:
        return 'failed'
    if q.get(field) is True:
        return 'practice pass'
    return 'pending'


def matrix(root,usage,work):
    lengths=load(root/'tokenizer/lengths.json')
    allpanels={**load(root/'house/panel_digests.json'),**load(root/'worlds/index.json')}
    for name,row in lengths.items():
        assert row['sha256']==allpanels[name]['sha256']
    rows=[]
    for model in RATES:
        ds=model.startswith('deepseek')
        family='pro' if model=='deepseek-v4-pro' else 'flash'
        for effort in (lower(model),'high'):
            key=model+'/'+effort
            obs=usage['distributions']
            qual=dict(usage['qualification'][key])
            if usage.get('technical_score_screen',{}).get(key,{}).get('pass') is False:
                qual.update(score=False, **{s+'_score':False for s in WORLDS})
            direct=effort=='none'
            if key+'/all' not in obs:
                continue
            template=family+('_chat' if direct else '_thinking')
            def length(names):
                return sum(lengths[n][template]['total'] for n in names)/sum(lengths[n]['n'] for n in names)
            def put(study,mode,n,reference,baseline,purpose,units,central_n=None,maximum_n=None):
                stem=next(k for k in [baseline, 'smoke_score' if direct else 'smoke_behavior','all'] if key+'/'+k in obs)
                stats=obs[key+'/'+stem]
                anchor=length([stem]) if stem in lengths else reference
                if stats['input']['n']!=lengths.get(stem,{}).get('n',0):
                    # Use a completed same-effort screen for prompt-length scaling when available.
                    anchor_stem='smoke_score' if direct else 'smoke_behavior'
                    refstats=obs.get(key+'/'+anchor_stem)
                    ratio=refstats['input']['mean']/length([anchor_stem]) if refstats and refstats['input']['n']==12 else 1.
                else:
                    ratio=stats['input']['mean']/anchor
                inp=reference*ratio
                out=stats['output']['mean']
                hit=fraction(stats)
                charged_n=n if central_n is None else central_n
                worst_n=n if maximum_n is None else maximum_n
                discount=.5 if ds or study!='closed' else 1.
                cap=32 if direct else 2048
                width=2 if study=='closed' else 1.25
                listed=cost(model,effort,charged_n,inp,out,0,1)
                discounted=cost(model,effort,charged_n,inp,out,0,discount)
                pressure=cost(model,effort,math.ceil(1.05*worst_n),width*inp,min(cap,max(math.ceil(1.5*out),stats['output']['p90'])),0,1)
                ceiling=cost(model,effort,worst_n,width*inp,cap,0,1)
                peak_plan=1.30*cost(model,effort,worst_n,max(inp,stats['input']['mean']),
                                    max(4,stats['output']['p90']),0,1)
                rows.append(dict(model=model,effort=effort,study=study,channel=mode,
                    units=units,purpose=purpose,eligibility=gate(qual,study,mode),
                    request_floor=n,requests_reference=charged_n,request_max=worst_n,
                    calibration=stem,observed_n=stats['input']['n'],input_forecast=round(inp,3),
                    output_mean=round(out,3),reasoning_mean=round(stats['reasoning']['mean'],3),
                    observed_cache_share=round(hit,5),online_no_cache_usd=listed,
                    discount_no_cache_usd=discounted,discount_pilot_cache_usd=cost(model,effort,charged_n,inp,out,hit,discount),
                    stress_usd=pressure,output_cap_sensitivity_usd=ceiling,peak_planning_usd=round(peak_plan,8)))
            if direct:
                for part,label in [('practice','practice'),('evaluation','full_house')]:
                    a=work['house'][part]
                    put(label,'score',a['unique'],a['direct_token_totals'][family]/a['unique'],'pilot_score',
                        'Original gate' if part=='practice' else 'Original nine arms and graded controls',a['families'])
            for study,names in WORLDS.items():
                n=sum(lengths[k]['n'] for k in names)
                units,purpose={'source':(32,'Source reliability by sensor strength'), 'matched':(12,'Shared vs distinct and order'),
                           'alf':(24,'Settled object retrieval'),'craft':(64,'Proposal covariance and execution replay')}[study]
                # A shared direct API call can support both channels if both qualify.
                for channel in (['behavior','score'] if direct else ['behavior']):
                    put(study,channel,n,length(names),study+'_pilot',purpose,units)
            for endpoint in ('prediction','decision'):
                names=[endpoint+'_'+name for name in HOUSE]
                n=sum(lengths[k]['n'] for k in names)
                put(endpoint,'behavior',n,length(names),'pilot_behavior','House value and mitigation',96)
            units=work['execution']['per_policy']
            put('closed','behavior',6*units['minimum'],1.5*length(WORLDS['craft']),'craft_pilot',
                'Six policies on the historical roster',180,round(6*units['uniform']),6*units['maximum'])
            if direct:
                names=sum(WORLDS.values(),[])
                put('extra_60k','score',60000,length(names),'pilot_score','Sizing envelope only',None)
            if effort=='high':
                names=sum(WORLDS.values(),[])+['behavior_'+x for x in HOUSE]
                put('high_10k','behavior',10000,length(names),'pilot_behavior','Sizing envelope only',None)
    return rows


def alternatives(rows,usage):
    direct={(r['model'],r['study'],r['channel']):r for r in rows if r['effort']==lower(r['model'])}
    high={(r['model'],r['study'],r['channel']):r for r in rows if r['effort']=='high'}
    def blocks(m):
        subset={s:direct[m,s,'score'] for s in ('full_house','practice','extra_60k')}
        subset['high_10k']=high[m,'high_10k','behavior']
        subset['closed']=direct[m,'closed','behavior']
        return subset
    values={}
    for m in SCORE:
        plans=blocks(m)
        for group,names in [('house',['practice','full_house']),('house_plus_extra',['practice','full_house','extra_60k']),
                            ('with_high',['practice','full_house','extra_60k','high_10k']),
                            ('with_closed',list(plans))]:
            values[m+'/'+group]={field:round(sum(plans[n][field] for n in names),6)
                                    for field in ('online_no_cache_usd','discount_no_cache_usd','discount_pilot_cache_usd','stress_usd')}
    return values


def packages(rows):
    select={(r['model'],r['effort'],r['study'],r['channel']):r for r in rows}
    outcomes={}
    for label,m in [('flash','deepseek-flash'),('pro','deepseek-v4-pro')]:
        for name,effort,parts,channel in [
            ('house','none',['practice','full_house'],'score'),
            ('worlds','none',list(WORLDS),'behavior'),
            ('worlds_high','high',list(WORLDS),'behavior'),
            ('decisions','none',['decision'],'behavior'),
            ('decisions_high','high',['decision'],'behavior'),
            ('extra_60k','none',['extra_60k'],'score'),
            ('high_10k','high',['high_10k'],'behavior')]:
            items=[select[m,effort,s,channel] for s in parts]
            outcomes[label+'/'+name]={k:round(sum(i[k] for i in items),6) for k in
              ('requests_reference','discount_no_cache_usd','online_no_cache_usd','peak_planning_usd','stress_usd')}
    return outcomes


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    args=parser.parse_args()
    usage=load(HERE/'usage.json')
    work=load(HERE/'workload.json')
    rows=matrix(args.study,usage,work)
    assert len({r['model'] for r in rows})==6
    with (HERE/'matrix.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    result=dict(utc=usage['as_of_utc'],tariffs_per_million=RATES,scenarios=alternatives(rows,usage),deepseek_modules=packages(rows))
    (HERE/'metrics.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
