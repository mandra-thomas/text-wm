"""List the public completion, plan and qualification evidence for a matched comparison."""
import argparse,csv,json
from pathlib import Path

def assemble(p):
    read=lambda name:json.loads((p/name).read_bytes())
    plans=read('current_readiness/snapshot.json')['core_jobs']
    registered={(j['model'],j['effort'],j['panel']) for j in read('selective_reasoning/roster.json')}
    ext=read('extensions/milestones.json')
    jobs={tuple(k.split('/')) for k in plans}
    endpoints={'decision':'decision','prediction':'prediction','score':'score','alf':'alf_behavior','craft':'craft_behavior','source':'source_behavior','matched':'matched_behavior'}
    for provider,models in read('matrix.json').items():
        for m,model in models['models'].items():
            for e,r in model['efforts'].items():
                panels=r['panels'];qual=r['qualified']
                def record(stem,qualified,rec,planned,held=False):
                    n=rec.get('attempted',0);goal=rec.get('scheduled');closed=rec.get('finalized') or rec.get('analyzed')
                    if closed:state='completed'
                    elif held:state='held for semantic interpretation'
                    elif n:state='in progress'
                    elif planned:state='scheduled'
                    elif qualified:state='qualified, unscheduled'
                    else:state='unqualified or unregistered'
                    return [provider,m,e,stem,state,n,goal,qualified,rec.get('exact_answer_scores','')]
                for ch,q in endpoints.items():
                    tiers=('core8','controls','graded','mitigation') if ch in ('score','decision','prediction') else ('1','2')
                    for tier in tiers:
                        if tier=='mitigation' and ch=='score':continue
                        stem=ch+'_'+tier;k=(m,e,stem)
                        yield record(stem,bool(qual.get(q)),panels.get(stem,{}),k in jobs or k in registered,stem=='alf_2')
                for group,stems in [('role',('pilot','controls','primary','interaction')),('sgu',('pilot','primary','expansion')),('explicit',('pilot','main')),('outcome',('pilot','main'))]:
                    if group in ('explicit','outcome') and m!='deepseek-flash':continue
                    gate=ext['studies'].get('/'.join((m,e,group+'_pilot')),{}).get('gate',{})
                    for tier in stems:
                        stem=group+'_'+tier
                        rec=ext['studies'].get('/'.join((m,e,stem)),{})
                        yield record(stem,any(gate.values()),rec,False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('release',type=Path);a.add_argument('out',type=Path);x=a.parse_args()
    with x.out.open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['provider','model','effort','panel','status','attempted','scheduled','qualified_channel','exact_scores']);w.writerows(assemble(x.release))
