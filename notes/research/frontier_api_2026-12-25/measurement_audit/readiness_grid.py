"""Build an endpoint-by-setting audit from one immutable public release."""
import json
from pathlib import Path
import sys
def matrix(folder):
    core=json.loads((folder/'matrix.json').read_text())
    ext=json.loads((folder/'extensions/milestones.json').read_text())
    accounting=json.loads((folder/'accounting.json').read_text())
    rows=[]
    for provider,p in core.items():
        for model,md in p['models'].items():
            for effort,setting in md['efforts'].items():
                qual=setting['qualified'];panels=setting['panels']
                def add(study,endpoint,status,why,evidence=None):
                    rows.append(dict(provider=provider,model=model,effort=effort,environment=study,
                        endpoint=endpoint,readiness=status,basis=why,practice=evidence))
                def emit(study,name,kind,flag,panel):
                    yes=qual.get(flag)
                    info=panels.get(panel,{})
                    gate=info.get('gate',{})
                    n=info.get('scheduled',0)
                    exact=info.get('exact_answer_scores',0)
                    evidence=dict(scheduled=n,completed=info.get('completed',0),exact_pairs=exact,
                                  manifest_sha256=info.get('manifest_sha256'),gate=gate)
                    if yes is True:
                        status=('ready for bounded inference' if kind=='score' and exact<n else 'ready')
                        why='Frozen practice criteria passed for this readout. Retain all main observations and their bounds.'
                    elif yes is False:
                        status='currently unassessable'
                        why='Frozen gate failed for this readout.'
                        if kind=='score' and effort=='none' and model.startswith('deepseek') and study=='House':
                            why+=' Separate first-position diagnostic is under validation.'
                            status='under measurement repair'
                        elif kind=='score' and qual.get(flag.replace('_score','_behavior')) is True and '_score' in flag:
                            status='behavioral only';why+=' Generated readout separately admitted.'
                    else:
                        status='currently unassessable'
                        why='This setting has no passing gate for this readout in this release.'
                        if kind=='score' and effort!='none':why='Native first-token candidate scores are outside this registered reasoning-enabled route.'
                        if study=='House' and kind=='score' and model=='deepseek-v4-pro' and effort=='none':
                            why='Original technical byte-alignment screen failed. Separate escape-aware validation is prospective.'
                            status='under measurement repair'
                    add(study,name,status,why,evidence)
                emit('House','Short direct score','score','score','pilot_score')
                emit('House','Strict generated prediction','behavior','prediction','pilot_behavior')
                emit('House','Strict generated attempt or decline','behavior','decision','pilot_behavior')
                original=ext['house'].get(model,{}) if effort=='none' else {}
                add('House','Full original ranked scores and policy thresholds','ready' if original.get('original_evaluate') is True else 'currently unassessable',
                    'Complete original gate and exact coverage required.',original or None)
                for stud,label in [('alf','ALFWorld retrieval'),('craft','Workshop menus'),('source','Source reliability'),('matched','Matched lock histories')]:
                    emit(label,'Generated Yes or No','behavior',stud+'_behavior',stud+'_pilot')
                    emit(label,'First-token Yes versus No','score',stud+'_score',stud+'_pilot')
                for name,stem in [('Matched ALFWorld repair','alf_repair'),('Matched source roles','role_pilot'),('Decision-information prerequisite','sgu_pilot')]:
                    rec=ext['studies'].get('/'.join([model,effort,stem]),{})
                    if stem=='alf_repair' and not rec:gate={'behavior':qual.get('alf_behavior'),'score':qual.get('alf_score')}
                    else:gate=rec.get('gate',{})
                    for ch in ('behavior','score'):
                        passed=gate.get(ch)
                        status='ready for bounded inference' if ch=='score' and passed else 'ready' if passed else 'behavioral only' if ch=='score' and gate.get('behavior') else 'currently unassessable'
                        add(name,ch,status,'Original parent gate for matched repair; dedicated practice gate for the source and prerequisite instruments.',
                            dict(scheduled=rec.get('scheduled'),attempted=rec.get('attempted'),completed=rec.get('completed'),gate=gate))
                add('Workshop','Executed registered two-policy short trajectories',
                    'ready' if qual.get('craft_behavior') and p.get('main_admission',{}).get('state')=='admitted' and setting.get('closed_loop',{}).get('state') in ('complete','funded') else 'currently unassessable',
                    'Requires a funded complete menu track, validated behavior and exact simulator transitions.',setting.get('closed_loop'))
                add('Naturalistic environment replies','Forced multi-token continuation log-likelihood','currently unassessable',
                    'The registered endpoints do not score arbitrary externally supplied continuations.')
    return rows
def save(folder,out,commit):
    rows=matrix(folder)
    (out/'endpoint_matrix.json').write_text(json.dumps(dict(source_commit=commit,rows=rows),indent=1,sort_keys=True)+'\n')
    channels=[('House','Short direct score'),('House','Strict generated prediction'),('House','Strict generated attempt or decline')]+[(s,ch) for s in ['ALFWorld retrieval','Workshop menus','Source reliability','Matched lock histories'] for ch in ['Generated Yes or No','First-token Yes versus No']]
    statuses={'ready':'R','ready for bounded inference':'I','behavioral only':'B','under measurement repair':'M','currently unassessable':'U'}
    s=['# Endpoint-specific measurement readiness','',
       'R indicates a passed gate for the named readout. I indicates inference with retained score bounds. B means only the separate behavioral readout passed. M marks a separate measurement repair under review or validation. Its original endpoint remains closed. U indicates that this release supplies insufficient qualification. These are scientific classifications. Provider funding, simulator availability and reservation are additional conditions for dispatch.','',
       '| Model / reasoning | House score | House prediction | House decision | ALF answer | ALF score | Workshop answer | Workshop score | Source answer | Source score | Matched answer | Matched score |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for m,e in dict.fromkeys((r['model'],r['effort']) for r in rows):
        lookup={(r['environment'],r['endpoint']):r['readiness'] for r in rows if (r['model'],r['effort'])==(m,e)}
        s.append('| '+' | '.join([m+' / '+e]+[statuses[lookup[c]] for c in channels])+' |')
    s+=['','The [full matrix](endpoint_matrix.json) gives separate rows for matched failure/repair, P/Q source roles, the decision-information prerequisite, original house policy scores, closed-loop execution and forced reply likelihoods. Each row names its qualification basis. The eight-query environment gates detect large failures. They do not certify calibration or fine discrimination.','',f'The immutable source release is `{commit}`.','']
    (out/'READINESS.md').write_text('\n'.join(s))
if __name__=='__main__':save(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
