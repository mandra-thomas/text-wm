"""Rebuild the prospective strict scenario tables with the frozen analysis and numeric choices."""
import sys,csv,json,gzip
from pathlib import Path
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'strict_01'))
import importlib.util
spec=importlib.util.spec_from_file_location("baseline",D.parent/"strict_01"/"replay.py")
audit_module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)
def read(p):return json.load(gzip.open(p))
def write(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def run():
    r=audit_module
    r.out.clear()
    seen=set();batches=[];ids=set();groups={}
    for f in sorted(D.glob('part-*.json.gz')):
        t,rows=read(f)
        m,q=t['model'],t['question']
        assert (m,q) not in seen and t['count']==len(rows)==(640 if m=='gemma' else 1280)
        seen.add((m,q));batches.append(t)
        for row in rows:
            ref=(m,row['token']);assert ref not in ids;ids.add(ref)
        if m=='gemma':
            rows.extend(x for x in r.obs('overnight_01/wording') if x['p'].startswith(q) and x['f']=='table')
        assert len(rows)==1280 and all(x['p'] in {q+'b',q+'u',q+'h1',q+'f'} and x['f']=='table' for x in rows)
        groups.setdefault(m,[]).extend(rows)
    for m,rows in sorted(groups.items()):
        probe=[]
        if m in ('gemma','qwen'):
            probe=[x for x in r.obs('open_31/'+('controls' if m=='gemma' else 'qwen')) if x['p'] in ('c10','c11')]
            r.probe_links(m,rows+probe)
        r.panel(m,'original','immediate',rows)
    write('batches',batches)
    if r.out['shared']:write('shared',r.out['shared'])
    else:(D/'shared.csv').write_text('model,sample,mode,format,first_question,first_heading,second_question,second_heading,blocks,comparisons,first,second,both\n')
    for name in ['main','scenarios','bare','intervals','coverage','interpretation']:
        rows=r.out[name]
        if name=='coverage':rows=[v for v in rows if v['bare'] and v['heading']=='neutral']
        if name=='interpretation' and not rows:
            (D/'interpretation.csv').write_text('model,question,house,order,mapping,code_probes_pass,conflict_n,conflict_correct,agreement_correct\n')
        else:write(name,rows)
    report=['# Presence and confidence with matched definition controls','',
      f'**{"Complete" if len(seen)==8 else "Partial"}.** Verified {len(seen)} of eight planned panels, {len(ids):,} of 8,960 new choices. The Gemma bare and relevant cells are reused from the earlier wording study. All other rows are new. Each panel contains 16 whole scenario/code blocks.','',
      'The presence question (q2) is primary and confidence (q4) secondary. The [frozen plan](../strict_01/plan.md) specifies the contrast and follow-up criteria. The numbers below count invalid replies as incorrect and report all attempts first.','']
    names={'ol':'OLMo 3.1 32B','ms':'Mistral Small 3.2 24B','gemma':'Gemma 4 31B IT','qwen':'Qwen3.8 27B'}
    for subset in ['all','strict']:
        report+=['## '+('All scenarios' if subset=='all' else 'Scenarios passing all eight bare choices'),'',
                 '| Model | Question | Blocks | Bare | Filler | Unrelated | Agreement | Conflict | Directed switches | Reverse switches | Unrelated changes |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for v in sorted(r.out['main'],key=lambda z:(z['question'],z['model'])):
            if v['subset']!=subset:continue
            def frac(a,b):return str(v[a])+'/'+str(v[b]) if v['blocks'] else '—'
            row=[names[v['model']],v['question'],str(v['blocks'])]+[frac(a+'_correct',a+'_n') for a in ['bare','filler','unrelated']]+[frac(a,'mapped_pairs') for a in ['agreement','conflict','directed','reverse']]+[frac('unrelated_switch','unrelated_pairs')]
            report.append('| '+' | '.join(row)+' |')
        report+=['']
    report+=['## Primary contrast','','Difference in percentage points between unrelated and conflict accuracy among presence qualifiers, with 95% intact-block intervals.','']
    for m in names:
        if (m,'q2') not in seen:continue
        z=[v for v in r.out['intervals'] if v['model']==m and v['subset']=='strict' and v['estimand']=='unrelated_minus_conflict' and v['question']=='q2']
        if z:
            v=z[0];result=f"{100*v['mean']:.1f} [{100*v['low']:.1f}, {100*v['high']:.1f}] from {v['blocks']} blocks."
        else:result='No eligible block. The conditional estimate is unavailable.'
        report.append('- '+names[m]+' — '+result)
    report+=['','## Shared scenarios','','Among blocks that passed both bare formulations, how often did the choice follow the target under both questions at fixed evidence and presentation?','']
    if not r.out['shared']:report.append('No checkpoint yet has both panels.')
    for v in r.out['shared']:
        answer=f"{v['both']}/{v['comparisons']} matched switches across {v['blocks']} blocks." if v['blocks'] else 'No jointly qualifying blocks.'
        report.append('- '+names[v['model']]+' — '+answer)
    report+=['','See [joint switches](shared.csv) for each wording on this shared set and the strict_unrelated rows in the main counts for scenarios that also passed every unrelated choice.','', 'The [main counts](main.csv) include invalids and all-presentation preservation. See [scenarios](scenarios.csv), [bare reversals](bare.csv), [coverage](coverage.csv), [intervals](intervals.csv) and [identification probes](interpretation.csv). Probes are available for Gemma and Qwen3.8 and omit the statistical evidence. Intervals with one or zero qualifying blocks cannot establish generality. A missing batch is unobserved.','',
    'Run `python -B replay.py` with NumPy and the adjacent strict_01, overnight_01 and open_31 data. Compressed parts contain numeric choices and receipts. The checkpoint and input identities are recorded with each panel.']
    (D/'report.md').write_text('\n'.join(report)+'\n')
if __name__=='__main__':run()
