"""Compare the observed whole answer to the ordering of Yes and No on that same request."""
from collections import defaultdict
import csv,itertools,json
from pathlib import Path
import sys
from analyze import avg,bound,diff,summary

def run(path):
    cells=defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            if not r['rubric'].startswith(('text_','odds_')):continue
            key=tuple(r[k] for k in ('model','effort','panel','treatment','family','section','history','cue','law','p','prior'))
            if r['rubric'] in cells[key]:raise ValueError('duplicate event row')
            cells[key][r['rubric']]=r['result']
    groups=defaultdict(lambda:defaultdict(list))
    for key,cell in cells.items():
        m,e,pa,t,f,sec=key[:6];a,b=(cell['odds_'+v] for v in 'sf')
        def add(stat,value):groups[(m,e,pa,t,sec,stat)][f].append(value)
        for pol,odds in zip('sf',(a,b)):
            text=cell['text_'+pol]
            if odds.startswith('missing') or float(odds)==0:
                compatible=(0,1)
            else:
                lo,hi=bound(text)
                indicators=[int((float(odds)>0)==x) for x in (lo,hi)]
                compatible=(min(indicators),max(indicators))
            add(pol+'_text_agrees_with_more_probable_answer',compatible)
            add(pol+'_unparsed',(int(text.startswith('missing')),)*2)
        # Evaluate the conjunction on the same context before averaging over families.
        def positive(x):
            return (0,1) if x.startswith('missing') else (int(float(x)>0),)*2
        def both(u,v):return tuple(x*y for x,y in zip(u,v))
        yes=both(bound(cell['text_s']),bound(cell['text_f']))
        favored=both(positive(a),positive(b))
        add('both_event_questions_favor_Yes',favored)
        add('both_event_questions_received_Yes',yes)
        add('both_event_questions_received_and_favor_Yes',both(yes,favored))
        add('zero_threshold_tie',((0,1) if a.startswith('missing') or b.startswith('missing') else (int(float(a)==float(b)),)*2))
    return {'|'.join(k):summary({f:avg(z) for f,z in fams.items()}) for k,fams in sorted(groups.items())}
if __name__=='__main__':
    path=Path(sys.argv[1]);(path/'same_request.json').write_text(json.dumps(run(path/'coded.csv'),sort_keys=True,allow_nan=False)+'\n')
