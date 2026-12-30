"""Separate question-polarity extensions. Each case has four unrestricted first-token records."""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,csv,sys

def summarize(groups):
    out=defaultdict(Counter)
    for row in groups:
        panel,model,setting,polarity,i,rule,order,entry,values=row
        z=out[panel,model,setting,polarity]
        z['exchanges']+=1
        orient=1 if polarity=='s' else -1
        score=[orient*(y-n) for y,n,top in values]
        rank=score[0]>score[1] and score[2]<score[3]
        z['ranking_switches']+=int(rank)
        z['outside_rows']+=sum(v[2]=='other' for v in values)
        z['tied_rows']+=score.count(0)
        if any(v[2]=='other' for v in values) or 0 in score:continue
        assert all((y>n)==(t=='Yes') for y,n,t in values)
        z['eligible']+=1
        z['ranking_on_eligible']+=int(rank)
        z['categorical']+=int([v>0 for v in score]==[True,False,False,True])
    fields=['exchanges','ranking_switches','outside_rows','tied_rows','eligible','ranking_on_eligible','categorical']
    return [dict(panel=p,model=m,setting=g,question=q,**{k:t[k] for k in fields}) for (p,m,g,q),t in sorted(out.items())]

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    table=summarize(json.load(gzip.open(root/'other_scores.json.gz')))
    with (root/'other_questions.csv').open('w') as f:
        w=csv.DictWriter(f,table[0],lineterminator='\n')
        w.writeheader();w.writerows(table)
