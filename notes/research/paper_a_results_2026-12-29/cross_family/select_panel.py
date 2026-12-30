"""Select from bare choices only. Selection is written before any mapped summaries."""
from collections import defaultdict
import json,sys
from pathlib import Path
def summarize(values):
 cells=defaultdict(list);n=correct=resolved=0
 for v in values:
    assert set(v)=={'i','first','form','cue','rule','choice'}
    answer=v['choice'];ok=answer==('Yes' if (v['cue']=='A')==(v['rule']==18) else 'No')
    cells[v['i'],v['first'],v['form']].append(ok)
    n+=1;correct+=ok;resolved+=answer in ('Yes','No')
 assert len(cells)==64 and all(len(g)==4 for g in cells.values())
 return dict(both=sum(all(g) for g in cells.values()),literal=resolved,correct=correct,n=n)
def select(bare):
 scores={k:summarize(v) for k,v in bare.items()}
 ranking=sorted((m for m in scores if m in ('llama','olmo','mistral')),key=lambda m:(-scores[m]['both'],-scores[m]['literal'],-scores[m]['correct'],m))
 return dict(scores=scores,ranking=ranking,expand=ranking[:2],shortfall=max(0,2-len(ranking)))
if __name__=='__main__':print(json.dumps(select(json.loads(Path(sys.argv[1]).read_bytes())),sort_keys=True,indent=2))
