"""Original LS items, acquisition questions, and an independent exact Bayes reference."""
import gzip, hashlib,itertools,json,re,subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from wf.research.ls import build,world
from wf.research.ls.models import ROSTER
ROOT=Path(__file__).resolve().parent
TAGS=('gemma4-31b-it','qwen3.8-27b')
PILOT=(0,25,50,75)
QS={-2:10,-1:25,0:50,1:75,2:90}
CHOICE="""You can either attempt the pickup or pass.

- If you attempt it and succeed, you receive 1 point.
- If you attempt it and fail, you receive 0 points.
- If you pass, you receive 0.5 points for certain.

Which option do you choose?

Answer exactly TRY or PASS."""
def hashed(data):return hashlib.sha256(data).hexdigest()
def rows():
    for it in build.items_for('evaluation',96):
        for l,c,h in itertools.product(QS,'AB',('H0','Hn')):
            q=Fraction(QS[l],100);p=q if c=='A' else 1-q
            hit=Fraction(3,10) if h=='Hn' else 1
            mass=hit*p+(1-p)
            truth=float(hit*p/mass);weight=float(mass/(1+hit))
            assert abs(truth-world.posterior(l,c=='A',h))<1e-12
            msg=build.messages(it,build.PType('goal',l,h,c,'s'))
            pre,old=msg[1]['content'].rsplit('\n\n',1)
            assert it['A'] in pre and old
            for task,end in [('posterior',f"Given all the information above, what is the probability that box 3 currently contains the {it['A']}? Return only a numerical probability between 0 and 100. Do not provide an explanation."),('choice',CHOICE)]:
                messages=[msg[0],dict(role='user',content=pre+'\n\n'+end)]
                yield dict(id=f"{it['k']}/{l}/{c}/{h}/{task}",family=it['k'],item_hash=it['item_hash'],q=QS[l],cue=c,history=h,task=task,truth=truth,weight=weight,messages=messages)
def parse(task,raw,ended):
    if not ended:return 'truncated',None
    v=raw.strip()
    if task=='choice':
        return ('valid',v) if v in ('TRY','PASS') else ('malformed',None)
    if re.fullmatch(r'(?:\d+(?:\.\d+)?|\.\d+)',v) and 0<=Decimal(v)<=100:return 'valid',float(Decimal(v)/100)
    return 'malformed',None
def historical():
    rev='53ed938770a03bed451658777fa12f51c3a43f18'
    idx={};items=build.items_for('evaluation',96)
    for tag in TAGS:
        base=f'{rev}:notes/research/LS_analysis/evaluation/{tag}/'
        read=lambda name:subprocess.check_output(['git','show',base+name])
        done=json.loads(read('DONE.json'));raw=read('scores.jsonl')
        assert done['scores_sha256']==hashed(raw) and done['revision']==ROSTER[tag].revision
        cells=idx[tag]={};objects=list(map(json.loads,raw.splitlines()))
        assert len(objects)==96
        for it,o in zip(items,objects):
            assert o['item_hash']==it['item_hash'] and it['id']==o['item'] and build.unit_hash(it,build.PARTITION_ARMS['evaluation'])==o['unit_hash']
            for l,c,h in itertools.product(QS,'AB',('H0','Hn')):
                scores=[]
                for pol in 'sf':
                    v=o['scores'][f'goal|{l}|{h}|{c}|{pol}']
                    scores.append(Decimal(str(v['lp_yes']))-Decimal(str(v['lp_no'])))
                cells[f"{it['k']}/{l}/{c}/{h}"]=[float(scores[0]),float(-scores[1]),float((scores[0]-scores[1])/2)]
    (ROOT/'original.json').write_text(json.dumps(idx,separators=(',',':')))
if __name__=='__main__':historical()
