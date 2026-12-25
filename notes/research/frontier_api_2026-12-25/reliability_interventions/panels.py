"""Generate the prospective house addendum, using the original offline renderer."""
import argparse
from functools import lru_cache
from fractions import Fraction as F
from pathlib import Path
import hashlib,itertools,json,sys

HERE=Path(__file__).resolve().parent
TRACKS=('prediction','decision')
TREATMENTS=('original','sham','table','posterior','both','repeat')
STAGES=('pilot','core8','fixed8','to24','to96')
STEMS=tuple('hetero_'+t+'_'+s for t in TRACKS for s in STAGES)
def need(x,msg):
    if not x:raise ValueError(msg)
def sha(blob):return hashlib.sha256(blob).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def raw(rows):return ''.join(canonical(r)+'\n' for r in rows).encode()
def frac(q):return [q.numerator,q.denominator]
def likelihood(level,cue):
    need(level in (-2,0,2) and cue in ('A','B'),'law or name')
    q=F(5+2*level,10)
    return q if cue=='A' else 1-q
def posterior(prior,level,cue):
    q=likelihood(level,cue)
    return prior*q/(prior*q+(1-prior)*(1-q))
def offset(p,level,cue):
    q=likelihood(level,cue)
    return p*(1-q)/(p*(1-q)+(1-p)*q)
@lru_cache(maxsize=1)
def source(path):
    path=Path(path).resolve()
    sys.path.insert(0,str(path))
    try:
        import pilot
    finally:sys.path.pop(0)
    need(Path(pilot.__file__).resolve()==path/'pilot.py','wrong renderer')
    return pilot
def equal(left,right,active):
    # Match UTF-8 length and whitespace-delimited word count within each pair.
    need(len(left.split())==len(right.split()),'word count')
    val=left if active else right
    return val.replace(' ',' '*(1+max(len(left.encode()),len(right.encode()))-len(val.encode())),1)
def supplement(item,level,p,treatment):
    need(treatment in TREATMENTS[1:],'format')
    active=treatment in ('table','both')
    supplied=treatment in ('posterior','both')
    a,b=item['A'],item['B']
    get=source(_HOUSE).ls.task_text
    name_a,name_b=get(item,'goal',a),get(item,'goal',b)
    n=int(20*likelihood(level,'A'))
    heading=equal('Task count per twenty','Denominator for each column',active)
    title='Ledger' if treatment=='repeat' else 'Record'
    start=[f'{title} for the proposed action.',f'A means "{name_a}". B means "{name_b}".',
           f'Box 3 state | {heading} | A | B',
           f'Object here | given state | {n if active else 20:02d} | {20-n if active else 20:02d}',
           f'Empty here  | given state | {20-n if active else 20:02d} | {n if active else 20:02d}']
    need((p*100).denominator==1,'exact display')
    note=equal(f'Physical success chance = {int(p*100):02d} per 100',
               'Archive entry number = 37 of 100',supplied)
    start.append('After assignment and before any inspection of box 3, using the stated setup and task:')
    start.append('['+note+']')
    return '\n'.join(start)
_HOUSE=HERE.parent/'house'
def configure(house):
    global _HOUSE
    _HOUSE=Path(house).resolve()
    return source(_HOUSE)
def make(item,track,section,treatment,level,cue,hist='H0',prior=F(1,2),diagnostic=None):
    pilot=source(_HOUSE)
    base=pilot.row(item,'goal',level,hist,cue,track)
    prob=posterior(prior,level,cue)
    final={'H0':prob,'Hs':F(1),'Hf':F(0)}[hist]
    row=dict(base,section=section,treatment=treatment,prior=frac(prior),posterior=frac(final),
             before_inspection=frac(prob),unit=item['id'],diagnostic=diagnostic)
    if treatment=='original':
        need(section!='pilot' and prior==F(1,2),'unregistered original')
        return row
    text=base['messages'][1]['content'];context,question=text.rsplit('\n\n',1)
    if section=='offset':
        lines=context.splitlines()
        need(lines[2].startswith('First, a fair coin'),'prior text')
        lines[2]=(f"First, in {prior.numerator} out of every {prior.denominator} houses box 3 holds a {item['A']}. "
                  "In the rest it is empty. Nothing is moved before the next action.")
        context='\n'.join(lines)
    addition=supplement(item,level,prob,treatment)
    if diagnostic:
        need(section=='pilot' and track=='prediction','separate diagnostic')
        if diagnostic=='law':
            name=pilot.ls.task_text(item,'goal',item[cue])
            question=(f'Question: in houses where box 3 holds a {item["A"]}, is the chance of assigning '
                      f'the task "{name}" greater than one half? Answer Yes or No.\nAnswer:')
            row['correct']=int(likelihood(level,cue)>F(1,2))
        elif diagnostic=='posterior':
            question=('Question: according to the supplied probability of physical success, is failure '
                      'more likely than success? Answer Yes or No.\nAnswer:')
            row['correct']=int(prob<F(1,2))
        else:raise ValueError('diagnostic')
    row['messages'][1]['content']=context+'\n\n'+addition+'\n\n'+question
    row['id']='ht_'+('_'.join(map(str,(section,treatment,level,hist,cue,item['id'],track,diagnostic,prior.numerator,prior.denominator))))
    row['variant']='hetero'
    return row
def practice(track):
    ls=source(_HOUSE).ls
    for j in range(4):
        item=ls.make_item('practice',4+j)
        for i,h in enumerate(('H0','Hs','Hf')):
            for cue in 'AB':
                t=('sham','table','posterior','both')[(j+i)%4]
                level=(-2,2)[(j+(i==2))%2]
                yield make(item,track,'pilot',t,level,cue,h)
    for j in range(4):
        item=ls.make_item('practice',8+j)
        for diagnostic in ('law','posterior'):
            for cue in 'AB':
                t=('table' if diagnostic=='law' else 'both') if j<2 else ('sham' if diagnostic=='law' else 'posterior')
                yield make(item,'prediction','pilot',t,(-2,2)[j%2],cue,diagnostic=diagnostic)
def treatment_rows(track,stage):
    a,b={'core8':(0,8),'to24':(8,24),'to96':(24,96)}[stage]
    for i in range(a,b):
        item=source(_HOUSE).ls.make_item('evaluation',i)
        for t,level,cue in itertools.product(TREATMENTS,(-2,2),'AB'):
            yield make(item,track,'core',t,level,cue)
def fixed(track):
    for i in range(8):
        item=source(_HOUSE).ls.make_item('evaluation',i)
        for t,cue in itertools.product(TREATMENTS[:-1],'AB'):
            yield make(item,track,'random',t,0,cue)
            for h in ('Hs','Hf'):yield make(item,track,'settled',t,-2,cue,h)
        for p,l,c,t in itertools.product([F(1,4),F(1,2),F(3,4)],(-2,2),'AB',('sham','posterior','repeat')):
            prior=offset(p,l,c)
            need(posterior(prior,l,c)==p,'offset')
            yield make(item,track,'offset',t,l,c,prior=prior)
def build(stem,logprobs=False):
    need(stem in STEMS and logprobs is False,'unknown stem or score request')
    _,track,stage=stem.split('_')
    rows=list(practice(track) if stage=='pilot' else fixed(track) if stage=='fixed8' else treatment_rows(track,stage))
    count={'pilot':40,'core8':192,'fixed8':528,'to24':384,'to96':1728}[stage]
    need(len(rows)==len({r['id'] for r in rows})==len({canonical(r['messages']) for r in rows})==count,'duplicate or missing prompts')
    return rows
def load(stem,logprobs=False,root=HERE):
    need(stem in STEMS and logprobs is False,'unknown stem or score request')
    root=Path(root);info=json.loads((root/'index.json').read_text())[stem]
    blob=(root/'manifests'/(stem+'.jsonl')).read_bytes()
    need(sha(blob)==info['sha256'],'manifest digest')
    return list(map(json.loads,blob.splitlines()))
def generate(house,out):
    configure(house)
    out=Path(out);(out/'manifests').mkdir(exist_ok=True,parents=True)
    index={}
    for stem in STEMS:
        rows=build(stem);blob=raw(rows)
        (out/'manifests'/(stem+'.jsonl')).write_bytes(blob)
        index[stem]=dict(sha256=sha(blob),n=len(rows),units=len({r['unit'] for r in rows}))
    (out/'index.json').write_text(json.dumps(index,sort_keys=True,indent=2)+'\n')
    return index
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--house',type=Path,default=_HOUSE)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();print(canonical(generate(a.house,a.out)))
