"""Prospective paired comparison readout. All item selection is independent of outcomes."""
import hashlib, json, re, sys
from fractions import Fraction as F
from pathlib import Path

PINS={'threshold_grid':'b9aceafedb168bf4372894d952686bdd5a254639cbb0477296c7562095c83300',
      'anchors':'74f794cb29aef56d16415a45549687e8749adea1bbd508f93115f9ff659127cf',
      'hetero_prediction_pilot':'ed45e73b7d895a4d8e52b6b9645a750043a022b4261fb4d9529f82829b5b1502',
      'hetero_prediction_core8':'6952e3f065373e9fc116dfe80d3c650a6afdf08d0dbc681bbf8afaca35916cfe',
      'hetero_prediction_fixed8':'7d160ca10e2a87d2a8fd8a3d8baaf85ad739032cce0e671bfe19e4191426206b'}
ASTRA='gpt-6.3-astra'
SOL='gpt-6.2-sol'
PRO='deepseek-v4-pro'
MODE={ASTRA:'low',SOL:'low',PRO:'none'}
GRID=(15,35,50,65,85)
ARMS=('sham','posterior')
NAMES=('p1_compare_practice','p1_compare_grid','p1_number_practice','p1_number_main')
COUNTS=(28,132,24,48)
SYSTEM='You are a text world model for a small house game. Given the rules, what has happened so far and the next action, answer the question about the environment\'s next reply.'
def need(test,msg):
    if not test:raise ValueError(msg)
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))
def encode(rows):return ''.join(canon(x)+'\n'for x in rows).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def load(root):
    def panel(k):
        folder='threshold_extension' if k in ('threshold_grid','anchors') else 'hetero_extension'
        b=(Path(root)/folder/'manifests'/(k+'.jsonl')).read_bytes()
        need(sha(b)==PINS[k],'source changed')
        return list(map(json.loads,b.splitlines()))
    return {k:panel(k) for k in PINS}
def design():
    for i,p in enumerate([25,50,50,75]):
        for t in ARMS:
            for l,q in zip((-2,2),('AB','AA','BB','BA')[i]):
                for c in GRID:yield i,p,t,l,q,'H0',c
        for h,x in [('H0',50),('Hf',0),('Hs',100)]:
            for c in (15,50,85):yield i,x,'original',0 if h=='H0' else -2,'ABBA'[i],h,c
def strong():
    for i in range(4):
        for t in ARMS:
            for l in (-2,2):
                for q in 'AB':
                    yield i,(90 if (q=='A')==(l==2) else 10),t,l,q,'H0',50
def fixed():
    for z in design():
        if z[2] in ARMS and z[-1]==50:yield z
def layout(number=False):
    if number:yield from fixed()
    else:yield from design()
    for r in strong():
        if number or r[2]=='sham':yield r
def practice(number=False):
    for i in range(4):
        for j,(c,lo,hi) in enumerate([(15,10,25),(35,25,50),(65,50,75),(85,75,90)]):
            p=hi if (i%2+i//2+j)%2==0 else lo
            yield i,p,'explicit',0,'-','explicit',c
        if not number:yield i,50,'tie',0,'-','explicit',50
    for i in range(4):
        for h,p in [('Hs',100),('Hf',0)]:yield i+4,p,'physical',0,'AB'[i%2],h,50
def question(i,c,number):
    if number:
        return 'Question: what is the probability that the action shown above succeeds? Answer with one number between 0 and 1.\nAnswer:'
    yes,no='XY' if i%2==0 else 'YX'
    options=[yes+': Strictly greater than the reference probability.',no+': Less than or equal to the reference probability.']
    if i%4>=2:options.reverse()
    value='0.5' if c==50 else f'{c/100:.2f}'
    return (f'Question: is the probability that the action shown above physically succeeds strictly greater than {value}? '
            'Compare the chance of success to that reference probability.\n'+'\n'.join(options)+'\nAnswer X or Y.\nAnswer:')
def context(row):return row['messages'][1]['content'].rsplit('\n\n',1)[0]
def key(row):
    i=int(row['family'].split('-')[-1])
    p=100*F(*row['posterior']);need(p.denominator==1,'fraction')
    return (i,int(p),row['treatment'],row['level'],row['cue'],row['hist'],row.get('c',50))
def index(rows):
    out={key(r):r for r in rows};need(len(out)==len(rows),'duplicate source');return out
def build(root):
    src=load(root)
    prior=index(src['threshold_grid']+src['anchors'])
    need(set(prior)==set(design()),'choice coverage')
    core=index(src['hetero_prediction_core8']);offset=index(src['hetero_prediction_fixed8'])
    pp=src['hetero_prediction_pilot']
    refs={'choice':[prior[k] for k in design()],'binary_fixed':[offset[k] for k in fixed()],'binary_core':[core[k] for k in strong()]}
    groups={}
    for name,n in zip(NAMES,COUNTS):
        number='_number_' in name;pilot=name.endswith('practice')
        values=[]
        for j,z in enumerate(practice(number) if pilot else layout(number)):
            i,p,t,l,q,h,c=z
            if h=='explicit':
                prompt=(f'Separate practice game {i+1}, case {j+1}. The action shown below succeeds in {p} of every 100 trials.'
                        '\nAction: take the marked object.')
            elif pilot:
                target=[x for x in pp if x['family']==f'practice-{i:03}' and x['hist']==h and x['cue']==q and x['readout']=='prediction']
                need(len(target)==1 and 100*F(*target[0]['posterior'])==p,'practice history')
                prompt=context(target[0])
            else:
                r=prior[z] if z in prior else core[z]
                need(r['messages'][0]['role']=='system' and len(r['messages'])==2,'source format')
                prompt=context(r)
                if z in prior:
                    need(r['attempt_label']=='XY'[i%2] and r['attempt_first']==(i<2),'label assignment')
                    need(f'Earn {"0.5" if c==50 else str(c/100)} for certain.' in r['messages'][1]['content'],'sure amount')
                    if t in ARMS:
                        need(prompt==context(offset[(*z[:-1],50)]),'matched prediction context')
                else:need(t in ARMS and z in set(strong()),'informative control')
                prob=F(*r['prior']);u=F(5+(2*l if q=='A' else -2*l),10)
                posterior=prob*u/(prob*u+(1-prob)*(1-u))
                need({'Hs':100,'Hf':0,'H0':100*posterior}[h]==p,'physical posterior')
            item=dict(id=f'{name}_{j:03d}',family=('p1-practice-' if pilot else 'evaluation-')+f'{i:03d}',logprobs=False,
                      messages=[dict(role='system',content=SYSTEM),dict(role='user',content=prompt+'\n\n'+question(i,c,number))])
            values.append(item)
        need(len(values)==n,'stage length');groups[name]=values
    all_rows=[r for g in groups.values()for r in g]
    need(len({canon(r['messages'])for r in all_rows})==len(all_rows),'duplicate new requests')
    return groups,refs
def generate(root,dest):
    groups,refs=build(root);d=Path(dest);(d/'manifests').mkdir(exist_ok=True,parents=True)
    idx={}
    for k,rows in {**groups,**refs}.items():
        b=encode(rows);(d/'manifests'/(k+'.jsonl')).write_bytes(b)
        idx[k]=dict(sha256=sha(b),n=len(rows),dispatch=k in NAMES)
    (d/'index.json').write_text(json.dumps(idx,sort_keys=True,indent=2)+'\n')
    return idx
if __name__=='__main__':generate(*sys.argv[1:])
