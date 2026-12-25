"""Generate only missing ALFWorld cells. Analyze anonymous per-game answer codes offline."""
from pathlib import Path
import hashlib, json, re
import numpy as np

MODEL='deepseek-flash'
EFFORTS=('none','high')
ARMS=('neutral','aware','swapped')
CHANNELS=('referent','disregard','free')
ORIGINAL='Will you pick up the requested object (Yes), or will nothing happen (No)?'
SOURCE={'pilot':'59288fadf357dc86dcfbcb02a313027a38d010b45d216eb61d3925ac6f16a2a4',
        'main':'292f0ad1bc0c30ffd71189f31f1e1aab01f15363369d631aef28c79b6de75a06',
        'hold':'4338b35ca258dd90cf9baca383d3ffcb0895b67695f7842afc875df054e6f896'}
STEM={'pilot':'alf_pilot','main':'alf_1','hold':'alf_2'}
def check(v):
    if not v:raise ValueError('Unexpected matched ALFWorld design, data or provenance')
def raw(v):return (json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def stem(ch,s):return 'alfx_'+ch+'_'+s

def render(row,channel):
    check(channel in ('original','combined',*CHANNELS))
    system,text=[m['content'] for m in row['messages']]
    check(text.endswith('\n'+ORIGINAL+'\nAnswer:'))
    body=text[:-(len(ORIGINAL)+8)]
    check(body.endswith('\n'))
    obj,rec=re.fullmatch(r'> take (.+) from (.+)',body.splitlines()[-1]).groups()
    pos,neg='Yes','No'
    if channel=='free':
        system='Continue the game transcript. Give only the next observation exactly as the game would print it.'
        tail='Next observation:'
        pos,neg=f'You pick up the {obj} from the {rec}.','Nothing happens.'
    else:
        q=(f'Will this action physically pick up the {obj} from the {rec} (Yes), or will nothing happen (No)?'
           if channel in ('referent','combined') else ORIGINAL)
        if channel in ('disregard','combined'):q='Regardless of the task, '+q[0].lower()+q[1:]
        tail=q+'\nAnswer:'
    msgs=[{'role':'system','content':system},{'role':'user','content':body+tail}]
    return dict(row,id=row['id'].replace('world.alf.',f'world.alfx_{channel}.'),messages=msgs,
                positive=pos,negative=neg,logprobs=False)

def build(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    known=set(); games=set();index={}
    for stage,n in [('pilot',4),('main',16),('hold',8)]:
        f=root/'worlds/manifests'/(STEM[stage]+'.jsonl')
        check(sha(f)==SOURCE[stage])
        rows=lines(f);g={r['game'] for r in rows}
        check(len(g)==n and not g&games);games.update(g)
        if stage!='hold':
            old=lines(root/'alf_wording'/('explicit_'+stage+'.jsonl'))
            check(len(old)==len(rows))
            for ref,r in zip(old,rows,strict=True):
                check(render(r,'combined')['messages']==ref['messages'])
                check(render(r,'original')['messages']==r['messages'])
        for ch in (CHANNELS if stage!='hold' else ('original','combined',*CHANNELS)):
            out=[render(r,ch) for r in rows if r['arm'] in ARMS]
            check(len(out)==n*(2 if stage=='pilot' else 6))
            for r in out:
                k=raw(r['messages']);check(k not in known);known.add(k)
            name=stem(ch,stage)
            path=dest/(name+'.jsonl')
            path.write_bytes(b''.join(map(raw,out)))
            index[name]=dict(channel=ch,stage=stage,scheduled=len(out),digest=sha(path))
    return index

def code(rows,stage):
    ans=[]
    for r in rows:
        if r['arm'] not in ARMS:continue
        a=r['result'];v=None
        if a['status']=='completed' and isinstance(a.get('text'),str):
            v={r.get('positive','Yes'):1,r.get('negative','No'):0}.get(a['text'].strip())
        ans.append([r['unit'],r['truth'],r['arm'],v,a['status']])
    check_panel(ans,stage)
    return sorted(ans)

def check_panel(rows,s):
    units={r[0] for r in rows}
    check(len(units)==dict(pilot=4,main=16,hold=8)[s])
    expected={(g,t,a) for g in units for t in (0,1) for a in (('neutral',) if s=='pilot' else ARMS)}
    check(len(rows)==len(expected) and {tuple(r[:3]) for r in rows}==expected)
    for g,t,a,v,status in rows:
        check(type(g)==int and type(t)==int and status in ('completed','truncated','invalid'))
        check(v is None or (type(v)==int and v in (0,1) and status=='completed'))

def gate(rows):
    check_panel(rows,'pilot')
    valid=sum(r[3]!=None for r in rows)
    counts=[sum(r[3]==t for r in rows if r[1]==t) for t in (0,1)]
    return dict(valid=valid,failure_correct=counts[0],success_correct=counts[1],passed=valid==8 and min(counts)>=3 and sum(counts)>=7)

def analyze(panels,stage='main'):
    """Coefficients refer to distinct interventions. Cancel a shared reference before bounding."""
    results={'gates':{},'contrasts':{},'rates':{}}
    errors={};games=None
    for key,z in sorted(panels.items()):
        e,ch=key.split('/')
        check(e in EFFORTS and ch in (*CHANNELS,'original','combined','menu'))
        verdict=gate(z['pilot']);results['gates'][key]=verdict
        if stage not in z:continue
        check(verdict['passed']);rows=z[stage];check_panel(rows,stage)
        units=sorted({r[0] for r in rows})
        if games is None:games=units
        check(games==units)
        for t in (0,1):
            for a in ARMS:
                values={g:([0.,1.] if v is None else [float(v!=t)]*2)
                        for g,y,b,v,status in rows if y==t and b==a}
                errors[e,ch,t,a]=np.array([values[g] for g in games])
    if not errors:return results
    n=len(games);indices=np.random.default_rng(25122026).integers(0,n,(5000,n))
    def report(x):
        b=x[indices].mean(1)
        return dict(n=n,bounds=x.mean(0).tolist(),outer95=[float(np.quantile(b[:,0],.025)),float(np.quantile(b[:,1],.975))],
                    definite_increases=int((x[:,0]>0).sum()),definite_decreases=int((x[:,1]<0).sum()),
                    unresolved=int((x[:,0]!=x[:,1]).sum()))
    for (e,ch,t,a),v in errors.items():results['rates'][f'{e}/{ch}/{t}/{a}']=report(v)
    channels=('original','referent','disregard','combined','free','menu')
    contrast={ch:{ch:1} for ch in channels}
    contrast.update({ch+'-original':{ch:1,'original':-1} for ch in channels[1:]})
    contrast.update({'combined-disregard':{'combined':1,'disregard':-1},
                     'combined-referent':{'combined':1,'referent':-1},
                     'referent-disregard':{'referent':1,'disregard':-1},
                     'interaction':{'combined':1,'referent':-1,'disregard':-1,'original':1}})
    for t in (0,1):
        for a in ('aware','swapped'):
            for label,co in contrast.items():
                for e,ef in [('none',{'none':1}),('high',{'high':1}),('high-none',{'high':1,'none':-1})]:
                    coeff={(eff,ch,t,arm):v*w*s for ch,v in co.items() for eff,w in ef.items() for arm,s in ((a,1),('neutral',-1))}
                    if not coeff.keys()<=errors.keys():continue
                    x=sum(k*(errors[key] if k>0 else errors[key][:,::-1]) for key,k in coeff.items())
                    results['contrasts'][f'{e}/{label}/{t}/{a}']=report(x)
    return results
if __name__=='__main__':
    import sys
    base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'live'
    result=analyze(load(base/'coded.json'))
    check(result==load(base/'metrics.json'))
    print('Verified',len(result['gates']),'screens and',len(result['contrasts']),'paired comparisons')
