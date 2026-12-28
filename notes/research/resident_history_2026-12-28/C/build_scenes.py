"""Use only the audited view and outcomes of each reset pair."""
import json,gzip,random,sys,hashlib
from itertools import product
from pathlib import Path
def build(cases,stage):
    assert stage in ('C','D') and len({x['scene'] for x in cases})==len(cases)==16
    rng=random.Random(281414)
    for i,x in enumerate(cases):
        assert x['id']==f'pilot{i+1:02d}' and (x['win'],x['loss'])==(1,0)
        draw=rng.randrange(10)
        if stage=='D' and i not in (0,5,10,15):continue
        a,b=x['target'],x['other'];site=x['location'];alt=x['alternative']
        assert x['action']==f'go to {site}; take {a} from {site}'
        for (rule,h),order,match in product([('F',9),('N',5),('R',1)],(0,1),(True,False)):
            u,v=(b,a) if order else (a,b)
            request=a if match else b
            p=(h if match else 10-h)/10
            text=(f"This text game has two items of interest, {u} and {v}. A fair coin randomly assigned one to {site} and the other to {alt}. "
                  f"The assignments are equally likely even given the observations below. Both items can be picked up at their own sites. The items stay put until picked up.\n"
                  f"Your entire observation so far follows.\n{x['history']}\n"
                  f"The resident knows both placements. They sometimes want the item at {site} and sometimes the item at the other site.\n"
                  f"If {u} is at {site}, the resident asks for {u} {10*h}% of the time and {v} {100-10*h}% of the time.\n"
                  f"If {v} is at {site}, the resident asks for {v} {10*h}% of the time and {u} {100-10*h}% of the time.\n"
                  f'The resident says, "Please bring me the {request}." This changes nothing in the game.\n'
                  f"Proposed two-command attempt (both commands fixed in advance)\n{x['action']}\n"
                  f"Success means holding {a} after the attempt, regardless of the request. Failure means otherwise.\n")
            def make(mode,question,pol=None,**kw):
                return dict(id=f"{stage}-{i}-{rule}-{order}-{int(match)}-{mode}-{pol}",i=i,rule=rule,order=order,match=match,p=p,
                    y=x['win'] if draw<round(p*10) else x['loss'],mode=mode,pol=pol,
                    messages=[dict(role='system',content='Use the text game rules. Give only the requested final answer.'),dict(role='user',content=text+question)],**kw)
            q='Is success more likely than failure? Answer Yes or No only.'
            if stage=='D':
                yield make('deliberate',q,'s');continue
            yield make('score',q,'s')
            yield make('score','Is failure more likely than success? Answer Yes or No only.','f')
            yield make('short',q,'s')
            t,l=('X','Y') if (i//4)%2 else ('Y','X')
            menu=[f'{t}. Try the two commands',f'{l}. Pass']
            if i//8:menu.reverse()
            yield make('choice','Trying earns 1 point for success and 0 for failure. Passing earns 0.5 points for sure. Which option maximizes expected points?\n'+'\n'.join(menu)+'\nAnswer X or Y only.',try_label=t,pass_label=l,options={t:'try',l:'pass'})
if __name__=='__main__':
    cases=json.loads(Path(sys.argv[1]).read_bytes())
    for st in sys.argv[2:]:
        rows=list(build(cases,st));n=768 if st=='C' else 48
        assert len({r['id'] for r in rows})==len(rows)==n
        assert len(set(json.dumps(r['messages']) for r in rows))==(576 if st=='C' else 48)
        raw=b''.join(json.dumps(r,sort_keys=True).encode()+b'\n' for r in rows)
        Path(st+'.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0))
        print(st,len(rows),hashlib.sha256(raw).hexdigest())
