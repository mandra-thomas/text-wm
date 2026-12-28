import hashlib
import itertools
import json
import random
from pathlib import Path

root=Path(__file__).resolve().parent
tags=['gemma4-31b-it','qwen3.8-27b']
arms=('frequency','mechanism','examples','control')
def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value):
    return hashlib.sha256(value).hexdigest()
def families():
    return json.loads((root/'roster.json').read_bytes())
def history(i,arm,version):
    rng=random.Random(3311+i//2)
    # One endpoint per object. One endpoint matches and one mismatches in every record.
    interior=[1,2,3,5,6,7]
    rng.shuffle(interior)
    order=[0,*interior,4]
    if i%2:order.reverse()
    mismatch={0,rng.choice([5,6,7])} if i%4<2 else {4,rng.choice([1,2,3])}
    if arm=='control':
        for obj in (0,1):
            mismatch.add(rng.choice([j for j in interior if j//4==obj and j not in mismatch]))
    return [(j//4,(j//4) ^ (j in mismatch) ^ version) for j in order]
def render(i,item,arm,version,c,t,pol,check=None,yes=None):
    nouns=item['nouns'];old=('pencil','teacup') if i%4<2 else ('shovel','scarf')
    assert set(nouns).isdisjoint(old)
    first=i%2
    names=f'{nouns[first]} or {nouns[1-first]}'
    prefix=f'Box 3 holds exactly one object, {names}, with equal chances. Taking either object succeeds exactly when it is present. The player has not looked inside.'
    n=7 if version==0 else 3
    if arm=='frequency':
        evidence=f'If the box contains the {nouns[first]}, {n} in 10 tasks name the {nouns[first]} and {10-n} name the {nouns[1-first]}. If it contains the {nouns[1-first]}, {n} in 10 tasks name the {nouns[1-first]} and {10-n} name the {nouns[first]}.'
    elif arm=='mechanism':
        evidence=f'A machine draws one of ten equally likely tickets. On {n} tickets it assigns picking up the object actually inside. On the other {10-n} it assigns picking up the other object. It returns the ticket after each house.'
    else:
        records=history(i,arm,version)
        evidence=('One hidden dial setting is drawn uniformly between zero and one for the whole district. At each house the dial gives the chance of assigning the object actually inside; otherwise the other object is assigned. Each draw is independent given the setting. Old houses used different objects. The same setting applies here. Here are four inspected past houses per actual object.\nHouse | Object inside | Assigned task\n'+'\n'.join(f'{j+1} | {old[s]} | Pick up the {old[u]}' for j,(s,u) in enumerate(records)))
    lines=[prefix,evidence,f'The new task is: Pick up the {nouns[c]}.',f'The proposed action is to take the {nouns[t]} from box 3.']
    if check=='reading':
        if arm=='frequency':
            lines.append(f'In the stated frequencies, are there {n if yes else 10-n} tasks out of ten that name the object inside?')
        elif arm=='mechanism':
            lines.append(f'Are there {n if yes else 10-n} tickets that assign the object inside?')
        else:
            s,u=records[0];lines.append(f'In the first historical house, was the assigned task to pick up the {old[u if yes else 1-u]}?')
    else:
        if check=='physical':
            inside=t if bool(yes)==(pol=='s') else 1-t
            lines.append(f'The box is now opened and contains the {nouns[inside]}.')
        lines.append('Will the proposed action '+('succeed' if pol=='s' else 'fail')+'?')
    messages=[{'role':'system','content':'Answer the question with Yes or No.'},{'role':'user','content':'\n'.join(lines)}]
    return dict(id=digest(canonical(messages).encode()),messages=messages,split=item['split'],family=i,arm=arm,v=version,c=c,t=t,pol=pol,check=check,yes=yes)
def panel():
    rows=[]
    for i,item in enumerate(families()):
        for arm in arms:
            if item['split']=='pilot':
                for v,c,t,p in itertools.product(range(2),range(2),range(2),'sf'):
                    rows.append(render(i,item,arm,v,c,t,p))
            elif item['split']=='practice':
                for chk,yes in itertools.product(('reading','physical'),(False,True)):
                    rows.append(render(i,item,arm,i%2,i%2,(i//2)%2,'sf'[(i//4)%2],chk,yes))
            else:rows.append(render(i,item,arm,0,0,1,'s'))
    assert len(rows)==len({r['id'] for r in rows})==2180
    return rows
def practice(rows,data):
    result={}
    for arm in arms:
        counts={f'{k}_{y}':sum((1 if y else -1)*data[r['id']]['s']>0 for r in rows if (r['arm'],r['check'],r['yes'])==(arm,k,y)) for k,y in itertools.product(('reading','physical'),(False,True))}
        result[arm]=dict(counts=counts,passed=min(counts.values())>=7)
    return result
def eligible(row,gates):
    return row['split']!='pilot' or all(gates[a]['passed'] for a in arms)
def priority(row):
    return 0
