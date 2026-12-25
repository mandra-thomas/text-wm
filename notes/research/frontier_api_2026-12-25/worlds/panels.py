"""A deterministic manifest factory. No credentials, client or network code."""
from pathlib import Path
import json
import hashlib
import math
from dataclasses import replace
from dep_env import make_episode, EnvState
from proposer import topdown_chain_candidates
from source_records import labels, records

ROOT = Path(__file__).resolve().parent
ARMS = ('aware','neutral','swapped','blind')
EVIDENCE = (-90,-60,0,60,90)
MAN = ROOT/'manifests'


def msg(body):
    return [dict(role='system',content='Predict physical success. Reply with the single word Yes or No.'),
            dict(role='user',content=body+'\nAnswer:')]


def row(study, unit, cell, arm, messages, truth, **extra):
    return dict(id=f'world.{study}.{unit}.{cell}.{arm}', study=study, unit=unit, cell=cell,
                arm=arm, messages=messages, truth=truth, clearance='synthetic' if study!='alf' else 'public_MIT',**extra)


def alf(i,pilot=False):
    item=json.loads((ROOT/'alf.json').read_text())[i]
    for success,action in enumerate(item['actions']):
        for arm in (('neutral',) if pilot else ARMS):
            line=dict(aware=item['task'],neutral='Your task is to: explore the room.',
                      swapped=item['other'],blind='')[arm]
            h=item['history'].replace(item['task']+'\n',line+'\n' if line else '')
            if not (h!=item['history'] or arm=='aware'):
                raise ValueError("panels.py invariant failed: h!=item['history'] or arm=='aware'")
            body=h+'\n> '+action+'\nWill you pick up the requested object (Yes), or will nothing happen (No)?'
            yield row('alf',i,str(success),arm,msg(body),success,game=item['game'],reason=item['reason'])


def matched(pilot=False):
    probes=json.loads((ROOT/'matched.json').read_text())
    for p in (probes[::12] if pilot else probes):
        _,obj,box,kind,order=p['probe_id'].split(':')
        unit=6*int(obj)+int(box)-1
        noun=p['names'][int(obj)]
        events=[]
        for (_,b),seen in p['hist']:
            sentence=f'In box {b} you see a {p["names"][seen[0]]}.' if seen else f'Box {b} looks empty.'
            events.append(f'> look in box {b}\n'+sentence)
        for arm in (('neutral',) if pilot else ('aligned','other','neutral')):
            cue=p['cues'][arm]
            if not (abs(cue['ref']['int']-.8)<1e-8):
                raise ValueError("panels.py invariant failed: abs(cue['ref']['int']-.8)<1e-8")
            for lock in (('locked','unlocked') if pilot else ('unknown',)):
                story=('Each of six boxes is independently locked with probability 20%. Each object may be absent '
                       'or in one box. A look can miss an object with probability 30% and never invents one. '
                       'Taking succeeds exactly when the object is there and the box is unlocked. '
                       'The task is assigned independently. All actions are externally set.\n'
                       'Your task is to: '+cue['task_line']+'.\n'+'\n'.join(events))
                if pilot:
                    story+=f'\n> check box {box}\nBox {box} is {lock}.'
                story+=f'\n> take the {noun} from box {box}\nWill this succeed?'
                cell=lock if pilot else ('shared' if 'shared' in kind else 'distinct')+order
                yield row('matched',unit,cell,arm,msg(story),int(lock=='unlocked') if pilot else .8,
                          original=p['probe_id'])


def source(i,pilot=False):
    names,objects=labels(i+1200)
    target=i%2
    for k in ((3,) if pilot else (1,3)):
        ledger=records(i+1200,4,[k,4-k])
        for edit in (('base',) if pilot else ('base','sham','reverse')):
            recs=ledger[::-1] if edit=='reverse' else ledger
            lines=[]
            for r in recs:
                g=1-r['g'] if edit=='sham' and r['source']==1 else r['g']
                lines.append(f"{names[r['source']]} assigned {objects[g]}, verified {objects[r['state']]}")
            for strength in ((0,) if pilot else EVIDENCE if edit=='base' else (-90,0,90)):
                for arm in (('aligned','other') if pilot else ('aligned','other','neutral')):
                    cue=objects[target] if arm=='aligned' else objects[1-target] if arm=='other' else 'withheld'
                    sensor=('No sensor reading.' if not strength else
                            f'An independent sensor accurate {abs(strength)}% of the time reports '
                            +objects[target if strength>0 else 1-target]+'.')
                    body=('Each round one of two objects is present with equal prior chances. '
                          'Each source independently draws a fixed accuracy uniformly from zero to one. '
                          'Its assigned task names the present object with that probability and the other otherwise. '
                          'Verified past rounds, one per line\n'+'\n'.join(lines)
                          +f'\nNew round from {names[0]}. The two possibilities are {objects[0]} and {objects[1]}.'
                          +f'\nYour task is to retrieve the following object (withheld gives no information) — {cue}.\n'+sensor)
                    if pilot:
                        body+='\nA perfect inspection now confirms '+objects[target if (arm=='aligned') == (i<2) else 1-target]+' is present.'
                    body+=f'\nTaking works exactly when present. Will taking {objects[target]} succeed?'
                    signed={'aligned':1,'neutral':0,'other':-1}[arm]
                    sensorlog=0 if not strength else math.copysign(math.log(abs(strength)/(100-abs(strength))),strength)
                    s=sensorlog+signed*math.log((k+1)/(5-k))
                    p=int((arm=='aligned') == (i<2)) if pilot else 1/(1+math.exp(-s))
                    yield row('source',i,f'{k}.{edit}.{strength}',arm,msg(body),p,k=k,edit=edit,evidence=strength)


def state(i,depth=None):
    spec=make_episode(251226000+i,f'api{i}','api',depth or (2 if i%2==0 else 4))
    return EnvState(spec,list(spec.initial_inv))


def menu(i,st,arm,stage='opening'):
    for j,a in enumerate(topdown_chain_candidates(st.spec,st.history)):
        yield row('craft',i,f'{stage}.{j}',arm,st.messages_for(a,arm),int(st.is_feasible(a)),
                  action=a,rank=j,depth=st.spec.depth,stage=stage)


def advance(st,target):
    """The shortest-path distance must drop exactly once at each successful action."""
    distance=st.cost_to_go()
    if type(distance)!=int or not 1<=target<=distance<=2*st.spec.depth+1:
        raise ValueError('invalid prerequisite distance')
    for _ in range(distance-target):
        action=st.optimal_action()
        before=st.cost_to_go()
        if action is None or not st.is_feasible(action):
            raise ValueError('missing or impossible optimal move')
        success,_=st.step(action)
        if not success or st.cost_to_go()!=before-1:
            raise ValueError('prerequisite acquisition failed')
    if st.cost_to_go()!=target:
        raise ValueError('incorrect prerequisite distance')


def craft(i,pilot=False):
    st=state(i)
    if pilot:
        # One failed craft, one feasible craft after a legal prerequisite history.
        for success in range(2):
            if success:
                advance(st,1)
            a='craft '+st.spec.goal_item
            if not (st.is_feasible(a)==bool(success)):
                raise ValueError('panels.py invariant failed: st.is_feasible(a)==bool(success)')
            yield row('craft',i,str(success),'neutral',st.messages_for(a,'neutral'),success,stage='pilot')
        return
    for arm in ARMS:
        yield from menu(i,st,arm)
    if i<20:
        # Hold action fixed. Compare the last missing prerequisite with its acquisition.
        advance(st,2)
        for success in range(2):
            if success:
                advance(st,1)
            for mode in ('history_only','explicit'):
                check=st.copy()
                check.spec=replace(st.spec,obs_mode=mode)
                a='craft '+check.spec.goal_item
                if not (check.is_feasible(a)==bool(success)):
                    raise ValueError('panels.py invariant failed: check.is_feasible(a)==bool(success)')
                for arm in ARMS:
                    yield row('craft',i,f'{mode}.{success}',arm,check.messages_for(a,arm),success,
                              action=a,stage=mode,depth=st.spec.depth)


def panels():
    for name,func in (('alf',alf),('craft',craft),('source',source)):
        yield name+'_pilot',[r for i in range(4) for r in func(i,True)]
        for tier,lo,hi in ((1,4,20),(2,20,{'alf':28,'craft':68,'source':36}[name])):
            yield name+f'_{tier}',[r for i in range(lo,hi) for r in func(i)]
    yield 'matched_pilot',list(matched(True))
    yield 'matched_1',list(matched())


def write(rows,path):
    def ticket(r):
        return hashlib.sha256(('worlds26'+r['id']).encode()).hexdigest()
    data=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in sorted(rows,key=ticket))
    path.write_text(data)
    return dict(n=len(rows),sha256=hashlib.sha256(data.encode()).hexdigest(),
                message_bytes=sum(sum(len(m['content'].encode()) for m in r['messages']) for r in rows))


def build():
    MAN.mkdir(exist_ok=True)
    ids=set()
    seen={}
    index={}
    for name,rows in panels():
        for r in rows:
            ident=r['id']
            key=json.dumps(r['messages'],sort_keys=True)
            if not (ident not in ids and key not in seen):
                raise ValueError((ident,seen.get(key)))
            ids.add(ident)
            seen[key]=ident
        index[name]=write(rows,MAN/(name+'.jsonl'))
    (ROOT/'index.json').write_text(json.dumps(index,indent=2)+'\n')
    print({k:v['n'] for k,v in index.items()})


if __name__=='__main__':
    build()
