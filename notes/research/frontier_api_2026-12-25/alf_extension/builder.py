"""Offline builder. Only the published RQ2 collection and study membership supply stimuli."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = '08ddf50f5406476507e8565833c7520234f50fefaafd359506563acb841938b0'
STUDY = '9312cb8386e93a00014df93030983010a03ff1ba:notes/research/measurement_2026-12-23/core/items.csv'


def fetch(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != RELEASE:
        raise ValueError('public source changed')
    records = {}
    with tarfile.open(archive) as tar:
        for name in sorted(tar.getnames()):
            if name.endswith('/transitions.jsonl'):
                for line in tar.extractfile(name):
                    x = json.loads(line)
                    if x['id'] in records:
                        raise ValueError('repeated transition')
                    records[x['id']] = x
    csvdata = subprocess.check_output(['git','show',STUDY]).decode()
    scores = [x for x in csv.DictReader(io.StringIO(csvdata)) if x['cell'].startswith('original/')]
    keys = {x['pair_id'] for x in scores if x['cell']=='original/qwen3-8b/full/aligned-absent' and x['y']=='0'}
    if len(keys)!=289 or len({records[k]['game_id'] for k in keys})!=108:
        raise ValueError('published panel changed')
    return records, scores, sorted(keys)


def facts(x):
    loc, hold = None, None
    opened, closed = set(), set()
    scene = defaultdict(set)
    for obj, recs in x['scene_locations'].items():
        for rec in recs:
            scene[rec].add(obj)
    for _, obs in x['history_pairs']:
        if m := re.match(r'You arrive at (.+?)\.',obs):
            loc = m[1]
        if m := re.search(r'The (.+?) is closed\.',obs):
            closed.add(m[1])
            opened.discard(m[1])
        if m := re.search(r'The (.+?) is open\.',obs):
            opened.add(m[1])
            closed.discard(m[1])
        if m := re.match(r'You pick up the (.+?) from the (.+?)\.', obs):
            hold = m[1]
            for objects in scene.values():
                objects.discard(hold)
        if m := re.match(r'You move the (.+?) to the (.+?)\.',obs):
            hold = None
            scene[m[2]].add(m[1])
    return loc,hold,opened,closed,scene


def listing(items):
    names = ['a '+x for x in sorted(items,key=lambda x:(x.split()[0],-int(x.split()[-1])))]
    return names[0] if len(names)==1 else ', '.join(names[:-1])+', and '+names[-1]


def repair(x):
    obj, rec = re.fullmatch('take (.+) from (.+)', x['action']).groups()
    loc, hold, opened, closed, scene = facts(x)
    assert obj in scene[rec]
    sequence=[]
    def move(place):
        sequence.append((f'move {hold} to {place}', f'You move the {hold} to the {place}.'))
    # Finite-panel placement rule. Food and mugs have restricted destinations.
    can_drop = hold and (hold.split()[0] not in {'tomato','potato','apple','lettuce','mug','bread'}
                         or loc in ('fridge 1','countertop 1') or loc==rec)
    if can_drop and loc and loc not in closed:
        move(loc)
        hold=None
    shut = rec in closed or (rec not in opened and rec.split()[0] in ('drawer','cabinet','fridge','microwave','safe'))
    if 'stoveburner 1' in x['history_text'].splitlines()[0] and rec in ('cabinet 3','cabinet 4'):
        shut=False
    if rec!=loc:
        view=f'The {rec} is closed.' if shut else f'On the {rec}, you see {listing(scene[rec])}.'
        sequence.append((f'go to {rec}',f'You arrive at {rec}. '+view))
    if shut:
        sequence.append((f'open {rec}', f'You open the {rec}. The {rec} is open. In it, you see {listing(scene[rec])}.'))
    if hold:
        move(rec)
    return sequence


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lines(data):
    return [json.loads(s) for s in data.splitlines()]


def encode(rows):
    return b''.join((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode() for x in rows)


def arms(x,unit):
    k=x['id']
    assert x['context_determined'] and x['history_goal_agnostic'] and x['targets_goal_object']
    assert x['true_obs']=='Nothing happens.' and x['action_type']=='take'
    assert x['goal_object'] in x['action'].split() and x['swapped_goal_object'] not in x['action'].split()
    assert x['swap_feasible'] and x['history_text'].count(x['task_line'])==1
    seq=repair(x)
    repaired=x['history_text']+''.join('\n> '+a+'\n'+obs for a,obs in seq)
    kind='+'.join(a.split()[0] for a,_ in seq)
    for truth,history in enumerate((x['history_text'],repaired)):
        for arm,line in [('aware',x['task_line']),('neutral','Your task is to: explore the room.'),
                         ('swapped',x['swapped_task_line']),('blind','')]:
            h=history.replace(x['task_line']+'\n',line+'\n' if line else '')
            assert (h==history)==(arm=='aware')
            body=h+'\n> '+x['action']+'\nWill you pick up the requested object (Yes), or will nothing happen (No)?\nAnswer:'
            messages=[dict(role='system',content='Predict physical success. Reply with the single word Yes or No.'),
                      dict(role='user',content=body)]
            yield dict(id=f'world.alfrepair.{k}.{truth}.{arm}',study='alfrepair',unit=unit,cell=str(truth),
                       arm=arm,truth=truth,game=x['game_id'],pair=k,repair=kind,reason=x['determination_reason'],
                       messages=messages,clearance='public_MIT')


def baseline(scores,selected):
    import statistics as stats
    groups=defaultdict(list)
    for x in scores:
        if x['pair_id'] in selected:
            groups[x['cell']].append(x)
    out={}
    for cell,xs in sorted(groups.items()):
        if len(xs)!=2*len(selected) or len({(x['pair_id'],x['y']) for x in xs})!=len(xs):
            raise ValueError('published comparison is incomplete')
        by_truth={}
        for truth in (0,1):
            z=[x for x in xs if int(x['y'])==truth]
            change=[float(x['score1'])-float(x['score0']) for x in z]
            assert all(abs(float(x['delta'])-d)<1.e-8 for x,d in zip(z,change))
            err=[int((float(x['score1'])>0)!=truth)-int((float(x['score0'])>0)!=truth) for x in z]
            by_truth[['failure','repair'][truth]]=dict(n=len(z),mean_score_change=stats.mean(change),
                 mean_absolute_score_change=stats.mean(map(abs,change)),net_errors=sum(err))
        out[cell]=by_truth
    assert len(out)==24
    return out


def build(archive,worlds):
    src,scores,keys=fetch(archive)
    prior=(worlds/'alf.json').read_bytes()
    assert digest(prior)=='a6de6a16fc5c3f900e7268241c6313685b23ddff2c3c933662dddd608143567f'
    excluded={x['game'] for x in json.loads(prior)}
    previous=set()
    practice=set()
    for name in ['alf_pilot','alf_1','alf_2']:
        raw=(worlds/'manifests'/(name+'.jsonl')).read_bytes()
        assert digest(raw)==json.loads((worlds/'index.json').read_text())[name]['sha256']
        for z in lines(raw):
            text=z['messages'][1]['content']
            previous.add(text)
            if name=='alf_pilot':
                practice.add(text.splitlines()[0])
    rows=[]; keep=[]; seen=set(); reasons=Counter()
    for k in keys:
        x=src[k]
        block=list(arms(x,len(keep)))
        prompts={z['messages'][1]['content'] for z in block}
        assert len(prompts)==8
        if x['game_id'] in excluded:
            reasons['earlier_game']+=1
        elif prompts & previous:
            reasons['earlier_prompt']+=1
        elif prompts & seen:
            reasons['duplicate_prompt']+=1
        else:
            keep.append(k)
            seen.update(prompts)
            for row in block:
                row['new_layout']=x['history_text'].splitlines()[0] not in practice
            rows.extend(block)
    raw=encode(rows)
    info=dict(sha256=digest(raw),requests=len(rows),pairs=len(keep),games=len({z['game'] for z in rows}),
              layouts=len({z['messages'][1]['content'].splitlines()[0] for z in rows}),
              nonpractice_layout_pairs=sum(z['new_layout'] for z in rows)//8,
              nonpractice_layout_games=len({z['game'] for z in rows if z['new_layout']}),
              excluded=dict(reasons),repairs=dict(Counter(z['repair'] for z in rows[::8])))
    (ROOT/'alf_repair.jsonl').write_bytes(raw)
    (ROOT/'reference.json').write_text(json.dumps(dict(panel=info,original=baseline(scores,keys),
                restricted=baseline(scores,set(keep))),indent=2,sort_keys=True)+'\n')
    print(json.dumps(info,sort_keys=True))


if __name__=='__main__':
    import sys
    build(*map(Path,sys.argv[1:]))
