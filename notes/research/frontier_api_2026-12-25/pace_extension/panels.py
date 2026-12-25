"""Frozen matched-role subset. Only messages are passed to the ordinary API transport."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from native import stimuli

SOURCE='217ac6eb306670eb0e5d4e8e489c64217c906ca2'
STEMS=('role_pilot','role_controls','role_primary','role_interaction')
SIZES=(72,896,1792,1536)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def assignments(split):
    frozen=json.loads((ROOT/'native'/(split+'.json')).read_bytes())
    assert frozen['ordered_families_sha256']==stimuli.canonical(frozen['families'])
    for family,old in zip(stimuli.families(split),frozen['families'],strict=True):
        rows=list(stimuli.prompts(family))
        assert old==dict(family,count=1452,ordered_rows_sha256=stimuli.canonical(rows))
        yield family,rows


def allocate(f,split,cell):
    kind,role,q,_,companion,focal,style,rule,shown,code,truth=cell
    if kind!='main':
        return 'role_pilot' if split=='technical' else 'role_controls'
    # The two selected tuples per family are complements of one another.
    control=f['control']
    flip=style^(control>>2)
    if (rule,shown)!=(((control>>1)&1)^flip,(control&1)^flip):
        return None
    if split=='technical':
        if role=='notice' and companion=='withheld' and q in (5,9):
            return 'role_pilot'
        return None
    if companion=='withheld':
        if q not in (1,5,9):
            return None
        if q in (5,9) and role=='notice' and focal!='withheld':
            return 'role_controls'
        return 'role_primary'
    if q==1:
        return 'role_interaction'


def produce():
    panels={s:[] for s in STEMS}
    for split in ('technical','dev'):
        for f,rows in assignments(split):
            for source in rows:
                stem=allocate(f,split,source['cell'])
                if stem is None:
                    continue
                item=dict(id='role.'+source['key'],study='role',unit=f['id'],family=f['id'],index=f['index'],
                          order_group=f['control'],slot=f['slot'],split=split,cell=source['cell'],
                          messages=source['messages'],truth=source['oracle'],logprobs=True,top_logprobs=20,
                          clearance='synthetic',message_sha256=source['prompt_sha256'])
                panels[stem].append(item)
    assert tuple(map(len,panels.values()))==SIZES
    rows=[row for panel in panels.values() for row in panel]
    assert len({r['message_sha256'] for r in rows})==len({r['id'] for r in rows})==sum(SIZES)
    return panels


def encoded(rows):
    return b''.join((json.dumps(row,sort_keys=True,ensure_ascii=False)+'\n').encode() for row in rows)


def export():
    folder=ROOT/'manifests'
    folder.mkdir(exist_ok=True)
    files={}
    for name,rows in produce().items():
        target=folder/(name+'.jsonl')
        data=encoded(rows)
        if target.exists() and target.read_bytes()!=data:
            raise ValueError('manifest drift')
        target.write_bytes(data)
        files[name]=dict(sha256=sha(data),n=len(rows),units=len({r['unit'] for r in rows}),
                         message_bytes=sum(len(json.dumps(r['messages'],ensure_ascii=False).encode()) for r in rows))
    path=ROOT/'index.json'
    output=json.dumps(files,sort_keys=True,indent=2)+'\n'
    if path.exists() and path.read_text()!=output:
        raise ValueError('index drift')
    path.write_text(output)
    return files


def load(stem,logprobs=True):
    if stem not in STEMS or type(logprobs)!=bool:
        raise ValueError('unknown study or measurement')
    meta=json.loads((ROOT/'index.json').read_bytes())[stem]
    data=(ROOT/'manifests'/(stem+'.jsonl')).read_bytes()
    if sha(data)!=meta['sha256']:
        raise ValueError('manifest drift')
    rows=[json.loads(line) for line in data.splitlines()]
    if len(rows)!=meta['n'] or any(stimuli.canonical(r['messages'])!=r['message_sha256'] for r in rows):
        raise ValueError('message drift')
    return [dict(r,logprobs=logprobs) for r in rows]


if __name__=='__main__':
    print(json.dumps(export(),indent=2))
