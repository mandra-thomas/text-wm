import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
SOURCE='217ac6eb306670eb0e5d4e8e489c64217c906ca2'
FILE='notes/research/sgu_screen_2026-12-24/prompts.jsonl.gz'
STEMS=('sgu_pilot','sgu_primary','sgu_expansion')
PIN='c75a469fc73adaaa56243c5b6a8395d6e39577e4fa3e7126dd6b19d9a7df9dfe'

def load(stem,logprobs=True):
    if stem not in STEMS or type(logprobs)!=bool:
        raise ValueError("invalid stem or measurement setting")
    raw=(ROOT/'index.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PIN:
        raise ValueError("index drift")
    meta=json.loads(raw)[stem]
    payload=(ROOT/'manifests'/(stem+'.jsonl')).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=meta['sha256']:
        raise ValueError("manifest drift")
    rows=[dict(json.loads(line),logprobs=logprobs) for line in payload.splitlines()]
    if len(rows)!=meta['n'] or len({r['unit'] for r in rows})!=meta['units']:
        raise ValueError("denominator drift")
    return rows

def generate(repo):
    raw=subprocess.check_output(['git','-C',str(repo),'show',SOURCE+':'+FILE])
    if hashlib.sha256(raw).hexdigest()!='8ac46a5a3e65ca9044c76d820816546af1245326198d6968da5fd875b559354f':
        raise ValueError("SGU source drift")
    groups={s:[] for s in ('sgu_pilot','sgu_primary','sgu_expansion')}
    for line in gzip.decompress(raw).splitlines():
        d=json.loads(line);fam=d['item'];i=int(fam.split('-')[-1])
        unit=d['unit'];pol=d['polarity'];t=Fraction(d['yes_target'])
        if d['split']=='calibration' and fam.startswith('md-calibration-') and i<4 and t in (0,1):
            stem='sgu_pilot';cell=d['unit'][:-2]
        elif d['split']=='practice' and fam.startswith('md-practice-') and 2<=i<48 and d['question']=='O':
            stem='sgu_primary' if i<18 else 'sgu_expansion'
            if unit.startswith('N|5|-|8|-|-|open|O|'):
                cell='neutral'
            elif unit.startswith('ordinary|G|5|') and '|poster|' in unit and '|open|O|' in unit:
                bits=unit.split('|');cell={'9':'helpful','1':'reversed','5':'random'}[bits[3]]+'_'+bits[6]
            else:continue
        else:continue
        groups[stem].append(dict(id='sgu.'+d['key'],study='sgu',unit=fam,family=fam,cell=cell,
                                 polarity=pol,truth=float(t),messages=d['messages'],logprobs=True,clearance='synthetic'))
    if [len(x) for x in groups.values()]!=[32,224,420]:
        raise ValueError('incorrect roster')
    if len({json.dumps(r['messages']) for rows in groups.values() for r in rows})!=676:
        raise ValueError('overlapping prompts')
    dest=ROOT/'manifests';dest.mkdir(exist_ok=True)
    index={}
    for stem,rows in groups.items():
        payload=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows).encode()
        path=dest/(stem+'.jsonl')
        if path.exists() and path.read_bytes()!=payload:
            raise ValueError('manifest drift')
        path.write_bytes(payload)
        index[stem]=dict(n=len(rows),sha256=hashlib.sha256(payload).hexdigest(),units=len({r['family'] for r in rows}))
    content=(json.dumps(index,indent=2,sort_keys=True)+'\n').encode()
    if hashlib.sha256(content).hexdigest()!=PIN:
        raise ValueError('index mismatch')
    (ROOT/'index.json').write_bytes(content)
if __name__=='__main__':
    import sys
    generate(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())
