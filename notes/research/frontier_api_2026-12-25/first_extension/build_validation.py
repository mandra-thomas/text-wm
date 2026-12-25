"""Construct the disjoint prospective validation set from the unchanged house renderer."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
NOUNS='walnut pendant puck dime necklace charm washer pinwheel radish bowtie sandal shoelace'.split()


def build(root):
    sys.path.insert(0,str(root/'house'))
    from pilot import row,ls
    assert len(set(NOUNS))==12
    assert not set(NOUNS)&set().union(*ls.POOLS.values())
    cells=[(h,r) for h in ('H0','Hn','Hf','Hs') for r in ('s','f')]
    rows=[]
    for k,noun in enumerate(NOUNS):
        item=ls.make_item('practice',k+12)
        item.update(id=f'flashvalidation-{k:03d}',A=noun)
        rows.extend(row(item,'neutral',None,h,'-',pol) for h,pol in cells)
    prompts={json.dumps(r['messages'],sort_keys=True) for r in rows}
    assert len(prompts)==96
    existing=set()
    for group in ('house','worlds'):
        for path in (root/group/'manifests').glob('*.jsonl'):
            existing.update(json.dumps(json.loads(l)['messages'],sort_keys=True) for l in path.read_bytes().splitlines())
    assert not prompts&existing
    raw=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows).encode()
    print('count',len(rows),'checked against',len(existing),'SHA-256',hashlib.sha256(raw).hexdigest())
    (HERE/'flash_validation.jsonl').write_bytes(raw)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
