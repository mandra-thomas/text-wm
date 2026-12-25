"""Verify release inventories including the six reviewed changes to frozen source files."""
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess

FREEZE='840961a18f092af6a5d0fc22cdeb8ef4f778b19f'
PROTOCOL='30b55324c59d23818d1b06ea91a022b105e8a34137afdc45019bebb4c1dcf033'
EQUIVALENCE='25b80468895af2c47485b3924f85b0071bd854df92272b91ea47e97b08c2bfcd'

def digest(data):
    return sha256(data).hexdigest()

def verify(folder):
    folder=folder.resolve()
    protocol=folder/'PROTOCOL_SHA256SUMS'
    equivalence=folder/'worlds/equivalence.json'
    if digest(protocol.read_bytes())!=PROTOCOL or digest(equivalence.read_bytes())!=EQUIVALENCE:
        raise ValueError('Frozen protocol or reviewed source equivalence record changed')
    change=json.loads(equivalence.read_bytes())['changed_sources']
    prefix=subprocess.check_output(['git','-C',str(folder),'rev-parse','--show-prefix'],text=True).strip()
    counts={'inventories':0,'entries':0,'reviewed_source_changes':0}
    for inventory in sorted(folder.rglob('*SHA256SUMS')):
        seen=set()
        for line in inventory.read_text().splitlines():
            if not line.strip():continue
            match=re.fullmatch(r'([0-9a-f]{64})\s+\*?(.+)',line)
            if not match:raise ValueError('Invalid checksum record in '+str(inventory))
            expected,name=match.groups()
            if name in seen:raise ValueError('Duplicate checksum entry '+name)
            seen.add(name)
            places=[(parent/name).resolve() for parent in (inventory.parent,folder)]
            places=[p for p in places if p.is_relative_to(folder) and p.is_file()]
            if not any(digest(p.read_bytes())==expected for p in places):
                if inventory!=protocol or not name.startswith('worlds/') or '/'.join(name.split('/')[1:]) not in change:
                    raise ValueError('Checksum mismatch for '+name)
                pair=change[name.split('/',1)[1]]
                original=subprocess.check_output(['git','-C',str(folder),'show',FREEZE+':'+prefix+name])
                if (digest(original)!=expected or pair['original']!=expected or
                        digest((folder/name).read_bytes())!=pair['amendment']):
                    raise ValueError('Frozen or amended source mismatch for '+name)
                counts['reviewed_source_changes']+=1
            counts['entries']+=1
        counts['inventories']+=1
    if counts['reviewed_source_changes']!=len(change):raise ValueError('Incomplete amendment coverage')
    return counts

if __name__=='__main__':
    print(json.dumps(verify(Path(__file__).resolve().parent),sort_keys=True))
