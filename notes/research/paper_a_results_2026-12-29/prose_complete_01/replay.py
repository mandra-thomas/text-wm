"""Replay the cumulative count-prose experiment including the final two Gemma batches."""
import sys
import json
import gzip
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root/'distinctions'))
import replies

def assemble(path):
    model = path.name.split('-')[0]
    parts = ['checkpoint_0520/'+path.name]
    if model == 'gemma':
        parts += ['strict_baseline/native_increment.json.gz','cross_family/native_increment.json.gz']
    else:
        parts += ['fresh_formats/native_increment.json.gz','replication_2026-12-30/native_increment.json.gz',
                  'fresh_formats/worked.json.gz']
    parts += [k+'/prose/'+path.name for k in ('update_1918','update_2252')]
    if model == 'gemma':
        parts.append('update_0026/prose/'+path.name)
    parts.append('morning_31/prose/'+path.name)
    if model == 'gemma':
        parts.append('complete_choice_31/prose/'+path.name)
        parts.append('prose_complete_01/'+path.name)
    data = []
    for name in parts:
        with gzip.open(root/name) as stream:
            data.extend(json.load(stream))
    assert len(data) == len({r['id'] for r in data}) == {'gemma':7680,'qwen':7680}[model]
    return data

if __name__ == '__main__':
    replies.root = here
    replies.source = here
    replies.load = assemble
    replies.run()

    # The house-level analysis averages within each statistical direction before comparing signs.
    import collections, math
    sys.path.insert(0,str(root/'update_2026-12-30'))
    import comparative as cp
    for model in ('gemma','qwen'):
        data=collections.defaultdict(dict)
        for row in assemble(here/(model+'-comparative.json.gz')):
            group,mode,i,arm,rule,first,entry,cue=row['id'].split('/')
            key=(int(i),arm,first,entry,cue,int(rule))
            assert key not in data[mode+'_literal']
            data[mode+'_literal'][key]=row['literal']
            data[mode+'_semantic'][key]=row['explicit']
            if mode in ('short','native'):
                a,b=row['lp']
                assert abs(math.exp(a)+math.exp(b)-row['mass'])<1e-5
                data['immediate' if mode=='short' else 'boundary'][key]=round(round(a,6)*1e6)-round(round(b,6)*1e6)
        assert all(len(v)==2560 for v in data.values())
        out,paired,_=cp.replay(data,model)
        cp.csvout(here/(model+'-house.csv'),out)
        cp.dump(here/(model+'-paired.json'),paired)
