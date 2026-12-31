"""Replay the cumulative count-prose experiment including the latest Gemma batch."""
import sys
import json
import gzip
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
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
    data = []
    for name in parts:
        with gzip.open(root/name) as stream:
            data.extend(json.load(stream))
    assert len(data) == len({r['id'] for r in data}) == {'gemma':7360,'qwen':7680}[model]
    return data

if __name__ == '__main__':
    replies.root = here
    replies.source = here
    replies.load = assemble
    replies.run()
