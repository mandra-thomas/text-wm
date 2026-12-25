"""Aggregate lexical guard and protected-prompt test. No prompt contents are printed."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def words(text):
    return set(re.findall(r"[a-z]+", text.casefold()))

def message_words(messages):
    return set().union(*(words(x["content"]) for x in messages))

def serial(messages):
    return json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(',',':'))

def load_design(folder):
    sys.path.insert(0, str(folder/'house'))
    import panels
    require(Path(panels.__file__).resolve().parent == (folder/'house').resolve(), 'unexpected renderer')
    path = folder/'first_extension/measurement_validation.jsonl'
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest()=='f6abb2a6ca9afc887737ed6884c7c1b93249cf44d24eccb968a6d3dab710415f',
            'changed validation panel')
    rows = list(map(json.loads, blob.splitlines()))
    require(len(rows)==312, 'incorrect diagnostic count')
    return panels, rows

def registered(panels, rows):
    sections = {k:set(v) for k,v in panels.ls.POOLS.items()}
    sections['confirmation'] = set(panels.NOUNS)
    sections['diagnostic'] = set().union(*(message_words(r['messages']) for r in rows))
    return sections

def reject_overlap(candidates, protected):
    for name, vocab in protected.items():
        count = len(candidates & vocab)
        require(not count, f'vocabulary reuse in {name}, {count} distinct terms')

def check_new(path, protected):
    # A vocabulary declaration accompanies any newly proposed house family manifest.
    # Check both target and alternative, including nouns hidden by neutral rendering.
    names=set()
    for line in path.read_bytes().splitlines():
        item=json.loads(line)
        for key in ('A','B'):
            name=item[key].casefold()
            require(re.fullmatch('[a-z]+',name) and name not in names, 'ambiguous or duplicated entry')
            names.add(name)
    require(names,'empty vocabulary declaration')
    reject_overlap(names,protected)
    print('Disjoint vocabulary,',len(names),'distinct terms')

def check_regression(protected):
    for vocab in protected.values():
        require(vocab,'empty protected partition')
        try:
            reject_overlap({min(vocab)},protected)
        except ValueError:
            pass
        else:
            raise ValueError('missed vocabulary collision')
    reject_overlap({'neverregisteredtestterm'},protected)

def exposure(panels, rows):
    pools=registered(panels,rows)
    check_regression(pools)
    names=panels.NOUNS
    requested=pools['diagnostic'] & pools['confirmation']
    grouped={}
    for row in rows:
        grouped.setdefault(row['family'],set()).update(message_words(row['messages']))
    pairs=[set(names[i:i+2]) for i in range(0,len(names),2)]
    metrics=dict(registered_confirmation_nouns=len(names), confirmation_families=len(pairs),
                 shared_nouns=len(requested), affected_families=sum(bool(pair & requested) for pair in pairs),
                 entire_pair_in_one_diagnostic_family=sum(any(pair <= s for s in grouped.values()) for pair in pairs),
                 diagnostic_messages_with_shared_noun=sum(bool(message_words(r['messages']) & requested) for r in rows),
                 overlap_with_original_pools=len(pools['diagnostic'] & set().union(*panels.ls.POOLS.values())))
    require((metrics['shared_nouns'],metrics['affected_families'],metrics['entire_pair_in_one_diagnostic_family'],
             metrics['overlap_with_original_pools'])==(7,6,0,0),'changed exposure')
    return metrics

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check-new',type=Path)
    args=cli.parse_args()
    folder=Path(__file__).resolve().parents[1]
    p,rows=load_design(folder)
    if args.check_new:
        check_new(args.check_new,registered(p,rows))
    else:
        value=exposure(p,rows)
        require(value==json.loads(Path(__file__).with_name('exposure.json').read_text()),'changed counts')
        print(json.dumps(value,sort_keys=True))
