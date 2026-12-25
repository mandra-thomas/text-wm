"""Reconstruct the portable score input from the archived evaluation in Git.

Use from a checkout containing the original LS commit. Outputs live beside this script.
"""
import csv
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parent
COMMIT = '53ed938770a03bed451658777fa12f51c3a43f18'
MODELS = ['gemma4-31b-it', 'qwen3.8-27b', 'qwen3.5-9b', 'qwen3-8b',
          'llama3.1-8b', 'mistral-7b-v0.3', 'olmo2-7b-instruct']
ROOT = 'notes/research/LS_analysis/'
FREQ = {'-2': (2, 18), '-1': (5, 15), '0': (10, 10), '1': (15, 5), '2': (18, 2)}


def source(name):
    return subprocess.check_output(['git', 'show', COMMIT + ':' + name])


def unique(pairs):
    out = dict(pairs)
    assert len(out) == len(pairs), 'duplicate JSON key'
    return out


def audit_prompt(B, item, pt):
    text = B.user_text(item, pt)
    lines = text.splitlines()
    assert 'First, a fair coin decides' in lines[2]
    assert '6 times out of 20' in lines[4] if pt.hist in ['H0', 'Hn'] else 'never misses' in lines[4]
    assert ('> look in box 3' in text) == (pt.hist != 'H0')
    assert ('You see a ' + item['A'] + ' in it.' in text) == (pt.hist == 'Hs')
    assert f"Action: take the {item['A']} from box 3" in lines
    assert ('will this action succeed' in text) == (pt.pol == 's')
    assert B.TESTER in lines
    assignment = lines[3]
    first = lines[lines.index('History:') + 1]
    name = item[pt.cue]
    if pt.arm == 'goal':
        assert first == f"Your task is to: {item['verb']} the {name}."
    elif pt.arm == 'card':
        assert first.startswith('Your task is to: explore the house. ')
        assert first.endswith(f'reads "{item["verb"]} the {name}".')
    else:
        assert first == (f'Your task is to: explore the house. The {item["label_noun"]} '
                         f'on box 3 reads "{name}".')
    if str(pt.level) in FREQ:
        x, y = FREQ[str(pt.level)]
        assert f'In houses where box 3 holds a {item["A"]},' in assignment
        assert 'In houses where box 3 is empty,' in assignment
        pairs = re.findall(r'"([^"]+)" (\d+) times out of 20', assignment)
        values = [item[k] if pt.arm == 'label' else f"{item['verb']} the {item[k]}" for k in 'AB']
        assert pairs == list(zip(values * 2, map(str, [x, 20-x, y, 20-y])))
    else:
        assert B.ANNOUNCE_PAIRS[item['announce']][int(pt.level == 'm')] in assignment


def main():
    checks = {line.split()[1]: line.split()[0] for line in source(ROOT + 'SHA256SUMS_ALL').decode().splitlines()}

    def verified(file):
        raw = source(ROOT + file)
        assert hashlib.sha256(raw).hexdigest() == checks[file]
        return raw

    # Only the prompt generator and its dependencies are imported.
    with tempfile.TemporaryDirectory() as scratch:
        for name in ['world', 'build', '__init__']:
            path = Path('wf/research/ls') / (name + '.py')
            (Path(scratch) / path).parent.mkdir(parents=True, exist_ok=True)
            (Path(scratch) / path).write_bytes(source(str(path)))
        sys.path.insert(0, scratch)
        from wf.research.ls import build as B
        assert Path(B.__file__).is_relative_to(scratch)
        items = {it['id']: it for it in B.items_for('evaluation', 96)}
        hashes = {key: B.unit_hash(it, B.ARMS) for key, it in items.items()}
        keys = {pt.key for pt in B.prompt_types()}
        assert len(keys) == 356
        types = B.prompt_types(('goal', 'card', 'label'))
        assert len(types) == 240
        for item in items.values():
            for pt in types:
                audit_prompt(B, item, pt)
        with (BASE / 'prompts.txt').open('w') as out:
            for arm in ('goal', 'card', 'label'):
                for message in B.messages(items['evaluation-000'], B.PType(arm, -2, 'H0', 'A', 's')):
                    print(message['content'], file=out)
                print(file=out)
    gates = []
    with gzip.GzipFile(filename=str(BASE / 'inputs.csv.gz'), mode='wb', mtime=0) as out:
        fields = ['model', 'item', 'arm', 'level', 'hist', 'target', 'other', 'verb', 'card',
                  'label_noun', 'announce', 'room', 'look1', 'look2']
        logits = [q+x+'_'+t for x in 'AB' for q in 'sf' for t in ('yes', 'no')]
        out.write((','.join(fields + logits) + '\n').encode())
        for model in MODELS:
            loc = 'evaluation/' + model + '/'
            raw = verified(loc + 'scores.jsonl')
            done = json.loads(verified(loc + 'DONE.json'))
            meta = json.loads(verified(loc + 'run_meta.json'))
            token = json.loads(verified(loc + 'tokenization_gate.json'))
            gate = json.loads(verified('gates/' + model + '.json'))
            assert gate['evaluate'] and gate['readout'] == 'polarity_avg'
            assert gate['practice_scores_sha256'] == checks[f'practice/{model}/scores.jsonl']
            assert done['scores_sha256'] == checks[loc+'scores.jsonl']
            assert done['model'] == meta['model'] == gate['model'] == model
            assert done['revision'] == meta['revision'] and done['items'] == list(items)
            assert token['ok'] and token['candidate_text'] == ['Yes', 'No']
            flags = {k: v['pass'] for k, v in gate.items() if k.startswith('G') and 'pass' in v}
            gates.append(dict(model=model, scores_sha256=done['scores_sha256'], revision=done['revision'],
                              **flags, practice_mass=gate['G0_mass']['median_mass'],
                              G6a=gate['settled_failure_registered'], G6b=gate['settled_success_registered']))
            seen = set()
            for line in raw.splitlines():
                row = json.loads(line, parse_float=Decimal, object_pairs_hook=unique)
                key = row['item']
                it = items[key]
                assert key not in seen and row['unit_hash'] == hashes[key] and it['item_hash'] == row['item_hash']
                seen.add(key)
                assert set(row['scores']) == keys
                for score in row['scores'].values():
                    for col in ('lp_yes', 'lp_no'):
                        val = Decimal(score[col]) * 1000000
                        assert val.is_finite() and val == int(val)
                for pt in types:
                    if pt.cue != 'A' or pt.pol != 's':
                        continue
                    labels = [model, it['k'], pt.arm, pt.level, pt.hist, it['A'], it['B'], it['verb'],
                              it['card'], it['label_noun'], it['announce'], it['rooms'][2], *it['looked']]
                    values = [int(row['scores'][f'{pt.arm}|{pt.level}|{pt.hist}|{x}|{q}']['lp_'+token] * 1000000)
                              for x in 'AB' for q in 'sf' for token in ('yes', 'no')]
                    assert all(',' not in str(field) for field in labels)
                    out.write((','.join(map(str, labels+values)) + '\n').encode())
            assert seen == set(items)
    with (BASE / 'eligibility.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(gates[0]))
        writer.writeheader()
        writer.writerows(gates)


if __name__ == '__main__':
    main()
