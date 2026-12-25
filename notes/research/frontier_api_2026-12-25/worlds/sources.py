"""Rebuild study inputs from pinned Git objects and the public, de-identified ALFWorld release."""
import ast
import collections
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
ALF_DIGEST = '08ddf50f5406476507e8565833c7520234f50fefaafd359506563acb841938b0'
CRAFT = '55f2ba692f2cb5e6c2ae26e2e4cec98412549733'
PB = '9e9c312dfcb24ca048e54e267612478bbba168a8'


def git(commit, path):
    return subprocess.check_output(['git', 'show', commit+':'+path])


def extract(source, names):
    tree = ast.parse(source)
    return '\n\n'.join(ast.get_source_segment(source, node) for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name in names)+'\n'


def alf_pairs(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ALF_DIGEST:
        raise ValueError("Unexpected ALFWorld release")
    states = collections.defaultdict(lambda: collections.defaultdict(list))
    with tarfile.open(archive) as tar:
        for name in sorted(tar.getnames()):
            if not name.endswith('/transitions.jsonl'):
                continue
            for line in tar.extractfile(name):
                row = json.loads(line)
                if not (row['context_determined'] and row['action_type']=='take' and
                        row['history_goal_agnostic'] and len(row['history_text']) <= 3400 and
                        row['targets_goal_object'] and row['swap_feasible'] and
                        row['swapped_goal_object'] != row['goal_object'] and
                        row['history_text'].count(row['task_line']) == 1):
                    continue
                states[row['game_id']][row['state_idx']].append(row)
    def hashed(x):
        return hashlib.sha256(('api-cross-worlds-1/'+str(x)).encode()).hexdigest()
    games = []
    for game in sorted(states, key=hashed):
        for state in sorted(states[game],key=hashed):
            rows = sorted(states[game][state],key=lambda r:hashed(r['action']))
            good = next((r for r in rows if r['true_obs'].startswith('You pick up ')),None)
            bad = next((r for r in rows if r['true_obs']=='Nothing happens.'),None)
            if not (good and bad):
                continue
            if not (good['history_text']==bad['history_text']):
                raise ValueError("sources.py invariant failed: good['history_text']==bad['history_text']")
            if not (good['task_line']==bad['task_line']):
                raise ValueError("sources.py invariant failed: good['task_line']==bad['task_line']")
            if not (all(r['goal_object'] in r['action'] for r in (good,bad))):
                raise ValueError("sources.py invariant failed: all(r['goal_object'] in r['action'] for r in (good,bad))")
            if not (good['swapped_goal_object'] not in good['action'].split()):
                raise ValueError("sources.py invariant failed: good['swapped_goal_object'] not in good['action'].split()")
            # Explicit allowlist of public environment text; keep no private state or model outputs.
            games.append(dict(game=game, state=state, history=good['history_text'], task=good['task_line'],
                              other=good['swapped_task_line'], reason=bad['determination_reason'],
                              actions=[bad['action'],good['action']]))
            break
    if not (len(games)==32):
        raise ValueError('sources.py invariant failed: len(games)==32')
    return games


def build(archive):
    source=git(CRAFT,'wf/research/ds_pa/dep_env.py')
    import hashlib
    if hashlib.sha256(source).hexdigest()!='d09c6fe6b4c48b291d670ae2cbee226d68117e06ced379df3fc62888e0c1177c':
        raise ValueError('historical simulator drift')
    source=source.replace(b'    assert depth in (2, 3, 4), f"depth must be 2, 3, or 4; got {depth}"',
                          b'    if depth not in (2, 3, 4):\n        raise ValueError("depth must be 2, 3, or 4")')
    (ROOT/'dep_env.py').write_bytes(source)
    loop = git(CRAFT,'wf/research/ds_pa/closed_loop_depdag.py').decode()
    (ROOT/'proposer.py').write_text('from dep_env import EpisodeSpec\n\n'+extract(loop, {'topdown_chain_candidates'}))
    original = git('429dd53b','notes/research/heterogeneous_evidence_2026-12-24/heterogeneous.py').decode()
    (ROOT/'source_records.py').write_text('import numpy as np\n\n'+extract(original, {'records','labels'}).replace(
        "if family in SPLITS['technical'] and ks[0]!=ks[1]:","if family in (0,1) and ks[0]!=ks[1]:"))
    payload = git(PB, 'notes/research/PB_matched_2026-12-25/native_inputs.jsonl.gz')
    probes = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    selected = [row for row in probes if row['hist_len']==5 and row['gen']=='LR1']
    if not (len(selected) == 48):
        raise ValueError('sources.py invariant failed: len(selected) == 48')
    (ROOT/'matched.json').write_text(json.dumps(selected,indent=2)+'\n')
    (ROOT/'alf.json').write_text(json.dumps(alf_pairs(archive),indent=2)+'\n')
    for name in ('ALFWorld-LICENSE','ALFRED-LICENSE','TextWorld-LICENSE.txt'):
        (ROOT/name).write_bytes((Path('licenses')/name).read_bytes())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release',type=Path)
    build(parser.parse_args().release)
