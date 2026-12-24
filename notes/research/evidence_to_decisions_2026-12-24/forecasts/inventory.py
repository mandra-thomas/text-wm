"""Pre-score declarations. No outcome reader or oracle is used here."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy
import scipy
from wf.evidence_processing import analysis, extensions, stimuli

FIELDS = 'pair_id family template mapping order naming prior k'.split()
QUESTIONS = [(a, q) for a in ('A', 'B') for q in ('success', 'failure')]


def software():
    paths = sorted(p for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_'))
    modules = [analysis, extensions, stimuli]
    files = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    files.update({m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules})
    return dict(files=files, python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__)


def verify(target, inventory, expected, fitted):
    from .transfer import check, digest, schema, sha, BASES
    check(sha(expected) and digest(inventory) == expected, 'pre-score design digest mismatch')
    schema(inventory, 'split model path_sha256 groups families rows exclusions review_sha256 policy')
    check(all(inventory[k] == target[k] for k in ('split', 'model', 'path_sha256', 'groups'))
          and sha(inventory['review_sha256']), 'pre-score roster or release mismatch')
    excluded = inventory['exclusions']
    check(type(excluded) is list and all(type(z) is str and z for z in excluded)
          and not set(excluded).intersection(target['groups']), 'earlier split overlap')
    policy = inventory['policy']
    if target['split'] == 'joint-evaluation':
        schema(policy, 'comparator selection_sha256 protocol_sha256 development_groups fit_sha256')
        check(policy['comparator'] in BASES and sha(policy['selection_sha256'])
              and sha(policy['protocol_sha256']) and policy['fit_sha256'] == digest(fitted)
              and type(policy['development_groups']) is list and policy['development_groups']
              and set(policy['development_groups']) <= set(excluded), 'missing paired selection lock')
    else:
        check(policy is None, 'evaluation policy on development')
    roster = inventory['families']
    check(type(roster) is dict and set(roster) == {r['family'] for r in target['rows']},
          'incomplete family roster')
    for family, desc in roster.items():
        schema(desc, 'template objects histories')
        check(type(desc['objects']) is list and len(set(desc['objects'])) == 2
              and type(desc['histories']) is list and desc['histories']
              and {family, desc['template'], *desc['objects'], *desc['histories']} <= set(target['groups']),
              'missing group identifier')
    prompts = {}
    design = {}
    for r in inventory['rows']:
        schema(r, ' '.join(FIELDS)+' prompt_sha256 goal_prompt_sha256')
        pid = r['pair_id']
        hashes = r['goal_prompt_sha256']
        check(pid not in design and r['family'] in roster
              and r['template'] == roster[r['family']]['template']
              and type(hashes) is list and len(hashes) == 2 and
              all(type(h) is list and len(h) == 4 and all(sha(i) for i in h) for h in hashes),
              'design duplicate, template or goal prompt mismatch')
        design[pid] = {k: r[k] for k in FIELDS + ['prompt_sha256']}
        prompts[pid] = hashes
    for row in target['rows']:
        check(design.pop(row['pair_id'], None) == {k:v for k,v in row.items() if k != 'neutral'},
              'neutral row differs from frozen inventory')
    check(not design, 'missing declared cell, family or mapping')
    return prompts


def declare(specs, model, path_sha256, split, families, exclusions, review_sha256, policy=None):
    """Build from the authorized generator before export, never from received scores."""
    from .transfer import check
    variants = defaultdict(dict)
    metadata = {}
    for s in specs:
        if s['task'] not in ('A', 'B', 'N'):
            check(s['task'] == 'omit', 'unexpected task')
            continue
        pid = s['pair_id']
        desc = {k:s[k] for k in FIELDS}
        key = (s['task'], s['action'], s['question'])
        check(metadata.setdefault(pid, desc) == desc and key not in variants[pid]
              and (s['action'], s['question']) in QUESTIONS, 'bad generated inventory')
        variants[pid][key] = s['prompt_sha256']
    rows = []
    for pid, by_key in variants.items():
        check(len(by_key) == 12, 'expected three complete task inventories')
        n, a, b = [[by_key[task, act, q] for act, q in QUESTIONS] for task in ('N','A','B')]
        rows.append(dict(**metadata[pid], prompt_sha256=n, goal_prompt_sha256=[a,b]))
    groups = sorted({z for f, d in families.items() for z in
                     (f, d['template'], *d['objects'], *d['histories'])})
    return dict(split=split, model=model, path_sha256=path_sha256, groups=groups, families=families,
                rows=rows, exclusions=exclusions, review_sha256=review_sha256, policy=policy)
