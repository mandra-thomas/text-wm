"""Pure format adapters. Approval, checksums and full-inventory checks stay upstream."""
from collections import defaultdict
import numpy as np
from wf.evidence_processing.stimuli import PRIORS, families
from .transfer import check, schema, digest, sha, number


def development(panel, fs, model, path_sha256, release_sha256, prompt_sha256):
    """Input must be the released prior-frequency Panel from the original supplement."""
    check(getattr(panel, 'stage', None) == 'c' and fs == families('dev') and
          set(panel) == set(PRIORS), 'requires admitted original prior development only')
    cells = []
    for p in PRIORS:
        a = np.asarray(panel[p])
        check(a.shape == (48, 5, 3, 6, 3) and np.isfinite(a).all() and
              np.array_equal(a[..., 2], a[..., :2].mean(-1)), 'oriented combined readout')
        cells.append(a[:, :, :, 1:, 2].transpose(0, 1, 3, 2))
    ids = [r['family_id'] for r in fs]
    exclusion = set(ids + ['EPROC-frequency-v1'])
    exclusion.update(r[k] for k in ('target', 'other', 'box') for r in fs)
    return dict(stage='frequency-prior-development', families=ids, groups=sorted(exclusion),
                model=model, path_sha256=path_sha256, release_sha256=release_sha256,
                prompt_sha256=prompt_sha256, scores=np.stack(cells, axis=2).tolist())


def exploration(records, split, groups, model, path_sha256, inventory_sha256):
    """Only exploration rows with un-oriented yes-minus-no logits. No raw target file."""
    check(digest(records) == inventory_sha256, 'unverified exploration file')
    pairs = defaultdict(dict)
    fields = 'pair_id family template mapping order naming prior k'
    meta = {}
    for r in records:
        schema(r, fields+' task action question polarity prompt_sha256 yes_log_odds')
        key = (r['action'], r['question'])
        check(r['task'] == 'N' and key[0] in ('A', 'B') and key[1] in ('success', 'failure')
              and r['polarity'] == (1 if key[1] == 'success' else -1)
              and number(r['yes_log_odds']) and sha(r['prompt_sha256']), 'exploration only')
        pid = r['pair_id']
        view = {k: r[k] for k in fields.split()}
        check(meta.setdefault(pid, view) == view and key not in pairs[pid], 'variant or duplicate')
        pairs[pid][key] = r
    rows = []
    for pid, z in pairs.items():
        check(len(z) == 4, 'incomplete question inventory')
        neutral = [float(np.mean([z[a, q]['yes_log_odds'] * z[a, q]['polarity']
                                  for q in ('success', 'failure')])) for a in ('A', 'B')]
        prompts = [z[a, q]['prompt_sha256'] for a in ('A', 'B') for q in ('success', 'failure')]
        rows.append(dict(**meta[pid], neutral=neutral, prompt_sha256=prompts))
    return dict(rows=rows, model=model, path_sha256=path_sha256, split=split, groups=groups)


def project(specs, scores, task):
    """Custodian adapter, one authorized task at a time, pinned after native checks."""
    from .inventory import FIELDS
    check(task in ('N', 'A', 'B'), 'unknown forecasting task')
    expected = {s['key']:s for s in specs if s['task'] == task}
    check(expected, 'no task prompts')
    out = []
    for r in scores:
        s = expected.pop(r['key'], None)
        check(s is not None and r['prompt_sha256'] == s['prompt_sha256']
              and number(r['L_raw']), 'score key, task, or prompt drift')
        out.append(dict(**{k:s[k] for k in FIELDS+['task','action','question','polarity','prompt_sha256']},
                        yes_log_odds=r['L_raw']))
    check(not expected, 'incomplete score export')
    return out
