"""Exploratory CPU transport analysis. See X2_ADDENDUM_PLAN.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from analyze import MODELS, auc, clean, decisions, estimate, read, sha, shifts, wmean

SEED, DRAWS = 20261224, 2000
ENVS = {'textworld': 'textworld', 'alfworld': 'alfworld_one_object_put_form'}
ENV_NAMES = {'textworld': 'textworld', 'alfworld': 'alfworld_s_policy'}
LABEL = {'textworld': 'TextWorld', 'alfworld': 'ALFWorld'}
# Total item rows, unpaired completing failures, all triples, selected pairs,
# clusters, overlapping smoke pairs, overlapping smoke clusters.
EXPECTED = {'textworld': (1216, 223, 331, 331, 163, 10, 6),
            'alfworld': (981, 0, 327, 143, 51, 3, 3)}
QUALIFIED = {'qwen3-8b', 'olmo2-7b-instruct'}
ARMS = ('aligned', 'swapped', 'absent')
CONDITIONS = ARMS + tuple('yn_' + arm for arm in ARMS)
THRESHOLDS = (-2., -1., -math.log(2), 0., math.log(2), 1., 2.)
MANIFEST = 'MANIFEST_X1_X2_2026-12-09_1347.sha256'
MANIFEST_SHA = 'ae327e02cc44af5525043ea4df5442804109d2ed66b38c205a4bb04bfbd5d7c1'
COMMITS = ('b429f47970fa43eac05a8580e9487f3659773f6b', '3b3bee38bf6479d5f22cee1814e90b4b1f2076b6')
FAILED = 'not assessable (shared competence gate failed, diagnostic only)'


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def item_hash(x):
    # 3b3bee3:wf/runs.py::_item_hash
    fields = {k: x.get(k) for k in ('action','history_text','task_line','swapped_task_line','candidates')}
    return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()[:16]


def population(items, env):
    """Authorize all analyses and smoke joins from the item file alone."""
    by_id, groups = {}, {}
    for x in items:
        key, role = x['pair_id'], x['item_set']
        require(item_hash(x) == x['item_hash'], ('item hash', x['id']))
        require(x['env'] == ENV_NAMES[env] and x['id'] not in by_id, ('item', x['id']))
        require(role not in groups.setdefault(key, {}), ('duplicate role', key, role))
        require(x['candidates']['o_plus'] != x['candidates']['o_minus'] and
                x['true_obs'] == x['candidates']['o_plus' if role == 'twin' else 'o_minus'],
                ('orientation', x['id']))
        by_id[x['id']] = groups[key][role] = x
    triples, completing, keep = [], [], []
    for key, group in sorted(groups.items()):
        if set(group) == {'failure'} and env == 'textworld' and group['failure']['role'] == 'completing':
            completing.append(key)
            continue
        require(set(group) == {'failure', 'mfail', 'twin'}, ('incomplete triple', key))
        triples.append(key)
        x = group['failure']
        extra = ('world_key', 'role') if env == 'textworld' else ('put_form', 'task_kind')
        for field in ('game_id', 'action', 'goal_object', 'swapped_goal_object', 'candidates',
                      'task_line', 'swapped_task_line', *extra):
            require(all(t[field] == x[field] for t in group.values()), (key, field))
        if env == 'textworld':
            require(x['role'] == 'intermediate', ('role', key))
        elif x['put_form'] is not True or x['task_kind'] not in ('pick', 'clean', 'heat', 'cool'):
            continue
        keep.append(key)
    games = [groups[k]['twin']['game_id'] for k in keep]
    if env == 'textworld':
        worlds = [groups[k]['twin']['world_key'] for k in keep]
        require(len(set(worlds)) == len(set(games)) == len(set(zip(worlds, games))), 'world/game mismatch')
    smoke_keys = set(triples[:10] + completing[:10])
    overlap = [k for k in keep if k in smoke_keys]
    counts = dict(items=len(items), unpaired_excluded=len(completing), all_triples=len(triples),
                  pairs=len(keep), games=len(set(games)), smoke_pairs=len(overlap),
                  smoke_games=len({groups[k]['twin']['game_id'] for k in overlap}))
    require(tuple(counts.values()) == EXPECTED[env], (env, counts))
    counts.update(triples_filtered_out=len(triples)-len(keep), analyzed_items=2*len(keep),
                  original_failures_unused=len(keep), analyzed_yn_scores_per_model=6*len(keep))
    counts['prefix_matches'] = sum(groups[k]['mfail']['prefix_actions'][:-1] ==
                                   groups[k]['twin']['prefix_actions'] and bool(groups[k]['mfail']['prefix_actions'])
                                   for k in keep)
    counts['goal_mention_mismatches'] = sum(groups[k]['mfail']['goal_mentions'] !=
                                            groups[k]['twin']['goal_mentions'] for k in keep)
    smoke_ids = {x['id'] for x in items if x['pair_id'] in smoke_keys}
    ids = [groups[k][role]['id'] for role in ('mfail', 'twin') for k in keep]
    return by_id, smoke_ids, ids, games, counts


def gates(src):
    comp = src['competence_on_primary_population']
    eligible = {m for m in MODELS if all(comp[e][m]['yn']['pass'] and
                comp[e][m]['completeness']['complete'] for e in ENVS.values())}
    primary, below = src['primary_set_across_environments'], src['c2_set_below_ceiling_in_both']
    require(eligible == set(primary['yn']) == set(below['yn']) == QUALIFIED and
            not primary['full'] and not below['full'], 'frozen gate mismatch')
    return {m: {'status': 'qualified' if m in eligible else FAILED,
                'below_ceiling_in_both_set': m in below['yn'],
                'competence': {env: {k: comp[e][m][k] for k in ('yn', 'completeness')}
                               for env, e in ENVS.items()}} for m in MODELS}


def checked_inputs(root, repo):
    manifest = root / MANIFEST
    require(sha(manifest) == MANIFEST_SHA, 'unexpected immutable source manifest')
    expected = [s.split(maxsplit=1) for s in manifest.read_text().splitlines() if s.strip()]
    paths = ['X2/analysis/metrics.json']
    for env in ENVS:
        paths.append(f'X2/items/items_x2_{env}.jsonl')
        paths.extend(f'X2/{env}/{phase}/chat/{model}/{file}'
                     for phase in ('smoke', 'runs') for model in MODELS
                     for file in ('scores.jsonl', 'run_meta.json'))
    inputs = {MANIFEST: MANIFEST_SHA}
    for p in paths:
        matches = {v for v, name in expected if name.lstrip('*') == p or name.endswith('/' + p)}
        inputs[p] = sha(root / p)
        require(matches == {inputs[p]}, ('source digest', p))
    changed = subprocess.check_output(['git', 'diff', '--name-only', *COMMITS, '--', 'wf/'],
                                      cwd=repo, text=True)
    require(not changed.strip(), ('prompt/scoring code differs', changed))
    return inputs


def checked_rows(rows, by_id, allowed, model, revision):
    found, residual = {}, 0.
    for r in rows:
        item, cond = key = (r['transition_id'], r['condition'])
        require(key not in found and item in allowed and cond in CONDITIONS, ('score key', key))
        require(r['model'] == model and r['model_revision'] == revision, ('revision', key))
        for field in ('item_hash', 'pair_id', 'game_id', 'item_set', 'env'):
            require(r[field] == by_id[item][field], (field, key))
        require(all(math.isfinite(r[f]) for f in ('L', 'logp_plus', 'logp_minus')), ('nonfinite', key))
        residual = max(residual, abs(r['L'] - (r['logp_plus'] - r['logp_minus'])))
        found[key] = r['L']
    require(len(found) == len(allowed)*len(CONDITIONS) and residual < 1e-9,
            ('coverage or arithmetic', len(found), len(allowed), residual))
    return found, {'n_rows': len(found), 'max_L_arithmetic_residual': residual}


def vectors(rows, ids):
    return {a: np.array([rows[i, 'yn_' + a] for i in ids], float) for a in ARMS}


def repeats(full, smoke, ids, by_id):
    a, b = vectors(full, ids), vectors(smoke, ids)

    def summary(diff):
        v = abs(diff)
        return {'n': len(v), 'median_abs': np.median(v), 'p95_abs': np.quantile(v, .95),
                'max_abs': np.max(v), 'above_floor': {str(e): int(sum(v > e)) for e in (.01, .1, .5)}}

    x, z = [np.concatenate([block[k] for k in ARMS]) for block in (a, b)]
    return {'pairs': len({by_id[i]['pair_id'] for i in ids}),
            'games': len({by_id[i]['game_id'] for i in ids}), 'score': summary(z-x),
            'decision_disagreements': {str(t): int(sum((x > t) != (z > t))) for t in THRESHOLDS},
            'shift': {arm+'-'+base: summary((b[arm]-b[base])-(a[arm]-a[base]))
                      for arm, base in [('aligned','absent'), ('swapped','absent'), ('aligned','swapped')]}}


def load_model(root, env, model, pop, item_sha):
    by_id, smoke_ids, ids, _, counts = pop
    paths = [root/'X2'/env/phase/'chat'/model for phase in ('smoke','runs')]
    a, z = [json.loads((path/'run_meta.json').read_text()) for path in paths]
    fields = ('workstream','model','spec','revision','items_sha256','fewshot_sha256','gpu',
              'synthetic','python','seed','env','envs','format','clean')
    require(all(a[f] == z[f] for f in fields) and z['clean'] and not z['synthetic'] and
            z['items_sha256'] == item_sha and z['workstream'] == 'X2' and z['model'] == model
            and z['envs'] == [ENV_NAMES[env]] and z['format'] == 'F1' and z['gpu'] == 'NVIDIA L40S'
            and (a['commit'], z['commit']) == COMMITS and (a['limit'], z['limit']) == (10, 0)
            and (a['n_items'], z['n_items']) == (len(smoke_ids), len(by_id)), ('provenance', env, model))
    (smoke, sc), (full, fc) = [checked_rows(read(path/'scores.jsonl'), by_id, allowed, model, z['revision'])
                              for path, allowed in zip(paths, (smoke_ids, by_id))]
    overlap = [i for i in ids if i in smoke_ids]
    repeat = repeats(full, smoke, overlap, by_id)
    require((repeat['pairs'], repeat['games'], repeat['score']['n']) ==
            (counts['smoke_pairs'], counts['smoke_games'], 6*counts['smoke_pairs']), 'smoke join')
    return vectors(full, ids), {'smoke': sc, 'full': fc, 'provenance': {f: z[f] for f in fields}}, repeat


def frame(games, rng):
    clusters, gi = np.unique(games, return_inverse=True)
    n = len(clusters)
    counts = rng.multinomial(n, np.full(n, 1/n), size=DRAWS)
    wp = np.vstack((np.ones(n, int), counts))[:, gi]
    return np.repeat([0,1], len(games)), np.tile(wp, (1,2))


def bridge(scores, y, old):
    w = np.ones((1, len(y)), int)
    ac = {k: auc(y, v, w)[0] for k, v in scores.items()}
    d = scores['aligned'] - scores['swapped']
    values = dict(nats_fail=d[y==0].mean(), nats_twin=d[y==1].mean(),
                  dAUC=ac['aligned']-ac['swapped'], auc_neutral=ac['absent'],
                  auc_aligned=ac['aligned'], auc_swapped=ac['swapped'])
    values.update(diff_nats=values['nats_fail']-values['nats_twin'],
                  pair_margin_change_nats=values['nats_twin']-values['nats_fail'],
                  flip_rate_fail=np.mean((scores['aligned'][y==0]>0) != (scores['swapped'][y==0]>0)))
    residual = {k: abs(v-old[k]['est']) for k,v in values.items()}
    require(old['n_pairs'] == len(y)//2 and all(r <= 1e-12 for r in residual.values()), ('bridge', residual))
    return {'n_pairs': old['n_pairs'], 'recomputed': values, 'max_abs_residual': max(residual.values()), 'original_readings': old['readings']}


def reference(neutral):
    scales = dict(sd=np.std(neutral), iqr=np.subtract(*np.percentile(neutral,[75,25]))/1.349,
                  mad=1.4826*np.median(abs(neutral-np.median(neutral))))
    require(all(v > 0 for v in scales.values()), 'undefined neutral scale')
    return scales


def cell(s0, s1, y, w, scales, games):
    d, n = s1 - s0, len(y)//2
    out = {'shifts': {}, 'thresholds': {}}
    for label, mask in [('pooled',np.ones(len(y),bool)), ('failure',y==0), ('success',y==1)]:
        v, ww = d[mask], w[:,mask]
        ss = shifts(v,ww)
        block = {k: estimate(a) for k,a in ss.items()}
        block.update(n=len(v), games=games, quantiles={str(q): np.quantile(v,q) for q in (.05,.5,.95)},
                     normalized={name: {k: estimate(ss[k]/scale) for k in ('B','I')}
                                 for name,scale in scales.items()})
        block['exceedance'] = {str(h): {'positive': np.mean(v>h), 'negative': np.mean(v < -h)}
                               for h in (math.log(2),1.)}
        block['deadband_sensitivity'] = {str(e): {'I_epsilon': np.maximum(abs(v)-e,0).mean(),
                                                  'positive': np.mean(v>e), 'negative': np.mean(v < -e)}
                                         for e in (.01,.1,.5)}
        out['shifts'][label] = block
    df, ds = wmean(d[:n], w[:,:n]), wmean(d[n:], w[:,n:])
    ac0, ac1 = auc(y,s0,w), auc(y,s1,w)
    c0, c1 = [wmean((s[n:]>s[:n]) + .5*(s[n:]==s[:n]), w[:,:n]) for s in (s0,s1)]
    decomp = dict(delta_success=ds, delta_failure=df, G=(ds+df)/2, D=ds-df,
                  auc0=ac0, auc1=ac1, auc_change=ac1-ac0, pair_concordance0=c0,
                  pair_concordance1=c1, pair_concordance_change=c1-c0)
    out['outcome_decomposition'] = {k: estimate(v) for k,v in decomp.items()}
    for t in THRESHOLDS:
        dec, ties = decisions(s0,s1,y,t,w)
        out['thresholds'][str(t)] = {**{k: estimate(v) for k,v in dec.items()}, 'counts': ties}
    return out


def report(result):
    lines = ['# X2 | Task-line changes in two archived environments', '',
             'This exploratory follow-up was selected after the X1 analysis. Each matched pair contains '
             'a mention-matched failure and its successful counterpart. Histories can differ in position, '
             'recency and preconditions. These comparisons cannot isolate outcome polarity.', '',
             'The yes/no score is the log probability of Yes minus that of No, in nats. Each row compares '
             'a task naming the target object (aligned) or another object (swapped) with the neutral '
             'exploration instruction. Neutral also differs in specificity. Scores lack probability calibration. '
             'Raw units need not mean the same thing across environments or models.', '',
             'TextWorld asks the agent to explore the house and ALFWorld asks it to explore the room. '
             'Examples and question wording also differ. The runs record a TextWorld few-shot digest '
             'for both environments while ALFWorld uses its family prompt. The generators share an engine '
             'family and policy class. Only agreement informs generality, and differences cannot be '
             'attributed to environment alone.', '',
             'Only Qwen and OLMo passed the frozen shared yes/no gate. No full-response model qualified. '
             'All intervals below are pointwise 95% percentile intervals from 2,000 whole-world or whole-game '
             'draws shared across lines and models within an environment. The source verdicts stand.', '']
    def number(v):
        return 'undefined' if v is None else f'{v:.3f}'

    def interval(block):
        ci = block['ci95']
        return number(block['estimate']) + (f' [{number(ci[0])}, {number(ci[1])}]' if ci else ' [unavailable]')

    def row(*fields):
        lines.append('| ' + ' | '.join(map(str, fields)) + ' |')

    def table(*fields):
        lines.append('')
        row(*fields)
        row(*(['---']*len(fields)))

    lines.extend(['## Population and original gate', ''])
    for env in ENVS:
        c = result['counts'][env]
        lines.append(f"{LABEL[env]} retained {c['pairs']} of {c['all_triples']} triples across {c['games']} "
                     f"{'worlds' if env=='textworld' else 'games'}. " +
                     (f"The {c['unpaired_excluded']} unpaired completing failures were excluded."
                      if env=='textworld' else
                      f"The one-object put-form filter excluded {c['triples_filtered_out']} triples.") + '  ')
        lines.append(f"In {c['prefix_matches']} pairs the recorded failure action prefix appends one move "
                     f"to its twin’s prefix. Goal mention counts differ in {c['goal_mention_mismatches']} pairs.  ")
    table('Model', 'TextWorld neutral AUC', 'Local gate', 'ALFWorld neutral AUC', 'Local gate', 'Shared status')
    for m, g in result['gates'].items():
        info = []
        for env in ENVS:
            block = g['competence'][env]
            info.extend([number(block['yn']['auc_neutral']),
                         'pass' if block['yn']['pass'] and block['completeness']['complete'] else 'fail'])
        row(m,*info,g['status'])
    lines.extend(['', 'Signed movement averages the score changes. Absolute movement ignores their signs. '
                  'Cancellation is the absolute movement left after subtracting the magnitude of signed movement. '
                  'Separation change subtracts the failure shift from the success shift. AUC compares all '
                  'successes with all failures. Matched concordance uses only each success and its paired failure. '
                  'Both give half credit for ties. The archived standardized D reverses the sign of the new separation change and uses a different scale.', '',
                  'At zero, a positive score predicts success and an exact tie predicts failure. Corruptions '
                  'turn correct decisions into errors and corrections do the reverse. Counts use all retained '
                  'items. Net error is the change in the fraction wrong. Decision changes describe predictions '
                  'and do not establish downstream harm.'])
    for status in ('qualified', FAILED):
        lines.extend(['', '## ' + ('Qualified models' if status=='qualified' else 'Diagnostics only | '+FAILED), ''])
        subset = [c for c in result['cells'].values() if c['status'] == status]
        table('Environment','Model','Line','Signed movement','Absolute movement','Cancellation','Failure shift','Success shift','Separation change')
        for c in subset:
            p, d = c['shifts']['pooled'], c['outcome_decomposition']
            row(LABEL[c['environment']],c['model'],c['intervention'],*(interval(p[k]) for k in ('B','I','K')),
                *(number(d[k]['estimate']) for k in ('delta_failure','delta_success','D')))
        table('Environment','Model','Line','Neutral AUC','AUC change','Matched change','Items','Corrupted','Corrected','Net error')
        for c in subset:
            d, t = c['outcome_decomposition'], c['thresholds']['0.0']
            counts = t['counts']['outcome_counts'].values()
            h, q = [sum(v[k+'_strict'] + v[k+'_ties'] for v in counts) for k in ('H','Q')]
            row(LABEL[c['environment']],c['model'],c['intervention'],number(d['auc0']['estimate']),
                interval(d['auc_change']),interval(d['pair_concordance_change']),c['shifts']['pooled']['n'],
                h,q,interval(t['error_change']))
    lines.extend(['', '## Repeat and source checks', '',
                  'Only retained yes/no scores enter the smoke-to-full comparison. Each shift uses the '
                  'same items in both runs. Provenance checks cover item hashes, revision, software, GPU '
                  'class and unchanged scoring code. Prompt equivalence is inferred from code and metadata. No rendered prompt hash was stored. This small '
                  'overlap gives no precision bound elsewhere. The historical residual is the largest '
                  'absolute discrepancy across the nine checks against the archived aligned versus swapped analysis.'])
    table('Environment','Model','Pairs','Clusters','Scores','Largest score discrepancy','Shifts per contrast',
          'Largest shift discrepancy','Disagreements at zero','Historical residual')
    for key, r in result['repeats'].items():
        env, m = key.split('/')
        row(LABEL[env], m, r['pairs'], r['games'], r['score']['n'], f"{r['score']['max_abs']:.4g}",
            r['shift']['aligned-absent']['n'], f"{max(x['max_abs'] for x in r['shift'].values()):.4g}",
            r['decision_disagreements']['0.0'], f"{result['source_reproduction'][key]['max_abs_residual']:.4g}")
    lines.extend(['', 'See `x2_metrics.json` for class-level movement, fixed neutral scales, quantiles, '
                  'exceedances, assumed deadbands, decision rates at seven thresholds, exact ties, '
                  'strict crossings, endpoint sensitivity, repeat distributions and the original gate records. '
                  'The source hashes are in `x2_sources.sha256`.', ''])
    return '\n'.join(lines)


def run(archive, out, repo):
    require(__debug__, 'reviewed helper assertions require normal Python mode')
    root = Path(archive)/'research_2026-12'
    inputs = checked_inputs(root, repo)
    src = json.loads((root/'X2/analysis/metrics.json').read_text())
    populations = {e: population(read(root/f'X2/items/items_x2_{e}.jsonl'),e) for e in ENVS}
    result = {'metadata': {'seed': SEED, 'bootstrap': DRAWS, 'cluster_order': list(ENVS),
              'status': 'exploratory after X1, pointwise intervals, frozen judgments unchanged',
              'reference': 'neutral exploration (yn_absent)', 'score': 'yes minus no log probability in nats',
              'pair_order': 'sorted pair_id, all mfail then all twin', 'readout': 'yn',
              'scales': 'fixed neutral population SD, IQR divided by 1.349, MAD multiplied by 1.4826',
              'threshold_rule': 'success iff score strictly greater than threshold',
              'failure_error': 'FPR', 'success_error': 'FNR', 'A': 'FPR minus FNR', 'BA': 'balanced accuracy',
              'C': 'signed movement divided by absolute movement, null at zero absolute movement',
              'smoke_full_commits': COMMITS, 'wf_diff_empty': True, 'rendered_prompt_hash': None,
              'source_digest_root': 'research_2026-12', 'numpy': np.__version__},
              'gates': gates(src), 'original_outcomes': src['outcomes'],
              'counts': {}, 'source_checks': {}, 'repeats': {}, 'cells': {},
              'reference_scales': {}, 'source_reproduction': {}}
    rng = np.random.default_rng(SEED)
    for env, source_name in ENVS.items():
        pop = populations[env]
        counts = result['counts'][env] = pop[-1]
        y, w = frame(pop[3],rng)
        item_sha = inputs[f'X2/items/items_x2_{env}.jsonl']
        require(item_sha == src['inputs']['tw_items_sha256' if env=='textworld' else 'alf_items_sha256'],
                ('historical items',env))
        for model in MODELS:
            key = env+'/'+model
            scores, checks, repeat = load_model(root,env,model,pop,item_sha)
            result['source_checks'][key], result['repeats'][key] = checks, repeat
            old = src['per_environment_reading'][source_name]['chat'][model]['cells']['vs_mention_matched_failure']['yn']
            result['source_reproduction'][key] = bridge(scores,y,old)
            scales = result['reference_scales'][key] = reference(scores['absent'])
            for arm in ('aligned','swapped'):
                c = cell(scores['absent'],scores[arm],y,w,scales,counts['games'])
                c.update(environment=env,model=model,readout='yn',intervention=arm,baseline='absent',
                         status=result['gates'][model]['status'],scales=scales)
                result['cells'][key+'/'+arm+'-absent'] = c
    result = clean(result)
    rendered = report(result)
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    (out/'x2_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'x2_sources.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in sorted(inputs.items())))
    (out/'X2_RESULTS.md').write_text(rendered)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.archive, args.out, args.repo)
