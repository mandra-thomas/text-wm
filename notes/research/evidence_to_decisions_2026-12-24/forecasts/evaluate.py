"""Evaluator-only join, family-weighted scores, calibration and development planning."""
from collections import defaultdict
import numpy as np
from scipy.stats import binom, norm, t
from wf.evidence_processing.stimuli import oracle, PRIORS
from .inventory import software
from .transfer import RHOS, METHODS, BASES, MAIN, check, choice, digest, number, schema, sha


def observations(lock, target, outcomes, prediction_sha, named_sha):
    check(digest(lock) == prediction_sha and digest(target) == lock['neutral_sha256'] and
          digest(outcomes) == named_sha and digest(lock['coverage']) == lock['support_sha256'],
          'forecast, support or scoring release changed')
    check(lock['code_sha256'] == digest(software()) and sha(lock['inventory_sha256']),
          'software or inventory seal changed')
    if lock['split'] == 'joint-evaluation':
        check(lock['policy'] and lock['policy']['comparator'] in BASES and
              lock['policy']['fit_sha256'] == lock['fit_sha256'], 'evaluation selection lock')
    schema(outcomes, 'prediction_sha256 model path_sha256 split rows')
    check(outcomes['prediction_sha256'] == prediction_sha and
          outcomes['model'] == target['model'] == lock['model'] and
          outcomes['path_sha256'] == target['path_sha256'] and
          outcomes['split'] == target['split'] == lock['split'], 'identity mismatch')
    visible = {r['pair_id']: r for r in target['rows']}
    truth = {}
    for r in outcomes['rows']:
        schema(r, 'pair_id goal named prompt_sha256')
        key = (r['pair_id'], r['goal'])
        check(key not in truth and type(key[1]) is int and key[1] in (0, 1)
              and len(r['named']) == 2 and all(number(z) for z in r['named'])
              and len(r['prompt_sha256']) == 4 and all(sha(z) for z in r['prompt_sha256']),
              'invalid objective score')
        check(key[0] in lock['goal_prompt_sha256'] and
              r['prompt_sha256'] == lock['goal_prompt_sha256'][key[0]][key[1]], 'named prompt mismatch')
        truth[key] = r['named']
    check(set(truth) == {(k, g) for k in visible for g in (0, 1)}, 'incomplete named inventory')
    rows = []
    for pred in lock['rows']:
        pid, g = pred['pair_id'], pred['goal']
        v = visible[pid]
        named = truth.pop((pid, g))
        n = np.array(pred['neutral'])
        q = choice(np.array([named[0] - named[1]]))[0]
        a, b = (oracle(PRIORS[p+2], [k])['posterior'] for p, k in zip(v['prior'], v['k']))
        best = float(a > b)
        tied = a == b
        correct = (n == best).astype(float)
        harm = correct * (q != best)
        rescue = (1-correct) * (q == best)
        gap = abs(a-b)
        score = dict(pair_id=pid, release_split=lock['split'], family=v['family'], template=v['template'], goal=g, equal=tied,
                     evidence_gap=v['k'][0] - v['k'][1], neutral_margin=v['neutral'][0]-v['neutral'][1],
                     cell=(v['template'], v['order'], v['naming'], *v['prior'], *v['k'], g),
                     gap=gap, switch=abs(n-q).mean(), tie_N=float(n[0] != n[1]),
                     tie_named=float(q[0] != q[1]), predictions={})
        if not tied:
            score.update(correct_coin=correct, harm_coin=harm, neutral_correct=correct.mean(), harm=harm.mean(), rescue=rescue.mean(),
                         regret_N=gap*(1-correct.mean()), regret_named=gap*(q != best).mean(),
                         delta_regret=gap*(harm.mean()-rescue.mean()))
        for name, prob in pred['probabilities'].items():
            f = np.asarray(prob)
            if '_rho' in name:
                if not tied:
                    score['predictions'][name] = dict(harm_brier=float(np.mean(correct*(f-q)**2)))
                continue
            z = dict(choice_brier=((f-q)**2).mean(), choice_A=f.mean(), observed_A=q.mean(),
                     switch=abs(f-n).mean(), switch_brier=((abs(f-n)-abs(q-n))**2).mean())
            if not tied:
                hp = correct * abs(f-best)
                bp = (1-correct) * (1-abs(f-best))
                z.update(harm_brier=((hp-harm)**2).mean(), harm=hp.mean(), rescue=bp.mean(),
                         delta_regret=gap*(hp-bp).mean())
                z['harm_coin'] = hp
            score['predictions'][name] = z
        rows.append(score)
    check(not truth, 'incomplete predictions')
    return rows


def weights(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        groups[r['family']][r['cell']].append(i)
    w = np.zeros(len(rows))
    for cells in groups.values():
        for ix in cells.values():
            w[ix] = 1 / (len(groups) * len(cells) * len(ix))
    return w, groups


def compare(rows, methods, equal=False):
    if not rows:
        return {'status': 'not assessable', 'n': 0}
    w, groups = weights(rows)
    def avg(values):
        return float(np.dot(w, np.asarray(values)))
    base = ['switch', 'tie_N', 'tie_named']
    if not equal:
        base += ['neutral_correct', 'harm', 'rescue', 'regret_N', 'regret_named', 'delta_regret']
    obs = {k: avg([r[k] for r in rows]) for k in base}
    if not equal:
        right = obs['neutral_correct']
        obs['harm_given_correct'] = obs['harm']/right if right > 1e-12 else None
        obs['rescue_given_wrong'] = obs['rescue']/(1-right) if right < 1-1e-12 else None
        for name in ('neutral_correct','harm','rescue'):
            obs['families_with_'+name] = len({r['family'] for r in rows if r[name] > 0})
    res = dict(n=len(rows), families=len(groups), observed=obs, methods={})
    for name in methods:
        z = [r['predictions'][name] for r in rows]
        stats = {k: avg([r[k] for r in z]) for k in z[0] if k != 'harm_coin'}
        if not equal:
            forecast = np.asarray([r['harm'] for r in z])
            actual = np.asarray([r['harm'] for r in rows])
            stats['conditional_harm_brier'] = stats['harm_brier']/right if right > 1e-12 else None
            stats['conditional_calibration_by_coin'] = []
            probs = np.array([r['harm_coin'] for r in z])
            actual_coin = np.array([r['harm_coin'] for r in rows])
            good = np.array([r['correct_coin'] for r in rows])
            weights_coin = w[:, None]*good*.5
            opportunities = np.minimum(4, (probs*5).astype(int))
            for b in np.unique(opportunities[good > 0]):
                ww = weights_coin * (opportunities == b)
                stats['conditional_calibration_by_coin'].append(dict(
                    bin=int(b), weight=ww.sum()/right,
                    families=len({r['family'] for r,a in zip(rows,ww) if a.sum() > 0}),
                    predicted=(ww*probs).sum()/ww.sum(), observed=(ww*actual_coin).sum()/ww.sum()))
            stats['calibration'] = []
            bins = np.minimum(4, (forecast * 5).astype(int))
            for b in np.unique(bins):
                idx = bins == b
                stats['calibration'].append(dict(bin=int(b), n=int(idx.sum()),
                    families=len({r['family'] for r, keep in zip(rows, idx) if keep}),
                    weight=w[idx].sum(), predicted=np.average(forecast[idx], weights=w[idx]),
                    observed=np.average(actual[idx], weights=w[idx])))
            dif = np.asarray([r['harm_brier']-s['predictions'][MAIN]['harm_brier']
                              for r, s in zip(z, rows)])
            paired = np.array([np.mean([dif[ix].mean() for ix in cells.values()])
                               for cells in groups.values()])
            stats['role_gain'] = paired.mean()
            stats['fixed_fit_interval'] = None
            if len(paired) > 1 and paired.std() > 1e-14:
                hw = t.ppf(.975, len(paired)-1) * paired.std(ddof=1) / np.sqrt(len(paired))
                stats['fixed_fit_interval'] = [paired.mean()-hw, paired.mean()+hw]
        res['methods'][name] = stats
    return res


def dependence(rows, candidates):
    if not rows:
        return {}
    w, groups = weights(rows)
    result = {}
    for rho in RHOS:
        def get(method):
            key = method if rho == 0 or method not in METHODS else f'{method}_rho{rho:+}'
            return np.array([r['predictions'][key]['harm_brier'] for r in rows])
        loss = get(MAIN)
        comparison = {}
        for name in candidates:
            other = get(name)
            comparison[name] = dict(harm_brier=float(w @ other), role_gain=float(w @ (other-loss)))
        result[str(rho)] = comparison
    return result


def report(rows):
    unique = [r for r in rows if not r['equal']]
    eq = [r for r in rows if r['equal']]
    full = list(BASES[:-1]) + [MAIN, 'shuffled']
    full = [k for k in full if all(k in r['predictions'] for r in rows)]
    matched = [r for r in unique if 'nonlinear' in r['predictions']]
    missing = [r['neutral_margin'] for r in unique if 'nonlinear' not in r['predictions']]
    result = dict(full=compare(unique, full), matched=compare(matched, full+['nonlinear']),
                  equal_truth_only=compare(eq, full, True), excluded=len(missing),
                  excluded_neutral_margin_range=[min(missing), max(missing)] if missing else None,
                  by_goal_evidence=[], by_neutral_boundary=[], by_template={})
    result['full']['dependence'] = dependence(unique, full)
    result['matched']['dependence'] = dependence(matched, full+['nonlinear'])
    if unique:
        for g, gap in sorted({(r['goal'], r['evidence_gap']) for r in unique}):
            subset = [r for r in unique if r['goal'] == g and r['evidence_gap'] == gap]
            b = compare(subset, [MAIN])
            ok = [r for r in subset if 'nonlinear' in r['predictions']]
            result['by_goal_evidence'].append(dict(goal=g, gap=gap, n=b['n'], families=b['families'],
                supported_n=len(ok), supported_families=len({r['family'] for r in ok}),
                predicted_switch=b['methods'][MAIN]['switch'], observed_switch=b['observed']['switch'],
                predicted_harm=b['methods'][MAIN]['harm'], observed_harm=b['observed']['harm']))
        for a, b in zip([0, .25, .5, 1, 2], [.25, .5, 1, 2, np.inf]):
            subset = [r for r in unique if a <= abs(r['neutral_margin']) < b]
            if subset:
                result['by_neutral_boundary'].append(dict(min_abs_margin=a, scores=compare(subset, [MAIN, 'bias'])))
        for template in sorted({r['template'] for r in unique}):
            subset = [r for r in unique if r['template'] == template]
            result['by_template'][template] = compare(subset, [MAIN, 'bias'])
    return result


def planning(rows, split, gain=None, event_min=None, power=.9, alpha=.05, max_n=10000):
    """Development-only inputs. Any design still requires external review and a new lock."""
    check(split in ('joint-development', 'programmed') and all(r['release_split']==split for r in rows), 'never select on evaluation')
    matched = [r for r in rows if not r['equal'] and all(k in r['predictions'] for k in BASES)]
    if not matched:
        return dict(status='not assessable', reason='no complete comparison support')
    analysis = compare(matched, BASES)
    winner = min(BASES, key=lambda m: analysis['methods'][m]['harm_brier'])
    _, groups = weights(matched)
    diffs, events = [], []
    for cells in groups.values():
        diffs.append(np.mean([np.mean([matched[i]['predictions'][winner]['harm_brier']
            - matched[i]['predictions'][MAIN]['harm_brier'] for i in ix]) for ix in cells.values()]))
        events.append(any(matched[i]['harm'] > 0 for ix in cells.values() for i in ix))
    result = dict(status='planning only', comparator=winner, n=len(groups),
                  event_families=int(sum(events)), event_rate=np.mean(events),
                  paired_sd=np.std(diffs, ddof=1) if len(groups) > 1 else None, suggested_n=None)
    if gain is None or event_min is None:
        result['reason'] = 'meaningful gain and minimum independent event families unset'
        return result
    check(number(gain) and 0 < gain < 1 and type(event_min) is int and event_min > 0
          and .5 < power < 1 and 0 < alpha < .5, 'invalid planning inputs')
    if not (0 < sum(events) < len(events) and result['paired_sd'] > 1e-14):
        result['reason'] = 'degenerate pilot event rate or variance'
        return result
    n_loss = int(np.ceil(((norm.ppf(1-alpha/2)+norm.ppf(power))*result['paired_sd']/gain)**2))
    eligible = np.arange(max(n_loss, 24, event_min), max_n+1)
    ok = eligible[binom.sf(event_min-1, eligible, result['event_rate']) >= power]
    result.update(gain=gain, event_min=event_min, power=power, alpha=alpha,
                  suggested_n=int(ok[0]) if len(ok) else None)
    return result


def join(lock, target, outcomes, prediction_sha, named_sha):
    rows = observations(lock, target, outcomes, prediction_sha, named_sha)
    result = dict(prediction_sha256=prediction_sha, named_sha256=named_sha,
                  model=lock['model'], split=lock['split'], metrics=report(rows))
    if lock['split'] in ('programmed', 'joint-development'):
        result['planning'] = planning(rows, lock['split'])
    if lock['split'] == 'joint-evaluation':
        result['preselected_policy'] = lock['policy']
    return result


def export_named(specs, scores, target, prediction_sha):
    """Evaluator only. Align sealed A/B score files to the generator and orient once."""
    from .inputs import project
    from .inventory import QUESTIONS
    schema(scores, 'A B')
    rows = []
    for g, goal in enumerate(('A', 'B')):
        grouped = defaultdict(dict)
        for r in project(specs, scores[goal], goal):
            check(r['polarity'] == (1 if r['question'] == 'success' else -1), 'wrong polarity')
            grouped[r['pair_id']][r['action'], r['question']] = r
        for uid, z in grouped.items():
            check(set(z) == set(QUESTIONS), 'incomplete named questions')
            val = [float(np.mean([z[a,q]['polarity']*z[a,q]['yes_log_odds']
                                  for q in ('success','failure')])) for a in ('A','B')]
            rows.append(dict(pair_id=uid, goal=g, named=val, prompt_sha256=[z[k]['prompt_sha256'] for k in QUESTIONS]))
    return dict(prediction_sha256=prediction_sha, split=target['split'], model=target['model'],
                path_sha256=target['path_sha256'], rows=rows)
