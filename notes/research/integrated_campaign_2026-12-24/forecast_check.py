"""Programmed support audit and component-fit check. No model records are consumed."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

SOURCE = '035f0c61c0f1c44e0ec62d7ce821ae1affd8898a9885bb484fdb746db387b281'
COMMIT = '217ac6eb306670eb0e5d4e8e489c64217c906ca2'
SOURCE_PATH = 'notes/research/stamp_cost_check_2026-12-24/planted/metrics.json'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def mean(values):
    values = list(values)
    require(len(values) > 0, 'undefined conditional component')
    return F(sum(values), len(values))


def old_grid(doc):
    """Reconstruct original rank rows and anchor them to every saved histogram."""
    total = Counter()
    by_policy = defaultdict(Counter)
    for world in doc['worlds'].values():
        for rule, cases in world['effects'].items():
            policy, delay = rule.split('/delay')
            for case, original in cases.items():
                hist = Counter()
                delayed_hist = Counter()
                for row in doc['policies'][policy][case]:
                    a, b = row['reference'], row['perturbed']
                    switch = a['chosen'] != b['chosen']
                    def price(r, wait):
                        key = 'delayed_cost' if wait and r['rejection'] else 'cost'
                        return world['prices'][r['chosen']][key]
                    delta = price(b, False) - price(a, False)
                    delayed = price(b, int(delay)) - price(a, int(delay))
                    require(switch or delta == 0, 'physical charge without switch')
                    hist[str(delta)] += 1
                    delayed_hist[str(delayed)] += 1
                    counts = dict(rows=1, switches=int(switch), switched_ties=int(switch and not delta),
                                  worse=int(delta > 0), better=int(delta < 0),
                                  same_action_delay_change=int(not switch and delayed != 0),
                                  sum_delay_change_without_switch=delayed if not switch else 0,
                                  realized_wait_differs_from_nominal=int(
                                      delayed-delta != int(delay)*(int(b['rejection'])-int(a['rejection']))))
                    total.update(counts)
                    by_policy[rule].update(counts)
                require(dict(hist) == original['physical']['counts'], 'physical histogram drift')
                require(dict(delayed_hist) == original['with_delay']['counts'], 'delay histogram drift')
    require(total['rows'] == doc['n_matched_rank_pairs'], 'grid size')
    return dict(total=total, by_policy=dict(by_policy))


def fit(rows):
    """Fit independent empirical intercepts within each feature cell on its risk set."""
    all_d = [d for _, d in rows]
    ds = [d for switched, d in rows if switched]
    changed = [d for d in ds if d]
    pos = [d for d in changed if d > 0]
    neg = [-d for d in changed if d < 0]
    require(all(s or not d for s, d in rows), 'inconsistent physical label')
    require(len(ds) > len(changed), 'no ties on switched risk set')
    ps, pt, ph = F(len(ds),len(rows)), F(len(changed),len(ds)), F(len(pos),len(changed))
    mp, mn = mean(pos), mean(neg)
    predicted = ps*pt*(ph*mp-(1-ph)*mn)
    direct = mean(all_d)
    require(direct == predicted, 'joint probability identity')
    return dict(n=len(rows), switched=len(ds), changed=len(changed), harmed=len(pos), helped=len(neg),
                p_switch=ps, p_change_given_switch=pt, p_harm_given_change=ph,
                magnitude_harm=mp, magnitude_help=mn, signed=predicted, direct=direct,
                positive_support=sorted(set(pos)), negative_support=sorted(set(neg)))


def scores(preds, y):
    d = [p-t for p,t in zip(preds, y, strict=True)]
    return dict(n=len(d), mse=mean(e*e for e in d), mae=mean(abs(e) for e in d),
                predicted_mean=mean(preds), observed_mean=mean(y))


def component_eval(params, rows):
    def calc(key, y):
        return scores([params[key]] * len(y), y)
    return dict(switch=calc('p_switch', [int(s) for s,_ in rows]),
                change_given_switch=calc('p_change_given_switch', [int(d!=0) for s,d in rows if s]),
                harm_given_change=calc('p_harm_given_change', [int(d>0) for _,d in rows if d]),
                magnitude_harm=calc('magnitude_harm', [d for _,d in rows if d>0]),
                magnitude_help=calc('magnitude_help', [-d for _,d in rows if d<0]))


def crossed(doc):
    """New arithmetic fixture only. Every ranked slot wins under each context equally often."""
    order = doc['candidate_order']
    require(order == ['prerequisite', 'unrelated', 'premature', 'decoy'], 'candidate order')
    splits = {'fit':defaultdict(list), 'check':defaultdict(list)}
    structural, structure_half, y, cells, slots = [], [], [], [], []
    by_slot = defaultdict(list)
    for world_id, w in sorted(doc['worlds'].items()):
        split = {'2':'fit','4':'check'}[world_id.split('/')[0]]
        costs = [w['prices'][k]['regret'] for k in order]
        for a in range(4):
            # With one-hot score vectors and argmax, a is the reference winner.
            cell = 'first_half' if a<2 else 'second_half'
            # This privileged comparator receives exact prices and integrates the target law.
            oracle = mean(costs)-costs[a]
            for b in range(4):
                d = costs[b]-costs[a]
                splits[split][cell].append((a!=b, d))
                if split=='fit':
                    by_slot[a].append(d)
                else:
                    structural.append(oracle)
                    slots.append(a)
                    structure_half.append(mean(costs)-mean(costs[:2] if a<2 else costs[2:]))
                    y.append(d)
                    cells.append(cell)
    fits = {k:fit(v) for k,v in splits['fit'].items()}
    evaluation = {k:component_eval(fits[k],v) for k,v in splits['check'].items()}
    require(len(y)==384 and sum(len(v) for v in splits['fit'].values())==384, 'fixture coverage')
    forecasts = dict(factorized=[fits[k]['signed'] for k in cells],
                     direct=[fits[k]['direct'] for k in cells], zero=[0]*len(y),
                     training_mean=[mean(d for v in splits['fit'].values() for _,d in v)]*len(y),
                     direct_slot=[mean(by_slot[a]) for a in slots],
                     privileged_structure_half=structure_half, privileged_structure=structural)
    require(forecasts['direct']==forecasts['factorized'], 'fit mismatch')
    results = {}
    for name, p in forecasts.items():
        # Choose the new context only on predicted improvement. Ties retain reference.
        decision_excess = [int(f<0)*d-min(0,d) for f,d in zip(p,y,strict=True)]
        results[name] = dict(**scores(p,y), regret_vs_better_realized_action=mean(decision_excess))
    return dict(fit_by_reference_half=fits, check_by_reference_half=evaluation,
                all_check_menus=results, check_risk_sets={k:fit(v) for k,v in splits['check'].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stamp_checkout',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    raw = (args.stamp_checkout/SOURCE_PATH).read_bytes()
    require(sha256(raw).hexdigest()==SOURCE, 'source digest')
    doc = json.loads(raw)
    require(doc['synthetic'] is True and len(doc['worlds'])==48, 'programmed records only')
    out = dict(synthetic=True, source_commit=COMMIT, source_path=SOURCE_PATH, source_sha256=SOURCE,
               code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               original_grid=old_grid(doc), new_crossed_arithmetic_fixture=crossed(doc))
    with args.out.open('x') as stream:
        json.dump(out, stream, indent=2, sort_keys=True, default=float, allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    main()
