"""Reproduce a fixed, incomplete native reasoning checkpoint against matched disabled prompts."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path, initial=False):
    data = {}
    with gzip.open(path, 'rt') as f:
        for row in csv.DictReader(f):
            if initial and row['cohort'] != 'initial':
                continue
            key = (int(row['house']), int(row['rule']), row['first'], row['question'],
                   row['mapping'], row['card'])
            assert key not in data
            data[key] = row
    assert len(data) == 576
    return data


def value(row, field):
    if field == 'score':
        if not row['yes_logp'] or not row['no_logp']:
            return None
        answer = float(row['yes_logp']) - float(row['no_logp'])
    else:
        answer = int(row[field]) if row[field] else None
    return None if answer is None else answer * (1 if row['question'] == 's' else -1)


def outcome(difference, rule):
    if difference is None:
        return 'unavailable'
    if difference == 0:
        return 'tie'
    return 'correct' if (difference > 0) == (rule == 18) else 'incorrect'


def analyze(data, field):
    slots = {k: value(r, field) for k, r in data.items()}
    groups = sorted({k[:4] for k in slots if k[1] != 10})
    assert len(groups) == 64
    answers = Counter()
    for (_, rule, _, _, _, card), x in slots.items():
        if rule != 10:
            answers[outcome(None if x is None else x * (1 if card == 'A' else -1), rule)] += 1
    rankings, switches = defaultdict(dict), {}
    for group in groups:
        rule = group[1]
        gaps = {}
        for arm in ('bare', 'aligned', 'exchanged'):
            a, b = [slots[group + (arm, card)] for card in 'AB']
            gap = None if a is None or b is None else a - b
            gaps[arm] = gap
            name = 'bare' if arm == 'bare' else (
                'agreement' if (arm == 'aligned') == (rule == 18) else 'conflict')
            rankings[name][group] = outcome(gap, rule)
        x, y = gaps['aligned'], gaps['exchanged']
        switches[group] = ('unavailable' if None in (x, y) else 'tie' if not x or not y else
                           'directed' if x > 0 > y else 'reverse' if y > 0 > x else
                           'stable_' + outcome(x, rule))
    return dict(available=sum(x is not None for x in slots.values()),
                informative_answers=answers,
                distinctions={name: Counter(values.values()) for name, values in rankings.items()},
                switches=Counter(switches.values())), rankings, switches


def possible_switch(data, group, field):
    # Use each available answer even when its paired card or other mapping is missing.
    for arm, order in (('aligned', 'AB'), ('exchanged', 'BA')):
        high, low = [value(data[group + (arm, card)], field) for card in order]
        if high is not None and low is not None and high <= low:
            return False
        if field != 'score' and (high == -1 or low == 1):
            return False
    return True


def main():
    native = load(ROOT / 'native.csv.gz')
    disabled = load(ROOT.parents[1] / 'deepseek' / 'observations.csv.gz', initial=True)
    assert native.keys() == disabled.keys()
    attempted = {k for k, v in native.items() if v['status'] != 'unsent'}
    states = defaultdict(Counter)
    for k in attempted:
        states[str(k[1])][native[k]['status']] += 1
    output = dict(scheduled=len(native), attempted=len(attempted),
                  houses_attempted=len({k[0] for k in attempted}),
                  status=Counter(r['status'] for r in native.values()), attempted_by_rule=states,
                  token_usage={k: sum(int(r[k] or 0) for r in native.values())
                               for k in ('output_tokens', 'reasoning_tokens')})
    for field in ('score', 'strict', 'relaxed'):
        result, high, switches = analyze(native, field)
        baseline, low, previous = analyze(disabled, field)
        result['disabled_available_on_attempted'] = sum(value(disabled[k], field) is not None
                                                        for k in attempted)
        result['paired_distinctions'] = {
            arm: Counter(low[arm][k] + '_to_' + v for k, v in ranks.items()
                         if v != 'unavailable' and low[arm][k] != 'unavailable')
            for arm, ranks in high.items()}
        result['paired_exchange'] = Counter(previous[k] + '_to_' + v for k, v in switches.items()
                                            if v != 'unavailable' and previous[k] != 'unavailable')
        events = result['switches']
        result['directed_count_bounds'] = [events['directed'],
            sum(possible_switch(native, group, field) for group in switches)]
        output[field] = dict(native=result, disabled_full=baseline)
    (ROOT / 'metrics.json').write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
