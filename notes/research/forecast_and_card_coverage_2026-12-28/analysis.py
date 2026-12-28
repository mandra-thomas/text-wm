"""Reconstruct the paired outcomes from anonymous response and sign patterns."""
import json
from pathlib import Path
from itertools import product

HERE = Path(__file__).resolve().parent


def analyze(data):
    result = dict(forecasts={}, cards={})
    for tag in ('gemma', 'qwen'):
        counts = result['forecasts'][tag] = {}
        for law, mode in product((10, 90), ('off', 'on')):
            key = f'{law}/{mode}'
            frequencies = data['forecasts'][tag][key]
            assert all(len(k) == 4 and set(k) <= set('CWU') and n > 0 for k, n in frequencies.items())
            assert all(x == 'U' or x == y for k in frequencies for x, y in zip(k[:2], k[2:]))
            assert sum(frequencies.values()) == 48
            for offset, method in [(0, 'strict'), (2, 'adjudicated')]:
                pairs = [k[offset:offset+2] for k, n in frequencies.items() for _ in range(n)]
                m = counts[key+'/'+method] = dict(
                    pairs=pairs.count('CC'), wrong=sum('W' in v for v in pairs),
                    unresolved=sum('W' not in v and 'U' in v for v in pairs),
                    correct=sum(v.count('C') for v in pairs))
                assert m['pairs'] + m['wrong'] + m['unresolved'] == 48
        for method in ('strict', 'adjudicated'):
            gain = sum(counts[f'{r}/on/{method}']['correct'] - counts[f'{r}/off/{method}']['correct']
                       for r in (10, 90))
            counts[method+'_gain_pp'] = 100*gain/192
    assert len(data['signs']) == 12
    for key, patterns in data['signs'].items():
        if not patterns:
            result['cards'][key] = None
            continue
        assert all(len(k) == 6 and set(k) <= set('+-0') and n > 0 for k, n in patterns.items())
        wins = [(k[0]+k[2] == '+-', k[3]+k[5] == '+-') for k, n in patterns.items() for _ in range(n)]
        assert len(wins) == 32
        result['cards'][key] = dict(zero=sum(a for a, b in wins), seven=sum(b for a, b in wins),
                                    both=sum(a and b for a, b in wins), changed=sum(a != b for a, b in wins))
    result['unobserved_original_conditions'] = sorted(k for k, v in result['cards'].items() if v is None)
    result['missing_card_prompts'] = len(result['unobserved_original_conditions'])*32*3*2*2
    order = data['order_panel']
    result['listing_measured'] = order['measured']
    result['listing_prompts'] = order['planned']-order['measured']
    assert result['listing_prompts'] == order['missing_name_counts'] == 32*2*(12+8)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Please run with assertions enabled')
    computed = analyze(json.loads((HERE/'patterns.json').read_bytes()))
    print(json.dumps(computed, sort_keys=True, indent=2))
