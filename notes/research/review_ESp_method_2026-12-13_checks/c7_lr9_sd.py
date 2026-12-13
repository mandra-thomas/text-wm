"""C7: seed SD of (G at 1-empty-look minus G at 0-look) unsettled int probes for r0_LR9 (LR9 probes) and r0 (LR1), and of
their paired difference: a planning check for T4's SD (SDs only; no means printed)."""
import json, collections, numpy as np
A = '/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12/DR3/'
P = [json.loads(l) for l in open(A + 'probes/probes.jsonl')]
def k(r, gen):
    if r['determined'] or r['gen'] != gen or r['set'] != 'int': return None
    b = r['query'][2]; n = 0
    for a, o in r['hist']:
        if a[0] == 'look' and o: return None
        if a[0] == 'take' and a[2] == b: return None
        if a[0] == 'look' and a[1] == b: n += 1
    return n
def per(arm, gen):
    out = []
    ids = {c: [r['probe_id'] for r in P if k(r, gen) == c] for c in (0, 1)}
    for s in range(1400, 1423):
        d = collections.defaultdict(dict)
        for l in open(f'{A}runs/D/{arm}/seed{s}/scores_final.jsonl'):
            x = json.loads(l); d[x['probe_id']][x['role']] = x['L_full']
        g = {c: np.mean([d[p]['aligned'] - d[p]['other'] for p in ids[c] if p in d]) for c in (0, 1)}
        out.append(g[1] - g[0])
    return np.array(out), {c: len(v) for c, v in ids.items()}
a, na = per('r0_LR9', 'LR9'); z, nz = per('r0', 'LR1')
print('r0_LR9 n', na, 'SD', round(a.std(ddof=1), 3), '| r0 n', nz, 'SD', round(z.std(ddof=1), 3), '| paired SD', round((a - z).std(ddof=1), 3))
