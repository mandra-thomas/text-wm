"""C2: seed SDs from DR3's per-run scores (planning check only; no ladder-like MEANS are printed, to avoid
pre-reading ESp's contrasts). Gap = G_twin - G_settled per type; registration = N_twin - N_settled (already published)."""
import json, collections, sys
import numpy as np
A = '/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12/DR3/'
P = {r['probe_id']: r for r in map(json.loads, open(A + 'probes/probes.jsonl'))}
pairs = collections.defaultdict(dict)
for r in P.values():
    if r.get('pair') and r['set'] in ('bal', 'twin') and r['gen'] == 'LR1':
        pairs[r['pair']][r['set']] = r['probe_id']
# unsettled LR1 probes with k empty looks into the queried box and nothing else about that box
def kclass(r):
    if r['determined'] or r['gen'] != 'LR1' or r['set'] != 'int': return None
    g, b = r['query'][1], r['query'][2]
    k = 0
    for a, o in r['hist']:
        if a[0] == 'look' and a[1] == b:
            if o: return None
            k += 1
        if a[0] == 'take' and a[2] == b: return None
        if a[0] == 'look' and o: return None   # any sighting
    return k
KC = {pid: kclass(r) for pid, r in P.items()}
def load(arm, s):
    d = collections.defaultdict(dict)
    for l in open(f'{A}runs/D/{arm}/seed{s}/scores_final.jsonl'):
        x = json.loads(l); d[x['probe_id']][x['role']] = x['L_full']
    return d
seeds = list(range(1400, 1423))
out = {}
for arm in ('rm1', 'r0', 'rmh', 'rph'):
    per = collections.defaultdict(list)
    for s in seeds:
        d = load(arm, s)
        for typ in ('locked', 'elsewhere'):
            gt, gs, nt, ns = [], [], [], []
            for pr, v in pairs.items():
                if not pr.startswith(f'LR1-{typ}-') or 'bal' not in v or 'twin' not in v: continue
                t, b = d[v['twin']], d[v['bal']]
                gt.append(t['aligned'] - t['other']); gs.append(b['aligned'] - b['other'])
                nt.append(t['neutral']); ns.append(b['neutral'])
            per[f'gap_{typ}'].append(np.mean(gt) - np.mean(gs))
            per[f'reg_{typ}'].append(np.mean(nt) - np.mean(ns))
            per[f'Gtwin_{typ}'].append(np.mean(gt))
        for k in (0, 1, 2):
            ids = [p for p, c in KC.items() if c == k]
            per[f'Gk{k}'].append(np.mean([d[p]['aligned'] - d[p]['other'] for p in ids]))
            per[f'n_k{k}'] = len(ids)
        per['Gk1_minus_k0'].append(per['Gk1'][-1] - per['Gk0'][-1])
        per['Nk0_minus_k1'].append(np.mean([d[p]['neutral'] for p in KC if KC[p] == 0]) - np.mean([d[p]['neutral'] for p in KC if KC[p] == 1]))
    out[arm] = {k: (np.array(v) if isinstance(v, list) else v) for k, v in per.items()}
for arm, v in out.items():
    print(arm, 'n_k', v['n_k0'], v['n_k1'], v['n_k2'])
    for k in ('gap_locked', 'gap_elsewhere', 'Gtwin_locked', 'Gk0', 'Gk1', 'Gk1_minus_k0'):
        print(f'  SD {k:16s} {v[k].std(ddof=1):.3f}')
    for k in ('reg_locked', 'reg_elsewhere', 'Nk0_minus_k1'):
        print(f'  {k:16s} mean {v[k].mean():.2f} min {v[k].min():.2f} max {v[k].max():.2f}')
for a in ('rm1', 'rmh', 'rph'):
    for k in ('gap_locked', 'gap_elsewhere', 'Gk1_minus_k0'):
        dd = out[a][k] - out['r0'][k]
        print(f'paired {a}-r0 SD {k}: {dd.std(ddof=1):.3f} (all 23) {np.delete(dd,0).std(ddof=1):.3f} (22)')
np.save('/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_method/c2_out.npy', out, allow_pickle=True)
