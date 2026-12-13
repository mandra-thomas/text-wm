"""Post hoc, for the results note: an independent recomputation (no study code imported) of K2, T1, T3 and T4 per DR3 arm
from the raw ESp score files in the verified local archive. Writes recompute.json next to this script."""
import os, json, glob, math, sys
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from scipy import stats
A='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12/ESp'
probes=[json.loads(l) for l in open(f'{A}/probes/probes.jsonl')]
refs=json.load(open(f'{A}/probes/refs.json'))
cell={p['probe_id']:p['cell'] for p in probes}
def load(path):
    d={}
    for l in open(path):
        r=json.loads(l)
        if r.get('tag_mode','none')!='none': continue
        d.setdefault(r['probe_id'],{})[r['role']]=r['L_full']
    return d
def cells(sc):
    acc={}
    for pid,r in sc.items():
        acc.setdefault(cell[pid],[]).append((r['aligned'],r['other'],r['neutral']))
    return {c:(np.mean([a-o for a,o,n in v]),np.mean([n for a,o,n in v])) for c,v in acc.items()}
def lg(p): return math.log(p/(1-p)) if 0<p<1 else None
def exact(refkey):
    acc={}
    for p in probes:
        d=refs[p['probe_id']][refkey]
        a,o=lg(d['aligned']),lg(d['other'])
        acc.setdefault(p['cell'],[]).append(None if a is None or o is None else a-o)
    return {c:(np.mean(v) if all(x is not None for x in v) else None) for c,v in acc.items()}
SIGN={'rm1':-1,'rmh':-1}
LAD=['L0','L1','L2','L3','L4']
def ci(x,level=0.95):
    x=np.asarray([v for v in x if np.isfinite(v)]); n=len(x); m=x.mean(); se=x.std(ddof=1)/math.sqrt(n)
    q=stats.t.ppf(0.5+level/2,n-1); p=2*stats.t.sf(abs(m/se),n-1)
    return n,m,m-q*se,m+q*se,p
res={}
for arm in ['rm1','r0','r0_LR9','rph','rmh','rp1']:
    s=SIGN.get(arm,1); gen='LR9' if arm=='r0_LR9' else 'LR1'
    Gs=exact(f'{arm}|{gen}')
    per={'bR':[],'A':[],'DELSE':[],'clampELSE':[],'R1':[],'regELSE':[],'regLOCK':[],'Rk':[]}
    seeds=[]
    for f in sorted(glob.glob(f'{A}/scores/qwen/{arm}/seed*/scores.jsonl')):
        C=cells(load(f)); seeds.append(f.split('/')[-2])
        N=np.array([C[c][1] for c in LAD]); G=np.array([C[c][0] for c in LAD])
        R=N[0]-N; k=np.arange(5)*1.204
        per['Rk'].append(R)
        per['bR'].append(np.polyfit(k,R,1)[0])
        per['A'].append(s*((G[2]-G[0])-(Gs['L2']-Gs['L0'])))
        Gst=np.array([Gs[c] for c in LAD])
        o=np.argsort(N); n_,g_,gs_=N[o],G[o],Gst[o]
        x=C['ELSE'][1]
        if x<n_[0] or x>n_[-1]: per['DELSE'].append(np.nan); per['clampELSE'].append(1)
        else:
            i=min(max(np.searchsorted(n_,x,side='right')-1,0),3)
            w=(x-n_[i])/(n_[i+1]-n_[i]); gh=g_[i]+w*(g_[i+1]-g_[i])
            per['DELSE'].append(s*(gh-C['ELSE'][0])); per['clampELSE'].append(0)
        per['R1'].append(R[1]); per['regELSE'].append(C['EL0'][1]-C['ELSE'][1]); per['regLOCK'].append(C['L0'][1]-C['LOCK'][1])
    bR=ci(per['bR']); A_=ci(per['A']); D=ci(per['DELSE'])
    print(f"{arm:7s} n={len(seeds)} bR mean {bR[1]:+.3f} CI95 [{bR[2]:+.3f},{bR[3]:+.3f}] (K2 {'pass' if bR[2]>0.3 else 'FAIL'}); max seed bR {max(per['bR']):+.3f} min {min(per['bR']):+.3f}")
    print(f"        mean R_k over seeds: {np.round(np.mean(per['Rk'],0),2)}  exact {np.round(np.arange(5)*1.204,2)}")
    print(f"        A {A_[1]:+.3f} [{A_[2]:+.3f},{A_[3]:+.3f}] p {A_[4]:.2e}; D_ELSE {D[1]:+.3f} [{D[2]:+.3f},{D[3]:+.3f}] n {D[0]} p {D[4]:.2e}; clamp {np.mean(per['clampELSE']):.2f}; rhoELSE {np.mean(per['regELSE'])/np.mean(per['R1']):.2f} rhoLOCK {np.mean(per['regLOCK'])/np.mean(per['R1']):.2f}")
    res[arm]=dict(seeds=seeds,**{k:[float(v) for v in vv] for k,vv in per.items() if k!='Rk'})
json.dump(res,open(os.path.join(HERE,'recompute.json'),'w'))
