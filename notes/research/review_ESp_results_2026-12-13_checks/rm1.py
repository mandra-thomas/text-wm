import json, glob, numpy as np, math
from scipy import stats
A='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12/ESp'
probes={}
for l in open(f'{A}/probes/probes.jsonl'):
    p=json.loads(l); probes[p['probe_id']]=p
def cells(path):
    acc={}
    for l in open(path):
        r=json.loads(l)
        if r.get('tag_mode','none')!='none': continue
        acc.setdefault(r['probe_id'],{})[r['role']]=r['L_full']
    out={}
    for pid,v in acc.items():
        out.setdefault(probes[pid]['cell'],[]).append((v['aligned']-v['other'],v['neutral']))
    return {c:(np.mean([g for g,n in v]),np.mean([n for g,n in v]),len(v)) for c,v in out.items()}
LAD=['L0','L1','L2','L3','L4']
for arm in ['rm1','rmh','rph','r0','r0_LR9']:
    below=above=0; ladmins=[]; fjd1=[];fjd2=[];r1=[]; fjun=0; n=0
    for f in sorted(glob.glob(f'{A}/scores/qwen/{arm}/seed*/scores.jsonl')):
        C=cells(f); n+=1
        Ns=[C[c][1] for c in LAD]; ladmins.append(min(Ns))
        x=C['ELSE'][1]
        if x<min(Ns): below+=1
        if x>max(Ns): above+=1
        r1.append(C['L0'][1]-C['L1'][1]); fjd1.append(abs(C['FJ1'][1]-C['L1'][1])); fjd2.append(abs(C['FJ2'][1]-C['L2'][1]))
        ok1=min(Ns)<=C['FJ1'][1]<=max(Ns); ok2=min(Ns)<=C['FJ2'][1]<=max(Ns); fjun+= ok1 and ok2
    print(arm,n,'ELSE below ladder min',below,'above max',above,'mean ladder min %.2f'%np.mean(ladmins),'| FJ both in range',fjun,'| mean fjdist1 %.3f fjdist2 %.3f R1 %.3f'%(np.mean(fjd1),np.mean(fjd2),np.mean(r1)))
