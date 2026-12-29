"""Verify the independent reference replay, then export every checkpoint and presentation."""
from analysis import *
import csv
def read(name):return json.loads((root/name).read_bytes())
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def verify(m,a):
    b=read('independent.json')['models'][m]
    for key,w in zip(['A','B','mean'],['A_first','B_first','averaged']):
        j=a['views']['original/'+key];c=j['counts'];v=j['values'];x=b[w]
        for arm in arms:
            assert c[arm]['joint']==x['arms'][arm]['joint']
            for n,t in zip(['F','N','R'],['favorable','random','reversed']):
                assert all(abs(h-z[arm][t]/4e6)<1e-12 for h,z in zip(v[arm+'_'+n]['houses'],x['house_gaps_quarter_millionths'],strict=True))
        for t in ['agreement','conflict']:assert c[t+'_correct']==x[t]['correct']
        for t in ['directed','reverse','tie_either']:assert c['informative'][t]==x['switches']['informative'][t]
        for name,idx in [('K','informative'),('K0','random'),('J','informative_minus_random'),('delta_O','aligned_minus_swapped_evidence_response')]:
            assert abs(v[name]['mean']-x['mapping_nats'][idx])<1e-10
config=read('checkpoints.json')
summary=[]; intervals_out=[]; switches=[]; coverage=[]; numerical=[]; cases=[]
baseline=json.loads(gzip.decompress((root/'original.json.gz').read_bytes()))
for m in ['gemma','qwen','llama','olmo','mistral','q8','q9']:
    hf=config[m]['hf']; f=root/(m+'.json.gz')
    for arm in arms:
        for order in (['none'] if arm=='bare' else ['original','reversed']):
            status='verified' if f.exists() else ('replayed' if m in baseline and order!='reversed' else 'queued')
            coverage.append(dict(checkpoint=hf,revision=config[m]['revision'],houses=64,blocks=16,version='target28 count prose',mapping=arm,law='18/10/2 per 20',listing='A first and B first',entry=order,cue='A and B',question='pickup success and failure',goal='explore',precision='BF16 singleton FP32 normalization',rows=1536,status=status))
    if not f.exists() and m not in baseline:continue
    data=json.loads(gzip.decompress(f.read_bytes())) if f.exists() else baseline[m]
    z=analyze(data)
    if m in baseline:verify(m,z)
    if f.exists():assert read(m+'_full.json')==z
    else:assert read(m+'.json')==z
    for view,det in z['views'].items():
        c=det['counts'];v=det['values'];base=dict(checkpoint=hf,definitions=view.split('/')[0],listing=view.split('/')[1])
        for arm in arms:
            a=c[arm]
            summary.append(dict(**base,mapping=arm,favorable=a['favorable'],reversed=a['reversed'],joint=a['joint'],ties_F=a['ties'][0],ties_N=a['ties'][1],ties_R=a['ties'][2],**{t:v[arm+'_'+t]['mean'] for t in ['F','N','R','M','O','asymmetry']}))
        for law in ['F','N','R','informative']:
            switches.append(dict(**base,law=law,**c[law]))
        cases.append(dict(**base,**{k:t for k,t in c.items() if type(t)==int},**{k:v[k]['mean'] for k in ['K_F','K_R','K0','K','J','delta_O']}))
        for k,t in v.items():
            intervals_out.append(dict(**base,measure=k,mean=t['mean'],low=t['ci95'][0],high=t['ci95'][1],omit_min=t['omit_range'][0],omit_max=t['omit_range'][1],**{'block_'+str(i+1):val for i,val in enumerate(t['blocks'])}))
        for method,t in z['sensitivity'][view].items():
            numerical.append(dict(**base,alternative=method,largest_gap_drift=t['largest_gap_drift'],largest_K_drift=t['largest_K_drift'],K_sign_changes=t['K_sign_changes'],changes_F=t['sign_changes_by_law'][0],changes_N=t['sign_changes_by_law'][1],changes_R=t['sign_changes_by_law'][2],**{a+'_joint':t['counts'][a]['joint'] for a in arms},**t['counts']['informative']))
assert sum(r['rows'] for r in coverage)==53760
for name,rs in zip(['listings','uncertainty','switches','coverage','sensitivity','contrasts'],[summary,intervals_out,switches,coverage,numerical,cases]):write(name+'.csv',rs)
