"""Independent block-only check. Run from PB_analysis with the project Python."""
import numpy as np, json, gzip, subprocess, pathlib, hashlib, itertools
from scipy.special import logit
from scipy.stats import t
P=pathlib.Path
def read(p):return json.load((gzip.open if p.endswith('gz') else open)(p))
def sha(d):return hashlib.sha256(d).hexdigest()
def filehash(p):return sha(P(p).read_bytes())
ws=['LR1','LR9'];ss=list(range(3,15));arms=['M10','S','M10m','S5']
files={f'blocks/{w}_seed{s}.json.gz' for w in ws for s in ss}|set('metrics.json inputs.json movement_by_seed.json.gz probe_metadata.json.gz forecast.png report.md'.split())
assert {str(p) for p in P('.').rglob('*') if not p.is_dir()}==files|{'SHA256SUMS'}
assert all(not p.is_symlink() for p in P('.').rglob('*'))
seal=P('SHA256SUMS').read_text().splitlines()
assert sorted(seal)==sorted(f'{filehash(f)}  {f}' for f in files)
i=read('inputs.json');m=read('metrics.json');meta=read('probe_metadata.json.gz');allmov=read('movement_by_seed.json.gz')
assert i['seeds']==ss==m['seed_order'] and i['worlds']==ws and i['arms']==arms and i['roles']==['aligned','other','neutral']
assert i['plan']==filehash('../plans/PB_PLAN.md')==read('../plans/PB_FREEZE.json')['plan_sha256']
assert all(filehash('../code/'+p)==v for p,v in i['code'].items())
assert set(i['allowed'])=={f'{study}/runs/OLMo-2-0425-1B/{w}/{arm}/seed{s}/scores_final.jsonl' for study,arm in zip(['TLD','B2','PB_E3A','PB_E3A'],arms) for w in ws for s in ss}
assert len(m['historical'])==56 and len(m['prediction_checks'])==12 and len(m['tests'])==9
docs={}
for k in ['op','tld','e3a']:
 p,h=i['public'][k]; blob=subprocess.check_output(['git','show',p]);assert sha(blob)==h
 docs[k]=json.loads(blob)
assert m['gate']=={k:docs['e3a'][k] for k in m['gate']}
g=m['gate']['competence_gate'];assert g['status']=='pass' and not g['invalid_runs'] and not g['not_competent_runs'] and m['gate']['main_runs_done']==72
assert g['runs_per_arm']=={a:dict(competent=24,valid=24,runs=24) for a in ['P5','M10m','S5']}
print('31 files including valid seal, code/plan, 96-path scope, original gate OK')
err={};counts={}
def check(x,y,typ='numeric',tol=1.e-10):
 x=np.asarray(x);y=np.asarray(y);assert x.shape==y.shape,(typ,x.shape,y.shape)
 delta=np.max(np.abs(x-y),initial=0)
 assert delta<tol,(typ,x,y,delta)
 err[typ]=max(float(delta),err.get(typ,0));counts[typ]=counts.get(typ,0)+x.size
def hist(k,a,b,kind='historical'):
 v=m[kind][k];check(a,b,kind,1e-8);check(a,v['actual']);check(b,v['published'])
def parts(x):
 return dict(zip(arms+['increment20','increment50','interaction'],[*x,x[0]-x[1],x[2]-x[3],(x[0]-x[2])-(x[1]-x[3])]))
def infer(seed,data,test=False):
 mean=seed.mean();sd=seed.std(ddof=1);assert sd>1e-12*max(1,np.max(abs(seed))) and not data['constant']
 check(seed,data['by_seed'],'inference');check([mean,sd],[data['mean'],data['sd']],'inference')
 for mult,prefix,ci in [(1,'','ci95')]+([(9,'bonferroni_','bonferroni_ci')] if test else []):
  hw=t.isf(.025/mult,11)*sd/np.sqrt(12);check(hw,data[prefix+'half_width'],'inference');check([mean-hw,mean+hw],data[ci],'inference')
 return 2*t.sf(abs(mean)*np.sqrt(12)/sd,11)
def desc(x):
 q=np.quantile(x,[.05,.25,.50,.75,.95],axis=-1)
 return dict(signed=x.mean(-1),absolute=abs(x).mean(-1),negative=(-np.minimum(x,0)).mean(-1),positive=np.maximum(x,0).mean(-1),rms=np.sqrt((x*x).mean(-1)),ge025=(abs(x)>=.25).mean(-1),ge050=(abs(x)>=.5).mean(-1),ge100=(abs(x)>=1).mean(-1),q05=q[0],q25=q[1],median=q[2],q75=q[3],q95=q[4])
def extras(x):
 u=x['signed'];a=x['absolute'];x['cancellation']=a-abs(u)
 if a>.01:x.update(direction=u/a,normalized_cancellation=1-abs(u/a))
 else:x.update(direction=None,normalized_cancellation=None,reason='absolute_mean_at_or_below_0.01')
 return x
def compare_fields(x,y):
 assert x.keys()==y.keys(),(x.keys(),y.keys())
 for k in x:
  if isinstance(x[k],str) or x[k] is None: assert x[k]==y[k]
  else: check(x[k],y[k],'movements')
def movements(val,w,g,r):
 for key,values in val.items():
  D=desc(values);summary=r['groups'][g]['movement'][key]
  for s,per in enumerate(allmov[w][g][key]):compare_fields(extras({k:v[s] for k,v in D.items()}),per)
  avg=extras({k:v.mean() for k,v in D.items()});avg['between_seed_cancellation']=abs(D['signed']).mean()-abs(avg['signed']);avg['mean_within_seed_cancellation']=(D['absolute']-abs(D['signed'])).mean()
  compare_fields(avg,summary['average_seed_summaries']);compare_fields(extras(desc(values.mean(0))),summary['seed_mean_pattern'])
def losses(x,f):
 out={};h=f['length'];ep=f['episode'];b=f['length_band']
 for k,v in f.items():
  out['mse.'+k]=(x-v)**2;out['mae.'+k]=abs(x-v)
  if k!='episode':out['gain.'+k]=(ep-v)*(2*x-ep-v);out['absolute_gain.'+k]=abs(x-v)-abs(x-ep)
 out.update(gain_dummy=x)
 del out['gain_dummy']
 out['gain.finer_over_length']=(x-h)**2-(x-b)**2;out['absolute_gain.finer_over_length']=abs(x-h)-abs(x-b)
 out['twice_alignment']=2*(x-h)*(ep-h);out['amplitude_penalty']=np.broadcast_to((ep-h)**2,x.shape)
 return out
def checkloss(d,out):
 for k,x in out.items():
  obj=d[k];check(x[:-1],obj['by_seed'],'loss');check(x[:-1].mean(),obj['average_seed_loss'],'loss');check(x[-1],obj['seed_mean_pattern'],'loss')
  if k.startswith('mse.'):
   obj=d['r'+k];check(np.sqrt(x[:-1]),obj['by_seed'],'loss');check(np.sqrt(x[:-1].mean()),obj['root_of_average_mse'],'loss');check(np.sqrt(x[-1]),obj['seed_mean_pattern'],'loss')
  if k.startswith('gain.'):check(x[:-1].mean(),x[-1],'gain identity')
 check(out['gain.length'],out['twice_alignment']-out['amplitude_penalty'],'gain identity')
 check(out['gain.length'],out['gain.length_band']+out['gain.finer_over_length'],'gain identity')
losses_w={};omit_w={};diags=[]
for w in ws:
 r=m['results'][w];metadata=meta[w];assert len(metadata)==len({x['probe_id'] for x in metadata})==900
 l=np.array([x['length'] for x in metadata]);p=np.array([x['probabilities'] for x in metadata]);assert np.all((p>0)&(p<1))
 band=np.digitize(p[:,0],[.08,.30]);check(band,[x['band'] for x in metadata]);check(np.bincount(band),[300]*3)
 check(np.bincount(l),[115,128,137,149,183,188] if w=='LR1' else [104,148,162,152,151,183])
 raw=[]
 for s in ss:
  z=read(f'blocks/{w}_seed{s}.json.gz');b=z['data'];assert z['sha256']==sha((json.dumps(b,sort_keys=True,separators=(',',':'))+'\n').encode())
  assert b['key']==dict(world=w,seed=s,inputs=filehash('inputs.json'));u=b['payload'];assert u['diagnostics']==m['diagnostics'][w][str(s)]
  assert set(u['diagnostics'])==set(arms);diags+=list(u['diagnostics'].values());raw.append(u['raw_neutral_shifts'])
 raw=np.array(raw);assert raw.shape==(12,900,4,2) and np.isfinite(raw).all()
 fields={k:np.array([x['predictions'][k] for x in metadata]) for k in ['S','S5','ep10','ep10m','step10','step10m']}
 for k,a in fields.items():hist(f'{w}|{k}',a.mean(),docs['op']['sets']['RAND']['mean_excess_nats'][w][k]['overall'],'prediction_checks')
 for k in ['S','S5']:check(fields[k],np.zeros(900))
 for k in ['10','10m']:check(fields['ep'+k][l==0],fields['step'+k][l==0])
 values={};vper={}
 for role,diff,ref in [('named_neutral',raw[...,0],logit(p[:,0])-logit(p[:,2])),('other_neutral',raw[...,1],logit(p[:,1])-logit(p[:,2])),('named_other',raw[...,0]-raw[...,1],logit(p[:,0])-logit(p[:,1]))]:
  for tag,a in [('raw',diff),('excess',diff-ref[None,:,None])]:
   v=parts(a.transpose(2,0,1));values.update({f'{tag}.{role}.{k}':x for k,x in v.items()})
  vper[role]=v
  for pattern in [False,True]:
   a={k:(x.mean(0) if pattern else x) for k,x in v.items()};d=parts([abs(a[k]) for k in arms])
   for change in ['increment20','increment50','interaction']:
    x=d[change]
    for quantity,y in [('gross_decrease',np.maximum(-x,0)),('gross_increase',np.maximum(x,0)),('net',x),('mean_absolute_movement',abs(a[change]))]:
     out=r['magnitude'][role][change][quantity]
     if pattern:check(y.mean(),out['seed_mean_pattern'],'magnitude patterns')
     else:infer(y.mean(-1),out)
 v=vper['named_other'];y=v['interaction']
 for k in v:check(v[k],vper['named_neutral'][k]-vper['other_neutral'][k],'neutral identities')
 for row in docs['tld']['per_world'][w]['M10']['rows']:
  s=int(row['seed'].removeprefix('seed'))
  for k,a in [('E_M','M10'),('E_S','S')]:hist(f'{w}|{s}|{k}',v[a][ss.index(s)].mean(),row[k])
 for a in ['M10m','S5']:
  for k,mask in [('overall',l>=0),('len1to5',l>0)]:hist(f'{w}|{a}|{k}',v[a][:,mask].mean(),docs['e3a']['mean_excess_nats'][f'{w}|{a}'][k])
 f={}
 for theory,prefix in [('episode','ep'),('step','step')]:
  preds=parts([fields[k] for k in [prefix+'10','S',prefix+'10m','S5']]);f[theory]=preds['interaction']
  for k,a in preds.items():check(a.mean(),r['theory'][theory][k]);values[f'error.{theory}.{k}']=v[k]-a
 f['zero']=np.zeros(900);f['length']=np.array([f['episode'][l==k].mean() for k in range(6)])[l];f['length_band']=np.empty(900)
 for a,b in itertools.product(range(6),range(3)):
  mask=(l==a)&(band==b);cell=r['joint_forecast_cells'][f'{a}|{b}'];assert cell['count']==mask.sum()
  if mask.any():f['length_band'][mask]=f['episode'][mask].mean();check(f['episode'][mask].mean(),cell['prediction'])
  else:assert cell['prediction'] is None
 assert len(values)==56
 for dim,ids in [('length',l),('band',band)]:
  for key,x in values.items():
   z=np.vstack([x,x.mean(0)]);piece=r['partition'][dim][key]
   first=abs(z).mean(-1);last=abs(z.mean(-1));middle=sum(abs(z[:,ids==j].sum(-1))/900 for j in np.unique(ids))
   part=np.array([first-middle,middle-last,first-last]).T
   check(part[:-1],piece['by_seed'],'partition');check(part[-1],piece['seed_mean_pattern'],'partition');check(part[:-1].mean(0),piece['average_within_seed'],'partition')
 groups={'all':l>=0,'nonempty':l>0,**{f'length{j}':l==j for j in range(6)},**{f'band{j}':band==j for j in range(3)}}
 losses_w[w]={};omit_w[w]={};L=losses(np.vstack([y,y.mean(0)]),f)
 for g,mask in groups.items():
  assert r['groups'][g]['count']==mask.sum()
  movements({k:x[:,mask] for k,x in values.items()},w,g,r)
  losses_w[w][g]={k:x[:,mask].mean(-1) for k,x in L.items()};checkloss(r['groups'][g]['loss'],losses_w[w][g])
 for k,x in L.items():omit_w[w][k]=np.array([x[:-1,l!=j].mean() for j in range(6)])
 print(w,'interaction pattern cancellation',r['groups']['all']['movement']['excess.named_other.interaction']['seed_mean_pattern']['normalized_cancellation'])
print('diagnostics',len(diags),sum(d['straddles'] for d in diags),min(d['mass_min_p05_p25_median_p75_p95_max'][0] for d in diags),min(d['mass_mean'] for d in diags))
assert len(diags)==96 and all(d['rows']==2700 for d in diags) and m['selected_rows']==259200
def pooled(d):return {k:(d['LR1'][k]+d['LR9'][k])/2 for k in d['LR1']}
losses_w['equal_world']={g:pooled({w:losses_w[w][g] for w in ws}) for g in groups};omit_w['equal_world']=pooled(omit_w)
for g,d in losses_w['equal_world'].items():checkloss(m['results']['equal_world'][g],d)
pv={}
for name,row in m['tests'].items():
 w,c=name.split('.')
 for key,out in [('gain.'+c,row),('absolute_gain.'+c,row['absolute_error'])]:
  vec=losses_w[w]['all'][key][:-1];ma=vec.mean();loo=np.array([np.delete(vec,j).mean() for j in range(12)]);omit=omit_w[w][key]
  check(vec,out['by_seed'],'robustness');check(ma,out['mean'],'robustness');check(loo,out['leave_one_seed_out'],'robustness');check(omit,out['leave_one_length_out'],'robustness')
  assert out['reversing_lengths']==np.flatnonzero(omit*ma<0).tolist() and out['reversing_seeds']==(np.flatnonzero(loo*ma<0)+3).tolist()
  assert [out[k] for k in ['negative','positive','tied']]==[(vec<0).sum(),(vec>0).sum(),(vec==0).sum()]
  if key.startswith('gain.'):
   pv[name]=infer(vec,out,True);check([pv[name]]*2,[out['p'],out['adjustment_input']],'p-values')
for name,p in pv.items():
 adj=max(min(1.,len(sub)*min(pv[j] for j in sub)) for n in range(1,10) for sub in itertools.combinations(pv,n) if name in sub)
 row=m['tests'][name];check(adj,row['holm'],'p-values');label=('win' if row['mean']>0 else 'loss') if adj<.05 else 'unresolved';assert row['decision']==label
 print(name,round(row['mean'],7),label,round(adj,7),'abs reversals',row['absolute_error']['reversing_lengths'],row['absolute_error']['reversing_seeds'])
assert not m['pooled_advantage'] and not m['pooled_and_each_world_advantage']
print('max errors',err,'checks',counts)
