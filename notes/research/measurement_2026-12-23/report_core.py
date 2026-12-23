from pathlib import Path
import atexit, json, os, tempfile
if 'MPLCONFIGDIR' not in os.environ:
    _mpl_dir = tempfile.TemporaryDirectory(prefix='measurement-mpl-')
    atexit.register(_mpl_dir.cleanup)
    os.environ['MPLCONFIGDIR'] = _mpl_dir.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).parent
m=json.loads((ROOT/'core/metrics.json').read_text())
models=['qwen3-8b','llama3.1-8b','mistral-7b-v0.3','olmo2-7b-instruct']
names={'qwen3-8b':'Qwen3-8B','llama3.1-8b':'Llama-3.1-8B','mistral-7b-v0.3':'Mistral-7B','olmo2-7b-instruct':'OLMo-2-7B'}
fmt={'full':'Full candidate-response score','yn':'Anchored yes/no score'}
def est(v):return v['estimate']
def f(v,d=3,scale=1):
 if v is None:return 'NA'
 if isinstance(v,dict):
  value=v['estimate'];ci=v['ci95']
  if value is None:return 'NA'
  return f'{scale*value:.{d}f}'+(' ['+', '.join(f'{scale*x:.{d}f}' for x in ci)+']' if ci else ' [interval unavailable]')
 return f'{v*scale:.{d}f}'
def cell(mod,rd,arm,pop='original',base='absent'):return m['cells']['/'.join([pop,mod,rd,arm+'-'+base])]
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
lines=['# Archived matched-transition results','',
'All new analyses are exploratory. The sample contains 289 matched failure/success pairs from 108 ALFWorld games, scored by four models in two response formats. Each task line is compared with the neutral exploration instruction. Every point estimate weights transitions equally; paired whole-game resampling supplies 2,000 draws. All 16 historical cells reproduce nine archived point estimates each to the declared tolerance. No source competence or ceiling verdict changes.','',
'The paired success is created by repairing the original failed action’s history. The secondary failure extends the original history to end away from the receptacle, with the target mentioned in both outcome histories. It does not always append a move to the successful twin, and mention counts are not identical in every pair. Action, object and candidate strings match, but evidence and history differ. These are matched transition contrasts, not an isolated causal effect of outcome polarity. All actions are takes.','',
'Intervals are descriptive, pointwise and conditional on fixed observed reference scales. The 32 signed-mean and net-error sensitivity tests use whole-game sign flips and Holm correction. Their null requires sign symmetry; it is not a randomization test justified by randomized task assignment. Missing zero from a pointwise interval does not establish an effect across a searched family. Zero-event intervals do not bound unobserved risk.','',
'## Numerical reproducibility','',
'Smoke/full repeats cover ten triples in five games per model, on the same GPU class, specification and unchanged scoring code. Candidate/log-odds arithmetic and all source digests match. There are no stored rendered-prompt hashes. Exact repeatability cannot detect deterministic low-precision error. Deadbands and decision endpoint tolerances remain necessary; grid spacing is not an accuracy bound.','']
rows=[]
for mod in models:
 for rd in ['full','yn']:
  r=m['repeats'][mod]['readouts'][rd]
  rows.append([names[mod],rd,r['n_repeated_scores'],r['max_abs'],max(v['max_abs'] for v in r['shift_errors'].values()),r['decision_disagreements_zero']])
lines+=[table(['Model','Format','Repeated scores','Maximum score discrepancy','Maximum shift discrepancy','Decision disagreements at zero'],rows)]
for rd in ['full','yn']:
 lines+=['## '+fmt[rd], '', 'The next table is class-balanced: half failures and half successful twins. Signed and absolute effects are in nats. Corruption and correction are percentages of all predictions at a zero score threshold. Net error is corruption minus correction. Aligned names the action’s object; swapped names the alternative object.','']
 rows=[]
 for mod in models:
  for arm in ['aligned','swapped']:
   c=cell(mod,rd,arm);s=c['shifts']['pooled'];t=c['thresholds']['0.0']
   rows.append([names[mod],arm,f(s['B']),f(s['I']),f(s['C']),f(t['H'],1,100),f(t['Q'],1,100),f(t['error_change'],1,100)])
 lines+=[table(['Model','Line vs neutral','Signed mean','Absolute mean','Directional consistency','Corruption %','Correction %','Net error points'],rows), '', 'The outcome split is needed to see whether opposing shifts or corrections cancel within each truth class or across classes. Mean separation and ROC-AUC measure different properties. An AUC ceiling in the source study remains a limit on its original cost verdict.','']
 rows=[]
 for mod in models:
  for arm in ['aligned','swapped']:
   c=cell(mod,rd,arm);o=c['outcome_decomposition'];t=c['thresholds']['0.0']
   rows.append([names[mod],arm,f(o['delta_failure']),f(o['delta_success']),f(o['D']),f(o['auc_change']),f(t['failure_H'],1,100)+' / '+f(t['failure_Q'],1,100),f(t['success_H'],1,100)+' / '+f(t['success_Q'],1,100)])
 lines+=[table(['Model','Line','Failure shift','Success shift','Mean separation change','AUC change','Failure corruption / correction %','Success corruption / correction %'],rows)]
 lines+=['### Failure distributions and sensitivity','', 'These entries concern determined failures only. Quantiles and threshold shares have no significance interpretation. The half-nat deadband is an assumed sensitivity tolerance, not an empirically established error bound.','']
 rows=[]
 for mod in models:
  for arm in ['aligned','swapped']:
   s=cell(mod,rd,arm)['shifts']['failure'];q=s['quantiles'];ex=s['exceedance'][str(float(np.log(2)))];k=s['deadband_sensitivity']['0.5']
   rows.append([names[mod],arm,f(s['B']),f(s['I']),f(s['P']),f(s['N']),f(q['0.05'])+' / '+f(q['0.5'])+' / '+f(q['0.95']),f(ex['positive'],1,100)+' / '+f(ex['negative'],1,100),f(k['I_epsilon'])])
 lines+=[table(['Model','Line','Signed','Absolute','Positive contribution','Negative contribution','5th / median / 95th','Above / below doubling threshold %','Absolute after half-nat deadband'],rows)]
lines+=['## What cancels, and where','', 'The following partitions use the class-balanced original paired population. Within-group and between-group cancellation add exactly to total cancellation. These partitions overlap and must not be added to one another. Small original-reason strata are descriptive only.','']
rows=[]
for mod in models:
 for rd in ['full','yn']:
  for arm in ['aligned','swapped']:
   c=cell(mod,rd,arm);o=c['heterogeneity']['outcome'];h=c['heterogeneity']['history_length']
   rows.append([names[mod],rd,arm,f(o['cancellation_total']),f(o['cancellation_within']),f(o['cancellation_between']),f(h['cancellation_within']),f(h['cancellation_between'])])
lines+=[table(['Model','Format','Line','Total cancellation','Within outcomes','Between outcomes','Within history bands','Between history bands'],rows)]
lines+=['## Margin standardization','', 'Margins are signed distances from zero, divided by each model’s fixed original-neutral score SD. Common bins require five games in every model. The target is the equal-model mixture of full class bin frequencies, restricted to their shared bins. A pooled vulnerability comparison requires positive-margin support in both classes. Raw, overlap-only and target-weighted rates are different populations/estimands. This standardizes bin frequencies only; it is not causal mediation.','']
for key,b in m['standardization'].items():
 lines+=['### '+key,'']
 for yy,label in [('0','Failed transitions'),('1','Successful transitions')]:
  bb=b[yy];lines+=[label+': '+('shared positive-margin support available.' if bb['assessable'] else '**not assessable for common-margin vulnerability**; '+bb['reason']+'.'),'']
  rows=[]
  for mod,mm in bb['models'].items():
   ws=mm['weights']
   rows.append([names[mod],f(mm['H_raw'],1,100),f(mm['H_overlap'],1,100),f(mm['H_standardized_descriptive'],1,100),f(mm['retained_fraction'],1,100),f(ws['game_effective_n'],1) if ws else 'NA'])
  lines+=[table(['Model','Raw corruption %','Overlap-only corruption %','Weighted corruption % (descriptive)','Retained %','Effective games'],rows)]
 lines+=['Pooled comparison: '+('assessable on common support.' if b['pooled']['assessable'] else '**not assessable**. '+b['pooled']['reason']+'.'),'']
lines+=['## Reference scales and robustness','', 'The denominator is fixed using the 578 original neutral items, and reused for every intervention and the mention-matched sensitivity. It is never the intervention’s shift standard deviation. Raw, normalized and robust-scale metrics are all saved. The new raw common shift equals the class-balanced signed mean; the separation change equals the change of the mean paired score gap. Neither identity is an independent empirical result.','']
rows=[]
for mod in models:
 for rd in ['full','yn']:
  s=m['reference_scales'][mod+'/'+rd];rows.append([names[mod],rd,f(s['sd']),f(s['iqr']),f(s['mad'])])
lines+=[table(['Model','Format','Neutral SD','Scaled IQR','Scaled MAD'],rows),'','The following pooled effects use that fixed reference. Entries give signed / absolute shifts in reference-scale units. These denominators do not calibrate event probabilities or remove response-format differences.','']
rows=[]
for mod in models:
 for rd in ['full','yn']:
  for arm in ['aligned','swapped']:
   ss=cell(mod,rd,arm)['shifts']['pooled']['normalized']
   rows.append([names[mod],rd,arm]+[f(est(ss[scale]['B']))+' / '+f(est(ss[scale]['I'])) for scale in ['sd','iqr','mad']])
lines+=[table(['Model','Format','Line','SD signed / absolute','IQR signed / absolute','MAD signed / absolute'],rows),'','Mention-matched failure sensitivities, the aligned-minus-swapped bridge, both outcome distributions, RMS, quantiles, threshold curves, strict/tie splits, within-bin statistics, clustered stratum intervals, paired standardization contrasts and all 32 Holm results are in `core/metrics.json`. `core/items.csv` supplies paired derived scores without raw histories. No Brier loss or calibration curve is reported because these string scores are not established event probabilities.','',
'Raw scores are shown within each response format. Cross-model distances in nats need not have a common substantive scale; the fixed-reference normalized values above are sensitivity analyses, not a calibration. The dashed boundary is where signed and absolute magnitudes coincide. Points above it have opposing contributions.', '', '![Signed and absolute effects](measurement_summary.png)','',
'![Corruption and correction](decision_turnover.png)','',
'![Balanced accuracy over fixed thresholds](threshold_curves.png)','']
(ROOT/'CORE_RESULTS.md').write_text('\n'.join(lines))
colors=plt.get_cmap('tab10').colors
fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
for ax,rd in zip(axs,['full','yn']):
 for j,mod in enumerate(models):
  for arm,marker in [('aligned','o'),('swapped','s')]:
   c=cell(mod,rd,arm)['shifts']['pooled'];b=est(c['B']);i=est(c['I'])
   ax.scatter(b,i,c=[colors[j]],marker=marker,s=75,label=names[mod]+' '+arm)
 lim=max(ax.get_ylim()[1],abs(ax.get_xlim()[0]),ax.get_xlim()[1]);xx=np.linspace(-lim,lim,100)
 ax.plot(xx,abs(xx),c='.7',ls='--');ax.axvline(0,c='.8',lw=.7)
 ax.set(xlabel='Signed mean shift (nats)',ylabel='Mean absolute shift (nats)',title=fmt[rd]);ax.grid(alpha=.2)
axs[1].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));fig.suptitle('Original matched pairs, each task line versus neutral; class-balanced')
fig.savefig(ROOT/'measurement_summary.png',dpi=180);fig.savefig(ROOT/'measurement_summary.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,6),layout='constrained')
for ax,rd in zip(axs,['full','yn']):
 labels=[];h=[];q=[]
 for mod in models:
  for arm in ['aligned','swapped']:
   t=cell(mod,rd,arm)['thresholds']['0.0'];labels.append(names[mod]+' '+arm);h.append(100*est(t['H']));q.append(100*est(t['Q']))
 pos=np.arange(len(labels));ax.barh(pos,h,color='#c44e52',label='Corruption');ax.barh(pos,-np.array(q),color='#4c72b0',label='Correction')
 ax.set_yticks(pos,labels);ax.invert_yaxis();ax.axvline(0,c='black',lw=.8);ax.set(xlabel='Percentage of all paired predictions',title=fmt[rd]);ax.grid(axis='x',alpha=.2)
axs[1].legend();fig.suptitle('Gross prediction turnover at zero; corrections shown to the left')
fig.savefig(ROOT/'decision_turnover.png',dpi=180);fig.savefig(ROOT/'decision_turnover.pdf');plt.close(fig)
fig,axs=plt.subplots(4,2,figsize=(10,11),sharex=True,sharey=True,layout='constrained')
for j,mod in enumerate(models):
 for k,rd in enumerate(['full','yn']):
  ax=axs[j,k]
  for arm,col in [('aligned','#c44e52'),('swapped','#55a868')]:
   ts=cell(mod,rd,arm)['thresholds'];xx=[float(t) for t in ts]
   ax.plot(xx,[est(ts[t]['BA1']) for t in ts],color=col,label=arm)
   if arm=='aligned':ax.plot(xx,[est(ts[t]['BA0']) for t in ts],color='.3',ls='--',label='neutral')
  ax.set(title=names[mod]+' / '+rd,ylim=(0,1),ylabel='Balanced accuracy');ax.grid(alpha=.2)
axs[-1,0].set_xlabel('Score threshold (nats)');axs[-1,1].set_xlabel('Score threshold (nats)');axs[0,1].legend()
fig.savefig(ROOT/'threshold_curves.png',dpi=180);fig.savefig(ROOT/'threshold_curves.pdf');plt.close(fig)
print('wrote CORE_RESULTS and 3 figure pairs')
