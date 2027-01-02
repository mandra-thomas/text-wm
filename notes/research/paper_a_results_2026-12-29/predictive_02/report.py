"""Create the short evidence matrix after replay.py."""
import csv
from pathlib import Path
D=Path(__file__).resolve().parent
def load(s):
 with (D/(s+'.csv')).open() as f:return list(csv.DictReader(f))
def pct(u):return '—' if u in ('',None) else f'{100*float(u):.1f}'
def row(*a):lines.append('| '+' | '.join(map(str,a))+' |')
M=dict(gemma='Gemma 4 31B',qwen='Qwen3.8 27B',ol='OLMo 3.1 32B',ms='Mistral Small 3.2 24B',ll='Llama 3.3 70B',ds='DeepSeek-V4-Pro',pool='Four sources pooled')
def select(z,**kw):return [v for v in z if all(v[k]==s for k,s in kw.items())]
def one(z,**kw):
 a=select(z,**kw);assert len(a)==1,kw
 return a[0]
F=load('expected');C=load('changes');A=load('availability');T=load('matrix');S=load('scores');H=load('paired')
lines=['''# Which features predict choices across models?

The same evidence can be presented by state or by code. We test whether the fitted preference for the code naming the requested object and the influence of listing order travel together across models. The test outcome is a completed X or Y choice. Predicting a model's answer and giving the statistically correct answer are different tasks.

## Evidence by checkpoint

The first four rows use fresh presence scenarios. Target rows keep original and fresh scenarios separate. The three accuracy columns are percentages for the code-grouped question. The position effect is the first-listing advantage during conflict minus that advantage with unrelated definitions. Reduction is the state-grouped interference penalty minus its code-grouped counterpart. Both are percentage points. The last column shows how often the archived OLMo fit predicts valid code-grouped choices. Descriptive task measures count invalids as errors. Missing cells have no usable observations.

| Model | Sample | Houses | Bare | Unrelated | Conflict | Extra position effect | Reduction | OLMo prediction agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|''']
for m in ['gemma','ol','qwen','ms','ll','ds']:
 for p in (['original','fresh'] if m in ['ds','ll'] else ['fresh']):
    views={r['display']:r for r in select(T,model=m,sample=p)}
    code=views.get('code',{});state=views.get('state',{})
    stage=p
    if m in ['ll','ds']:stage+=' / '+one(A,model=m,sample=p)['status']
    if m=='qwen' and int(code['blocks'])<32:stage+=' / interim'
    reduction=float(state['P'])-float(code['P']) if state.get('P') and code.get('P') and state['blocks']==code['blocks'] and 'partial' not in stage else None
    hit=select(S,model=m,sample=p,scope='all',display='code',predictor='ol_by_display',subset='all')
    row(M[m],stage,code.get('blocks','—'),*[pct(code.get(n)) for n in ['bare','unrelated','conflict','I']],pct(reduction),pct(hit[0]['hit_estimate']) if hit and 'partial' not in stage else '—')
lines.append('''
Target reductions are withheld from this summary until both matched panels are complete. Partial estimates remain in the detailed tables. Original Llama bare performance was known before this registration. Its pickup table (125 correct of 128) is a separate question. Original presence performance was 105 of 128 grouped by state and 127 of 128 grouped by code. [Per-display results](matrix.csv) include both presentations. [Counts](competence.csv) retain invalids. [Availability](availability.csv) includes unobserved contingent work. For Mistral the valid-only position effect differs slightly from the all-attempt estimate.

## Three levels of generalization

**New houses for the same model.** The frozen OLMo display-specific fit matched 2,381 of 2,560 code-grouped choices, including 439 of 512 conflicts. A retrospective rule predicts the first-listed code during conflict and follows evidence elsewhere. Its hard predictions differ from the fit on zero choices. Both miss the same 179 answers. The fitted interaction was 58.0 points and the observed interaction was 55.5. These hard choices cannot distinguish the two accounts.

The table reports paired changes in mean log loss on fresh houses. Negative values favor the first model. Each cell compares the checkpoint's own frozen models. Intervals resample scenarios and code pairs together.

| Model | Display | Separate minus shared additive | Explicit interaction minus separate additive |
|---|---|---:|---:|''')
for m in ['gemma','ol','qwen','ms']:
 for g in ['state','code']:
    def loss(l,r):
        v=one(H,model=m,sample='fresh',display=g,scope='all',subset='all',left=m+'_'+l,right=m+'_'+r)
        a,b,c=[float(v['loss_'+k]) for k in ['estimate','low','high']]
        return f'{a:.4f} [{b:.4f}, {c:.4f}]'
    row(M[m],g,loss('by_display','additive'),loss('by_display_explicit','by_display'))
lines.append('''
Separate display weights improve prediction on both presentations for Gemma and OLMo, and on the initial Qwen sample. Mistral shows a clearer gain on the state display. Adding an explicit conflict-by-listing term gives no consistent further gain on the code display.

**Different evidence.** In the independent OLMo rate test, the frozen display-specific predictor matched 59.6% of answers. Choosing the larger occupied count matched 934 of 1,024 (91.2%, 95% interval 89.3–93.1), compared with 810 for marginal frequency and 708 for correct evidence. On the 256 trials separating occupied count from marginal frequency, OLMo chose occupied 190 times and marginal 66 times. On the 256 separating occupied count from correct evidence, the split was 241 to 15. The earlier [plan](../transfer_02/plan.md) incorrectly described two rate orbits as separating occupied and marginal. Only the 16 and 8 orbit does so. We used the prespecified disagreement predicate. These 16 scenarios were outside the four-house rate pilot and previously saw complementary counts.

The pilot's full shortcut specification has rank nine for ten columns. The eight-column specification with evidence, both shortcuts, listing, letter, meaning, entry order and intercept has full rank. On the independent rate test it gave lower log loss (0.362) than the occupied-cue fit (0.401), but lower hard agreement (85.7% versus 91.2%). See the [existing rank checks](../transfer_02/rank.csv), [pilot-trained predictions](../transfer_02/predictions.csv) and [direct disagreement tests](disagreements.csv). Predicting choices from a count does not establish which computation occurred.

The following cells give correct bare answers among asymmetric trials, split by whether the occupied-count cue agrees with the statistically better code. See [all cue comparisons](rate_cues.csv). The independent challenge has a different mix of rates.

| Model | Sample | Display | Cue agrees | Cue opposes |
|---|---|---|---:|---:|''')
rates=load('rate_cues')
for m,p in [('ol','rates'),('ol','challenge'),('gemma','rates'),('qwen','rates'),('ds','rates')]:
 for g in (['code'] if p=='challenge' else ['state','code']):
    def rate(side):
        vs=select(rates,model=m,sample=p,display=g,cue='occupied',relation=side)
        return vs[0]['correct']+'/'+vs[0]['n'] if vs else '—'
    row(M[m],p,g,rate('agrees'),rate('opposes'))
lines.append('''
**Different checkpoints.** The large OLMo interaction did not transfer to Gemma. The new targets provide a prospective comparison of alternatives. The first five rows below apply to either target on the balanced original presence design. Adaptation uses 128 original bare choices per display. Values are predicted percentages or percentage points. They are forecasts, including when outcomes remain unavailable.

| Predictor | Code conflict accuracy | Code position effect | Penalty reduction | Change in position effect |
|---|---:|---:|---:|---:|''')
for m in [*list(M)[:4],'pool','ll','ds']:
 t=m if m in ('ds','ll') else 'll';s='adapted' if m in ('ll','ds') else m+'_by_display'
 z=select(F,model=t,sample='original',display='code',predictor=s);u=select(C,model=t,sample='original',predictor=s)
 if z and u:row(M[m]+(' bare adaptation' if s=='adapted' else ''),pct(z[0]['conflict']),pct(z[0]['I']),pct(u[0]['R']),pct(u[0]['J']))
lines.append('''
## Target prediction scores

Only observed comparisons are included. [Paired changes in absolute effect error](adaptation.csv) compare baseline adaptation with the original pool. Negative favors adaptation. The original and pickup rows below exclude bare calibration trials for every predictor. Fresh samples use all valid choices. A partial release may cover only some conditions. Log loss uses natural logarithms.

| Target | Sample | Display | Predictor | Valid | Agreement (%) | Conflict (%) | Log loss | Brier |
|---|---|---|---|---:|---:|---:|---:|---:|''')
count=0
for v in S:
 m,p,s=v['model'],v['sample'],v['predictor']
 if m not in ('ll','ds') or p not in ('fresh','original','pickup') or v['subset']!='all' or v['scope']!=('all' if p=='fresh' else 'nonbare') or not (s.endswith('_by_display') or s=='adapted'):continue
 b=select(S,**{k:v[k] for k in ['model','sample','display','predictor','scope']},subset='conflict')
 row(M[m],p+' / '+one(A,model=m,sample=p)['status'],v['display'],M.get(s.split('_')[0],'Bare adapted'),v['n'],pct(v['hit_estimate']),pct(b[0]['hit_estimate']) if b else '—',round(float(v['loss_estimate']),4),round(float(v['brier_estimate']),4));count+=1
if not count:lines[-2:]=['No new target dictionary comparisons are available in this release.']
lines.append('\n### Hosted repeat agreement\n')
reps=select(load('repeats'),condition='all') if 'condition' in load('repeats')[0] else []
for v in reps:lines.append(f"On the {v['display']} display, {v['same']} of {v['valid']} valid pairs agreed across draws ({v['paired']} pairs observed).")
if not reps:lines.append('No matched hosted repeats are available in this release. Empirical consistency will be reported separately from model prediction accuracy.')
lines.append('''
[Freeze receipt](freeze.json) · [Plan](plan.md) · [Methods and audit](methods.md) · [Expected effects](expected.csv) · [Cross-display forecasts](changes.csv) · [Predictive scores](scores.csv) · [Effect errors](effects.csv) · [Paired differences](paired.csv) · [Paired errors](paired_errors.csv) · [Repeat agreement](repeats.csv) · [Predictions on repeated items](repeat_predictions.csv)
''')
(D/'report.md').write_text('\n'.join(lines))
