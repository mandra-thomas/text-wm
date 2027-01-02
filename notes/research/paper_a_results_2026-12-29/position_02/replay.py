"""Replay position contrasts and score the published predictions. No refitting."""
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import importlib.util,sys,json,itertools,csv,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import archive,features,condition,direction,save,load,adapt
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
R=D.parent
def read(p):return json.loads(p.read_bytes())
@lru_cache(None)
def weights(n):
 return np.random.default_rng(270102).multinomial(n,[1/n]*n,10000)
def interval(z):
 if not len(z):return dict(estimate='',low='',high='')
 v=np.asarray(z,float)
 a,b=np.quantile(weights(len(v))@v/len(v),[.025,.975]) if len(v)>1 else ('','')
 return dict(estimate=float(v.mean()),low=a,high=b)
def frac(v):return sum(v)/len(v) if len(v) else ''
conditions=['bare','filler','unrelated','agreement','conflict']
models={'ol':'OLMo 3.1 32B','gemma':'Gemma 4 31B','qwen':'Qwen3.8 27B','ms':'Mistral Small 3.2 24B'}
def groups(vs,key):
 z=defaultdict(list)
 for v in vs:z[key(v)].append(v)
 return z
def pos(v):return v['l']*direction(v)
def ok(v):return int(v['y']==direction(v))
def position_pairs(rows):
 pairs={}
 for v in rows:
    key=tuple(v[k] for k in 'block a b s w p x d m'.split())
    p=pos(v)
    assert p not in pairs.setdefault(key,{}),(key,p,v)
    pairs[key][p]=v
 assert all(len(v)==2 for v in pairs.values())
 return [(z[1],z[-1]) for z in pairs.values()]
def tallies(pairs):
 t=Counter()
 for a,b in pairs:
    for name,v in [('first',a),('second',b)]:
        t[name]+=ok(v)
        t[name+'_invalid']+=int(v['y'] is None)
        t[name+'_truncated']+=int(v['kind']=='truncated')
    label='incomplete' if a['y'] is None or b['y'] is None else ['neither','gain','loss','both'][2*ok(a)+ok(b)]
    t[label]+=1
 return dict(pairs=len(pairs),**{k:t[k] for k in 'first second loss gain both neither incomplete first_invalid second_invalid first_truncated second_truncated'.split()})
scenario=[];panels=[];summary=[];changes=[];strata=[];estimates={};checks=[]
def analyze(study,model,display,rows):
 tag=dict(study=study,model=model,display=display)
 bs=groups(rows,lambda v:v['block']);vals={};good=[];tables={}
 for h,z in sorted(bs.items()):
    t={c:tallies(position_pairs(s)) for c,s in groups(z,condition).items()}
    assert 'conflict' in t and 'unrelated' in t
    effects={c:(a['first']-a['second'])/a['pairs'] for c,a in t.items()}
    strict=all(c in t and t[c]['first']==t[c]['second']==t[c]['pairs'] for c in conditions[:3])
    if strict:good.append(h)
    vals[h]=effects['conflict']-effects['unrelated'];tables[h]=t
    scenario.append(dict(**tag,house=h,strict=int(strict),interaction=vals[h],**effects,**{'conflict_'+k:v for k,v in t['conflict'].items()}))
 estimates[study,model,display]=vals
 for subset,ids in [('all',sorted(bs)),('strict',good)]:
    z=[vals[h] for h in ids]
    summary.append(dict(**tag,subset=subset,n=len(ids),positive=sum(q>0 for q in z),zero=z.count(0),negative=sum(q<0 for q in z),minimum=min(z,default=''),maximum=max(z,default=''),**interval(z)))
    if not ids:continue
    for c in conditions:
        if c not in tables[ids[0]]:continue
        a=[tables[h][c] for h in ids]
        assert len(set(t['pairs'] for t in a))==1
        panels.append(dict(**tag,subset=subset,condition=c,**{k:sum(t[k] for t in a) for k in a[0]},**interval([(t['first']-t['second'])/t['pairs'] for t in a])))
 if study not in ('archive','fresh','earlier_qwen'):return
 for label,key in [('direction',direction),('A_is_X',lambda v:v['x']),('better_is_X',lambda v:v['x']*direction(v)),('A_defined_first',lambda v:v['d']),('better_defined_first',lambda v:v['d']*direction(v)),('joint',lambda v:(direction(v),v['x'],v['d']))]:
    for value,rs in sorted(groups([v for v in rows if condition(v) in ('conflict','unrelated')],key).items()):
        t=groups(rs,condition);cc=tallies(position_pairs(t['conflict']));u=tallies(position_pairs(t['unrelated']))
        iv=[]
        for h,block in sorted(groups(rs,lambda v:v['block']).items()):
            iv.append(sum(sign*frac([pos(v)*ok(v)*2 for v in block if condition(v)==c]) for c,sign in [('conflict',1),('unrelated',-1)]))
        strata.append(dict(**tag,factor=label,level=str(value),**cc,unrelated_first=u['first'],unrelated_second=u['second'],unrelated_pairs=u['pairs'],**interval(iv)))
def contrast(study,m,title,terms):
 z=[(a,estimates[study,m,k]) for k,a in terms]
 assert all(set(t)==set(z[0][1]) for a,t in z)
 vals=[sum(a*t[h] for a,t in z) for h in sorted(z[0][1])]
 changes.append(dict(study=study,model=m,contrast=title,n=len(vals),**interval(vals)))
def audit():
 z={v['token']:v for v in read(D/'decoding.json')}
 meta,r=load(R/'cross_family_02/part-13.json.gz')
 assert len(z)==len(r)==len({v['token'] for v in r})==1280 and meta['greedy']
 for v in r:
    a=z[v['token']]
    assert v['kind']=='literal' and v['y']==v['x']*(1 if a['letter']=='X' else -1)
    assert a['letter']==('X' if a['xy_gap']>=0 else 'Y')
 for c,vs in sorted(groups([adapt(v,1) for v in r],condition).items()):
    count=Counter()
    for v in vs:
        a=z[v['token']]
        if a['xy_gap']==0:count['ties']+=1
        for k,val in [('observed',ok(v)),('half',.5 if a['xy_gap']==0 else ok(v)),('lower',int((pos(v)==-1)==(c=='conflict')) if a['xy_gap']==0 else ok(v)),('upper',int((pos(v)==1)==(c=='conflict')) if a['xy_gap']==0 else ok(v))]:
            count[k]+=pos(v)*val
    checks.append(dict(condition=c,n=len(vs),ties=count['ties'],**{k:count[k]*2/len(vs) for k in ['observed','half','lower','upper']}))
def supplemental():
 spec=importlib.util.spec_from_file_location('prior',R/'strict_01/replay.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def split(study,m,rows):
    for fmt,rs in groups(rows,lambda v:v['f']).items():
        z=[adapt(dict(v,kind=v.get('kind','literal' if v['y'] is not None else 'unresolved')),0) for v in rs]
        if {'u','h1'}<={v['p'] for v in z}:analyze(study,m,fmt,z)
 for m,s,mode,rs in mod.sources():
    if mode=='immediate' and s=='original':
        split('pickup_probability',m,[v for v in rs if v['p'] in ('q1b','q1h1','q1u','q1f')])
    if m=='DeepSeek-V4-Pro':break
 split('fresh_pickup','gemma',mod.obs('fresh_controls_02'))
 for p in sorted((R/'strict_replication_01').glob('part-*.json.gz')):
    h,rs=load(p)
    if h['question']!='q4':continue
    if h['model']=='gemma':rs.extend(v for v in mod.obs('overnight_01/wording') if v['p'].startswith('q4') and v['f']=='table')
    split('confidence',h['model'],rs)
 strength=[]
 for f in sorted((R/'strength_choices_01').glob('part-*.json.gz')):
    _,rs=load(f)
    for v in rs:
        if v['den']!=1000 or v['q']<=500:continue
        strength.append(dict(v,p='q1b' if not v['d'] else 'q1h1' if v['m'] else 'q1u',perm=v['u']))
 for q,rs in sorted(groups(strength,lambda v:v['q']).items()):split('pickup_per_1000_'+str(q),'gemma',rs)
def frozen():
 t={}
 for name in ['predictions','held_out']:
    for v in csv.DictReader((D/(name+'.csv')).open()):
        k=(v.pop('model'),int(v.pop('fold')),tuple(int(v.pop(q)) for q in 'g a b l x m d'.split()))
        assert k not in t
        t[k]={j:float(x) for j,x in v.items()}
 assert len(t)==9856
 return t
scores=[];losses=[];perhouse=[]
def evaluate(forecasts,study,m,d,rows):
 h=np.array([v['block'] for v in rows]);ids=sorted(set(h));masks={b:h==b for b in ids}
 valid=np.array([v['y'] is not None for v in rows])
 y=np.array([int(v['y']==1) for v in rows])
 r=np.array([direction(v) for v in rows]);p=np.array([pos(v) for v in rows])
 c=np.array([condition(v) for v in rows]);hit=np.array([ok(v) for v in rows])
 cols=defaultdict(list)
 for v in rows:
    k=features(v);fold=v['block'] if study=='archive' else -1
    for name,z in forecasts[m,fold,k].items():cols[name].append(z)
    for other in models:
        if other!=m:cols['from_'+other].append(forecasts[other,fold,k]['by_display'])
    for name,sign in [('evidence',direction(v)),('first',v['l']),('X',v['x']),('target_or_evidence',k[-2] or direction(v))]:cols['rule_'+name].append(int(sign==1))
 tag=dict(study=study,model=m,display=d)
 ll={}
 def mean(a,mask):return float(np.mean(a[mask])) if mask.any() else ''
 def interaction(a,mask):
    z=[mean(a,mask & (c==q) & (p==i)) for q in ('conflict','unrelated') for i in [1,-1]]
    if '' in z:return ''
    return z[0]-z[1]-z[2]+z[3]
 for method,values in cols.items():
    prob=np.array(values);expected=np.where(r==1,prob,1-prob)
    rule=method.startswith('rule_')
    if not rule:
        assert np.all((prob>0)&(prob<1))
        ll[method]=-np.log(np.where(y,prob,1-prob))
    brier=(prob-y)**2;acc=np.where(prob==.5,.5,((prob>.5)==y).astype(float))
    for sub,mask in [('all',valid),('conflict',valid & (c=='conflict'))]:
        if sub=='all' and method=='without_conflict':continue
        a=mask & (c=='conflict') & (p==1);b=mask & (c=='conflict') & (p==-1)
        scores.append(dict(**tag,method=method,subset=sub,houses=len(ids),valid=int(mask.sum()),log_loss='' if rule else mean(ll[method],mask),brier=mean(brier,mask),choice_accuracy=mean(acc,mask),
                       observed_first=mean(hit,a),observed_second=mean(hit,b),predicted_first=mean(expected,a),predicted_second=mean(expected,b),hard_first=mean(acc,a),hard_second=mean(acc,b),
                       observed_I=interaction(hit,mask),predicted_I=interaction(expected,mask)))
    for b,mask in masks.items():
        cm=mask & valid
        if method=='without_conflict':cm=cm & (c=='conflict')
        perhouse.append(dict(**tag,house=b,method=method,n=int(cm.sum()),log_loss='' if rule else mean(ll[method],cm),brier=mean(brier,cm),accuracy=mean(acc,cm),observed_I=interaction(hit,cm),predicted_I=interaction(expected,cm)))
 for a,b in [('explicit','additive'),('by_display_explicit','by_display'),('by_display','additive'),('by_display','direction'),('without_conflict','by_display')]:
    for sub,mask in [('all',valid),('conflict',valid & (c=='conflict'))]:
        if a=='without_conflict' and sub=='all':continue
        q=ll[a]-ll[b]
        counts=np.array([[q[k & mask].sum(),(k & mask).sum()] for k in masks.values()])
        z,n=(weights(len(ids))@counts).T
        vals=z[n>0]/n[n>0]
        low,high=np.quantile(vals,[.025,.975]) if (counts[:,1]>0).sum()>1 and len(vals) else ('','')
        losses.append(dict(**tag,subset=sub,contrast=a+' minus '+b,estimate=mean(q,mask),low=low,high=high,empty=10000-len(vals)))
def verify_ol():
 a=[z for z in scenario if (z['study'],z['model'],z['display'])==('archive','ol','code')]
 assert len(a)==16 and all(z['interaction']>0 for z in a)
 x=np.array([v['interaction']*16 for v in a])
 assert np.all(x==x.astype(int))
 base=np.bincount(x.astype(int))/16;dist=[1.]
 for _ in range(16):dist=np.convolve(dist,base)
 assert np.allclose(np.searchsorted(np.cumsum(dist),[.025,.975])/256,[151/256,203/256])
 for t in panels:
    if t['study']=='archive' and t['model']=='ol' and t['display']=='code' and t['condition']=='conflict':
        if t['subset']=='all':assert [t[k] for k in ['loss','gain','both','neither']]==[96,0,18,14]
        else:assert [t[k] for k in ['first','second','pairs']]==[66,6,72]
def main():
 pred=frozen()
 def process(s,m,d,z):
    analyze(s,m,d,z)
    if s!='earlier_qwen':evaluate(pred,s,m,d,z)
 def both(s,m,z):
    for g,d in enumerate(('state','code')):process(s,m,d,[v for v in z if v['g']==g])
    contrast(s,m,'code minus state',[('code',1),('state',-1)])
 for m,z in archive(R):both('archive',m,z)
 audit();verify_ol();supplemental()
 u=[adapt(v,1) for v in load(R/'fresh_confirmation_02/part-00.json.gz')[1]]
 batches=defaultdict(list);inv=read(R/'display_02/inventory.json')
 for f in sorted((R/'display_02').glob('part-*.json.gz')):
    h,rs=load(f);i=h['part'];a=inv[i]
    assert hashlib.sha256(json.dumps([r['token'] for r in rs]).encode()).hexdigest()==a['ordered_tokens']
    assert h['checkpoint']==a['model'] and len(rs)==a['count'] and h['manifest']==a['manifest']
    batches[a['study'],h['model']].extend(rs)
 if not batches.get(('back','qwen')):analyze('earlier_qwen','qwen','code',u)
 for (s,m),z in sorted(batches.items()):
    if s=='new':both('fresh',m,z)
    if s=='back':both('earlier_qwen',m,z+u)
    if s=='rates':
        for (a,b),rows in sorted(groups(z,lambda v:(v['a'],v['b'])).items()):
            both(f'rate_{a}_{b}',m,rows)
        for name,rows in sorted(groups(z,lambda v:'symmetric' if v['a']+v['b']==20 else 'shortcut_right' if (v['a']>10)==(v['a']>v['b']) else 'shortcut_wrong').items()):
            both('pilot_'+name,m,rows)
    if s=='factor':
        for (g,w),rows in sorted(groups(z,lambda v:(v['g'],v['w'])).items()):
            process('factor',m,str(g)+str(w),rows)
        contrast('factor',m,'code minus state',[('10',.5),('11',.5),('00',-.5),('01',-.5)])
        contrast('factor',m,'explicit minus generic',[('01',.5),('11',.5),('00',-.5),('10',-.5)])
        contrast('factor',m,'difference in grouping effects, explicit minus generic',[('11',1),('01',-1),('10',-1),('00',1)])
 for name,z in [('houses',scenario),('positions',panels),('interaction',summary),('display',changes),('strata',strata),('ties',checks),('prediction_scores',scores),('loss_differences',losses),('house_predictions',perhouse)]:save(D/(name+'.csv'),z)
 report()
def report():
 def pct(x):return f'{100*x:.1f}' if x!='' else 'unavailable'
 def ci(t):return pct(t['estimate'])+(f" [{pct(t['low'])}, {pct(t['high'])}]" if t['low']!='' else '')
 def line(v):return '| '+' | '.join(map(str,v))+' |'
 def which(t,s,m,d,sub='all'):return (t['study'],t['model'],t['display'],t.get('subset','all'))==(s,m,d,sub)
 def positions(s,m,d,sub='all'):return {v['condition']:v for v in panels if which(v,s,m,d,sub)}
 def get(s,m,d,sub='all'):return next(v for v in summary if which(v,s,m,d,sub))
 def pair(t,k):return f"{t[k]}/{t['pairs']}"
 def score(s,m,d,k,sub='all'):return next(t for t in scores if which(t,s,m,d,sub) and t['method']==k)
 def delta(s,m,d):return next(t for t in losses if which(t,s,m,d) and t['contrast']=='by_display_explicit minus by_display')
 def gap(t):
    return f"{t['estimate']:.4f} [{t['low']:.4f}, {t['high']:.4f}]" if t['low']!='' else 'unavailable'
 def overview(s):
    text=['| Checkpoint | Houses | State grouping | Code grouping | Code minus state |','|---|---:|---:|---:|---:|']
    for t in changes:
        if t['study']!=s:continue
        m=t['model']
        text.append(line([models[m],t['n'],ci(get(s,m,'state')),ci(get(s,m,'code')),ci(t)]))
    return text+['']
 def olmo(s):
    rows=positions(s,'ol','code');t=get(s,'ol','code');h=rows['conflict']
    z=['| Code-grouped condition | Better code first | Better code second | First minus second |','|---|---:|---:|---:|']
    for c in conditions:
        v=rows[c];z.append(line([c.title(),pair(v,'first'),pair(v,'second'),ci(v)]))
    z+=['',f"With conflict, moving the better code from first to second lost {h['loss']} correct answers and gained {h['gain']}. Both were correct in {h['both']} pairs and both wrong in {h['neither']}. Incomplete pairs numbered {h['incomplete']}. The conflict-specific difference was {ci(t)} points. It was positive in {t['positive']} of {t['n']} houses, zero in {t['zero']} and negative in {t['negative']}. House estimates ranged from {pct(t['minimum'])} to {pct(t['maximum'])} points.",'']
    sub=get(s,'ol','code','strict')
    if sub['n']:
        v=positions(s,'ol','code','strict')['conflict']
        z+=[f"In the {sub['n']} houses with every bare, filler and unrelated choice correct, conflict accuracy was {pair(v,'first')} versus {pair(v,'second')}. This performance-selected subset is secondary.",'']
    else:z+=['No houses passed every bare, filler and unrelated choice.','']
    return z
 def prediction(s):
    z=['| OLMo, code grouped | Log loss | Brier | Choice accuracy | Conflict first | Conflict second | Predicted interaction |','|---|---:|---:|---:|---:|---:|---:|']
    for k,label in [('direction','Evidence'),('position','Evidence, listing and letter'),('additive','Shared additive'),('explicit','Shared with conflict term'),('by_display','Display-specific additive'),('by_display_explicit','Display-specific with conflict term'),('opposite_display','Transfer from state grouping')]:
        t=score(s,'ol','code',k)
        z.append(line([label,f"{t['log_loss']:.4f}",f"{t['brier']:.4f}",*[pct(t[k]) for k in ['choice_accuracy','predicted_first','predicted_second','predicted_I']]]))
    t=score(s,'ol','code','without_conflict','conflict')
    z+=['',f"Adding a conflict term to the display-specific model changed mean log loss by {gap(delta(s,'ol','code'))} nats per choice. Negative favors the additional term. Training without conflict predicted {pct(t['predicted_first'])}% and {pct(t['predicted_second'])}% conflict accuracy with the better code first and second. Observed rates were {pct(t['observed_first'])}% and {pct(t['observed_second'])}%.",'']
    return z
 text=['# Does listing order matter more when the name conflicts with the evidence?','',
 'Each question asks which card provides stronger evidence that an object is in a box. The statistically better code can be listed first or second. We measure its accuracy advantage when listed first, then subtract the same advantage under unrelated definitions. Positive values indicate extra dependence on listing order during conflict. Effects and paired 95% house intervals are in percentage points. The display difference subtracts one interaction from another and can exceed 100 points.','',
 'The [analysis plan](plan.md) and [predictions](predictions.csv) were frozen after acquisition began and before the analyst examined new outcomes. The original 16 houses informed the question. Earlier Qwen materials and four-house pilots are separate.','',
 '## Independent confirmation','']
 fresh=[t['model'] for t in changes if t['study']=='fresh']
 if 'ol' in fresh:
    t=get('fresh','ol','code');assert t['n']==32
    text+=[('The 32-house OLMo confirmation met the positive lower-bound criterion.' if t['low']>0 else 'The 32-house OLMo confirmation did not meet the positive lower-bound criterion.'),'']+olmo('fresh')
 else:text+=['The 32-house OLMo endpoint is pending. No partial journal contributes to this decision.','']
 if fresh:text+=['Verified samples follow. A 16-house result for Gemma or Qwen is interim. Mistral has 16 planned houses.','']+overview('fresh')
 if 'ol' in fresh:text+=['### Independent predictions','','Conflict columns are mean predicted probabilities of being correct, expressed as percentages. Choice accuracy is the percentage of hard predictions matching completed choices.','']+prediction('fresh')
 text+=['## Retrospective comparison on 16 houses','']+overview('archive')+olmo('archive')
 text+=['The direction reversed for OLMo. Under state grouping, unrelated accuracy depended strongly on listing order while conflict accuracy was near the floor in either position. Under code grouping, unrelated accuracy was high in both positions and conflict accuracy depended strongly on position. The display change bundled grouping, wording, length and position.','',
 'The interaction was positive in all eight combinations of statistical direction, answer assignment and dictionary order, ranging from 56.2 to 87.5 points. Each code pair belongs to one house, so code-specific and house-specific differences cannot be separated. All 1,280 prompts had distinct token hashes and valid terminated answers. Eleven first-token X/Y ties favored X, including six conflicts. Even resolving every tie to minimize the interaction leaves 64.1 points. An exact convolution of the empirical house bootstrap gives the same 59.0–79.3 interval as the seeded simulation.','',
 '## Holding out one original house and code pair at a time','','The fitted models predict the probability of choosing code A. Conflict columns average predicted probabilities of answering correctly, expressed as percentages. Choice accuracy measures agreement with actual choices. Smaller log loss and Brier scores indicate better predictions.','']+prediction('archive')
 text+=['Allowing the additive weights to vary by display captured much of the observed interaction. The explicit conflict term predicted its magnitude more closely. The paired loss interval includes zero. These development comparisons do not establish that the extra term is needed or that the model internally combines cues in this way.','']
 if any(t['study']=='factor' or t['study'].startswith('pilot_') for t in summary):
    text+=['## Four-house transfer pilots','','The grouping pilot changes the order of labeled triples within common wording. The rate pilot breaks the shortcut of choosing the larger occupied count. The rows below summarize conflict-specific positional dependence. These are exploratory treatments on reused houses.','','| Model | Study | Display | Interaction |','|---|---|---|---:|']
    for t in summary:
        if t['subset']=='all' and (t['study']=='factor' or t['study'].startswith('pilot_')):
            desc={'00':'State, generic','01':'State, explicit','10':'Code, generic','11':'Code, explicit'}.get(t['display'],t['display'])
            text.append(line([models[t['model']],t['study'].replace('pilot_','').replace('_',' '),desc,ci(t)]))
    text+=['']
 text+=['## Reproduction','','See [methods](methods.md), [position counts and transitions](positions.csv), [interactions](interaction.csv), [display differences](display.csv), [individual houses](houses.csv), [counterbalancing](strata.csv), [tie sensitivity](ties.csv), [predictions and heuristics](prediction_scores.csv), [paired loss differences](loss_differences.csv) and [house predictions](house_predictions.csv). The tables include other available questions and formats separately.']
 (D/'report.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
