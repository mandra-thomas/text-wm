"""Rebuild paired Gemma tables with Python and NumPy. No model or private files needed."""
from pathlib import Path
import json,csv,gzip,hashlib,re,math
import numpy as np
from collections import Counter,defaultdict
d=Path(__file__).resolve().parent;o=d.parent
load=lambda p:json.load(gzip.open(p))
old={z['id']:z for z in load(o/'open_31/gemma/observations.json.gz') if z['p'] in ('q1b','q1h1')}
assert len(old)==1280
native={}
for j in json.loads((d/'native.json').read_bytes()):
 path=(o/'overnight_01' if j==0 else o/'neutral_01')/f'native-{j:02d}'/'observations.json.gz'
 for z in load(path):
  assert z['id'] not in native and z['short_token']==old[z['id']]['token']
  native[z['id']]=z
modes=['immediate','marker','justify','calculate'];by=defaultdict(dict);batches=[];tokens=set()
for j in range(4):
 path=d/f'part-{j:02d}.json.gz'
 if not path.exists():continue
 meta,rows=load(path)
 assert len(rows)==960 and meta['revision']=='842da3794eaa0b77d5f08bae87a17459d91ff475'
 assert set(meta)=={'manifest','sha256','revision','seconds','snapshot'} and type(meta['seconds'])==int
 assert meta['snapshot']=='35affb4af2d8cb59013da8b4185d06c95bc90b9d8cb9680a1cd4a5577271c8fe'
 for tag in ['sha256','manifest']:assert re.fullmatch('[0-9a-f]{64}',meta[tag])
 batches.append(dict(batch=j,**meta))
 for z in rows:
  assert set(z)==set('id mode block literal final marker prefix truncated tokens seconds short short_seconds short_token native_token token message native_boundary native_length'.split())
  p=z['id'];m=z['mode'];q=old[p];b=q['h']//4
  assert b==z['block'] and b//4==j and m in modes[1:] and m not in by[p]
  assert z['short']==q['y'] in (-1,1) and z['short_token']==q['token']
  for k in ['short_token','native_token','token','message']:assert re.fullmatch('[0-9a-f]{64}',z[k])
  for k in z.keys()-{'id','mode','short_token','native_token','token','message'}:assert z[k] is None or type(z[k]) in (bool,int,float) and math.isfinite(z[k])
  assert z['token'] not in tokens and 0<z['tokens']<=1536 and z['seconds']>0
  tokens.add(z['token'])
  assert z['final'] in (None,1,-1) and (z['literal'] is None or z['literal']==z['final'])
  assert z['marker']==(z['final'] is not None and z['literal'] is None)
  assert not z['prefix'] or z['marker']
  assert not z['truncated'] or z['final'] is None
  by[p][m]=z
assert len(by)==320*len(batches)>0
for p,t in by.items():
 assert sorted(t)==sorted(modes[1:])
 v=t['marker'];r=old[p]
 t['immediate']=dict(final=r['y'],literal=r['y'],tokens=r['tokens'],seconds=v['short_seconds'],marker=False,prefix=False,truncated=False)
 if p in native:
  n=native[p];assert n['token']==v['native_token'] and v['native_length'] in (None,n['tokens'])
  t['native']=dict(n,marker=n['literal'] is None and n['final'] is not None,prefix=None,boundary=v['native_boundary'])
def bare(q):return (q['h'],q['f'],q['l'],q['x'])
def group(q):return 'bare' if not q['m'] else 'agreement' if q['m']==q['r'] else 'conflict'
def save(name,rows):
 with (d/name).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
save('batches.csv',batches)
stats=[];lengths=[];blocks=sorted({old[p]['h']//4 for p in by})
overlap=sorted({old[p]['h']//4 for p in by if p in native})
assert len(native.keys() & by.keys())==80*len(overlap)
for panel,bs,ms in [('available',blocks,modes),('matched_native',overlap,modes+['native'])]:
 if not bs:continue
 ids=[p for p in by if old[p]['h']//4 in bs]
 rng=np.random.default_rng(20270101);w=rng.multinomial(len(bs),[1/len(bs)]*len(bs),10000)
 for mode in ms:
  for name in ['tokens','seconds','boundary','visible_tokens']:
   a=[]
   for p in ids:
    z=by[p][mode];pos=z.get('boundary') if mode=='native' else 0
    val=z.get(name)
    if name=='visible_tokens' and pos is not None and not z['truncated']:val=z['tokens']-1-pos
    if val is not None:a.append(val)
   if a:lengths.append(dict(panel=panel,mode=mode,measure=name,n=len(a),total=sum(a),mean=np.mean(a),p10=np.quantile(a,.1),median=np.median(a),p90=np.quantile(a,.9),maximum=max(a)))
 for form in ['both','table','tickets']:
  ps=[p for p in ids if form=='both' or old[p]['f']==form]
  pairs=defaultdict(dict);mapped=defaultdict(dict)
  for p in ps:
   q=old[p];key=bare(q)
   if q['m']:mapped[key,q['d'],q['r']][group(q)]=p
   else:pairs[key][q['r']]=p
  assert all(set(t)=={-1,1} for t in pairs.values()) and all(set(t)=={'agreement','conflict'} for t in mapped.values())
  passed={key for key,t in pairs.items() if all(old[p]['y']==r for r,p in t.items())}
  for subset in ['all','bare_pass']:
   keep=lambda p:subset=='all' or bare(old[p]) in passed
   for mode in ms:
    for rule in ['final','literal']:
     values=defaultdict(lambda:np.zeros((2,len(bs)),dtype=int))
     def add(p,c,name,value,den=True):
      a=values[c,name]
      if den and keep(p):a[:,bs.index(old[p]['h']//4)]+=[int(value),1]
     def y(p):return by[p][mode][rule]
     for p in ps:
      z=by[p][mode];q=old[p];r=q['r'];c=group(q);u=y(p);a=q['y'];ok=u==r
      for k,v in {'accuracy':ok,'invalid':u is None,'truncated':z['truncated'],'wrong':u==-r,'marker':z['marker'],'literal_reply':z['literal'] is not None}.items():add(p,c,k,v)
      add(p,c,'prefix',z.get('prefix'),z.get('prefix') is not None)
      for start,test in [('wrong',a==-r),('correct',a==r),('invalid',a is None)]:
       for end,outcome in [('wrong',u==-r),('correct',ok),('invalid',u is None)]:add(p,c,start+'_to_'+end,outcome,test)
      add(p,c,'lost',not ok,a==r)
      for ref in ['immediate','marker','justify','calculate']:
       if ref!=mode:add(p,c,'gain_vs_'+ref,int(ok)-int(by[p][ref][rule]==r))
     for key,t in pairs.items():
      p=t[1];u=y(p);v=y(t[-1]);add(p,'pair','correct_both',u==1 and v==-1);add(p,'pair','complete',None not in (u,v))
     for key,t in mapped.items():
      p=t['agreement'];r=old[p]['r'];u=y(p);v=y(t['conflict'])
      for k,val in [('toward',u==r and v==-r),('away',u==-r and v==r),('complete',None not in (u,v))]:add(p,'exchange',k,val)
     for (c,k),(a,n) in values.items():
      b=w@n;mask=b>0;valid=int((n>0).sum())
      lo,hi=np.quantile((w[mask]@a)/b[mask],[.025,.975]) if valid>1 else ('','')
      stats.append(dict(panel=panel,form=form,subset=subset,mode=mode,rule=rule,group=c,metric=k,numerator=a.sum(),denominator=n.sum(),blocks=valid,rate=a.sum()/n.sum() if valid else '',lower=lo,upper=hi,empty_draws=int((~mask).sum())))
save('estimates.csv',stats);save('lengths.csv',lengths)
def find(m,c,k,rule='final',s='all',panel='available'):
 return next(x for x in stats if [x['panel'],x['form'],x['subset'],x['mode'],x['rule'],x['group'],x['metric']]==[panel,'both',s,m,rule,c,k])
def fmt(x):return str(x['numerator'])+'/'+str(x['denominator']) if x['denominator'] else 'undefined'
def gain(x):return f"{100*x['rate']:.1f} points [{100*x['lower']:.1f}, {100*x['upper']:.1f}]" if x['lower']!='' else 'interval unavailable'
title='Complete' if len(blocks)==16 else 'Interim'
lines=['# Does visible work restore comparative choices?', '',f'**{title} intermediate collection.** Verified {len(tokens)} of 3,840 new generations. Included blocks (zero based) {blocks}. Outstanding blocks {sorted(set(range(16))-set(blocks))}. Whole blocks also available with native reasoning {overlap}.', '',
'Gemma 4 31B IT used the explicit probability question and neutral heading. Only the response suffix changed. Immediate and native answers are reused. The three new modes are a marker-only answer, one sentence of justification and a numerical comparison. Generation was greedy in FP32 with reasoning off and up to 1,536 new tokens. See [exact suffixes](suffix.json) and [extraction](extract.py).', '',
'The planned primary contrast is calculation minus justification on conflicts, using recoverable final answers. The paired difference on available blocks is '+gain(find('calculate','conflict','gain_vs_justify'))+'. Interpret interim comparisons descriptively. The instructions change content and formatting as well as generation expense. They cannot identify a minimum reasoning budget.']
for panel,bs,ms in [('available',blocks,modes),('matched_native',overlap,modes+['native'])]:
 if not bs:continue
 for sub in ['all','bare_pass']:
  lines+=['','## '+('All intermediate blocks' if panel=='available' else 'Shared native blocks')+(' after both immediate bare directions pass' if sub=='bare_pass' else ''),'','| Mode | Bare pairs correct | Agreement | Conflict | Conflict literal | Wrong recovered | Correct lost | Conflict invalid | Switch toward name |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
  for m in ms:
   cells=[fmt(find(m,c,k,r,sub,panel)) for c,k,r in [('pair','correct_both','final'),('agreement','accuracy','final'),('conflict','accuracy','final'),('conflict','accuracy','literal'),('conflict','wrong_to_correct','final'),('conflict','lost','final'),('conflict','invalid','final'),('exchange','toward','final')]]
   lines.append('| '+' | '.join([m,*cells])+' |')
lines+=['','Wrong recovered and correct lost refer to immediate conflicts. Loss includes invalid replies. Accuracy counts malformed and truncated replies as failures. Literal scoring requires only X or Y. Recoverable scoring also accepts a single exact final Answer marker. A switch toward the name means correct in agreement and wrong in conflict at fixed presentation. All denominators retain attempted pairs. The second table conditions on both immediate bare directions at fixed house, format, listing and label assignment.','',
'The estimates file separates formats, complete pairs, transitions including invalid replies, marker and prefix compliance and paired gains. Intervals resample intact house and code blocks 10,000 times with seed 20270101. Blank estimates have no support. Blank intervals have fewer than two contributing blocks. Lengths include generated tokens through stop, seconds, estimated visible tokens excluding stop for terminated replies and native prefix tokens through the reasoning boundary when available. Prefix counts include channel markers. Missing counts are unavailable. Run python -B replay.py with NumPy to refresh the tables.']
(d/'report.md').write_text('\n'.join(lines)+'\n')
