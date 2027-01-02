"""Replay the paired analyses from the public numeric files. Requires Python 3.11+ and NumPy."""
import csv,json,gzip,hashlib,math,sys,importlib.util,itertools
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
D=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
R=D.parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj
fit=module('fit',R/'position_02/fit.py')
strict=module('strict',R/'strict_01/replay.py')
load=fit.load
out=defaultdict(list)
def emit(name,**row):out[name].append(row)
def group(rows,key):
    d=defaultdict(list)
    for r in rows:d[key(r)].append(r)
    return d
def sign(u):return int(u>0)-int(u<0)
def truth(r):return sign(r['a']-r['b'])
def cond(r):return fit.condition(r)
def ok(r):return int(truth(r)==r['y'])
def named(r):return r['m'] if r['p']=='h1' else 0
def pos(r):return truth(r)*r['l']
def heuristic(r):return r['l'] if cond(r)=='conflict' else truth(r)
def mean(x):
    vals=list(x)
    return sum(vals)/len(vals) if vals else None
@lru_cache(None)
def W(n):return np.random.default_rng(270102).multinomial(n,[1/n]*n,10000)/n
def ci(vals,adj=False):
    v=np.array(list(vals),float);n=len(v)
    z=dict(n=n,estimate=float(np.mean(v)) if n else None)
    if n>1:
        sims=W(n)@v
        z['low'],z['high']=np.quantile(sims,[.025,.975])
        if adj:z['family_low'],z['family_high']=np.quantile(sims,[.025/3,1-.025/3])
    return z
def cases(rs):
    return group(rs,lambda z:z['block'])
def valid(v):return v['y'] in (-1,1)
def rate(rs):return mean(map(ok,rs))
def single(rs):
    p=group(rs,cond);assert set(p)==set(('bare','filler','agreement','conflict','unrelated'))
    z={k:rate(v) for k,v in p.items()}
    z.update({k+'_gap':rate(r for r in v if pos(r)==1)-rate(r for r in v if pos(r)==-1) for k,v in p.items()})
    for k in ['bare','filler','unrelated']:z[k+'_penalty']=z[k]-z['conflict']
    z['interaction']=z['conflict_gap']-z['unrelated_gap']
    def key(r):return tuple(r[k] for k in ('a','b','l','x','d','s'))
    for code,prefix in [('h1','relevant'),('u','unrelated')]:
        c=Counter()
        for pair in group([v for v in rs if v['p']==code],key).values():
            assert len(pair)==2 and {v['m'] for v in pair}=={-1,1}
            a,b=[r['y'] for r in sorted(pair,key=lambda r:-r['m'])]
            c['unresolved' if None in (a,b) else 'unchanged' if a==b else 'toward' if a==1 else 'away']+=1
        for k in ['toward','away','unchanged','unresolved']:z[prefix+'_'+k]=c[k]/sum(c.values())
        z[prefix+'_any']=(c['toward']+c['away'])/sum(c.values())
    z['excess']=z['relevant_any']-z['unrelated_any']
    return z
def transitions(tag,rs):
    seq=group(rs,lambda r:tuple(r[k] for k in ['block','a','b','x','p','m','d','s']))
    strata=defaultdict(Counter)
    for key,pair in seq.items():
        assert len(pair)==2 and {pos(v) for v in pair}=={-1,1}
        u,v=sorted(pair,key=pos,reverse=True)
        def state(x):return 'invalid' if not valid(x) else 'correct' if ok(x) else 'wrong'
        for k,b in [('all','all'),('direction',truth(u)),('letter',u['x']),('order',u['d']),('block',u['block']),('crossed',(truth(u),u['x'],u['d']))]:
            c=strata[k,str(b),cond(u)]
            c[state(u)+'_to_'+state(v)]+=1;c['pairs']+=1;c['first']+=ok(u);c['second']+=ok(v)
    gaps={k:(c['first']-c['second'])/c['pairs'] for k,c in strata.items()}
    for (k,b,t),c in sorted(strata.items()):
        cells={i+'_to_'+j:c[i+'_to_'+j] for i,j in itertools.product(('correct','wrong','invalid'),repeat=2)}
        emit('transitions',**tag,split=k,level=b,condition=t,pairs=c['pairs'],first=c['first'],second=c['second'],gap=gaps[k,b,t],interaction=gaps[k,b,t]-gaps[k,b,'unrelated'] if t=='conflict' else None,**cells)
def panel(study,m,displays):
    vals={};ids={}
    for name,rs in displays.items():
        tag=dict(study=study,model=m,display=name)
        transitions(tag,rs)
        vals[name]={}
        for b,d in sorted(cases(rs).items()):
            assert len(d)==80
            z=single(d);vals[name][b]=z
            emit('houses',**tag,block=b,invalid=sum(not valid(r) for r in d),**z)
        ids[name]={'all':set(vals[name]),'qualified':{j for j,v in vals[name].items() if v['bare']==1},'strict':{j for j,v in vals[name].items() if v['bare']==v['filler']==v['unrelated']==1}}
    for subset in ['all','qualified','strict']:
        common=set.intersection(*(v[subset] for v in ids.values()))
        for name,rs in displays.items():
            for support,blocks in [('own',ids[name][subset]),('common',common)]:
                tag=dict(study=study,model=m,display=name,subset=subset,support=support)
                sel=[v for v in rs if v['block'] in blocks]
                for c in ['bare','filler','unrelated','agreement','conflict']:
                    z=[v for v in sel if cond(v)==c]
                    emit('accuracy',**tag,condition=c,blocks=len(blocks),attempts=len(z),valid=sum(map(valid,z)),correct=sum(map(ok,z)),accuracy=rate(z))
                for metric in next(iter(vals[name].values())):
                    adj=study=='confirmation' and m=='ll' and subset=='all' and name=='code' and metric in ['unrelated_penalty','interaction']
                    emit('effects',**tag,metric=metric,**ci([vals[name][i][metric] for i in sorted(blocks)],adj))
                for code in ['relevant','unrelated']:
                    nums={k:sum(round(vals[name][i][code+'_'+k]*16) for i in blocks) for k in ['toward','away','unchanged','unresolved']}
                    n=sum(nums.values());den=n-nums['unresolved'];num=nums['toward']+nums['away']
                    emit('exchanges',**tag,kind=code,pairs=n,**nums,any_all=num/n if n else None,any_resolved=num/den if den else None)
        if set(vals)=={'state','code'}:
            for metric in next(iter(vals['state'].values())):
                adj=study=='confirmation' and m=='ll' and subset=='all' and metric=='unrelated_penalty'
                emit('effects',study=study,model=m,display='state_minus_code',subset=subset,support='common',metric=metric,**ci([vals['state'][i][metric]-vals['code'][i][metric] for i in sorted(common)],adj))
def unpack():
    panels={};pilot={}
    for m,rs in fit.archive(R):panels['original',m]={g:[v for v in rs if v['g']==i] for i,g in enumerate(['state','code'])}
    for m,s,k,rs in strict.sources():
        if k!='immediate' or s!='original':continue
        t=[fit.adapt(dict(r,kind=r.get('kind','unknown')),0) for r in rs if r.get('f')=='table' and r.get('p') in ['q1b','q1f','q1h1','q1u']]
        if len(t)==1280:panels['pickup',m]={'pickup':t}
    for path in sorted((R/'display_02').glob('part-*.json.gz')):
        info,rs=load(path);m=info['model'];study=rs[0]['part']
        if study=='new':
            for v in rs:panels.setdefault(('confirmation',m),defaultdict(list))[['state','code'][v['g']]].append(v)
        if study in ['rates','factor','back']:pilot[study,m]=rs
    co=load(R/'fresh_confirmation_02/part-00.json.gz')[1]
    panels['earlier_fresh','qwen']={'code':[fit.adapt(v,1) for v in co]}
    if ('back','qwen') in pilot:panels['earlier_fresh','qwen']['state']=pilot.pop(('back','qwen'))
    ll=load(R/'ice_02/llama.json.gz')+load(R/'cross_family_02/part-16.json.gz')[1]
    lookup={r['token']:r for r in ll};assert len(lookup)==768
    bare=json.loads((D/'reuse.json').read_bytes())
    for r in bare:
        old=lookup[r['token']];r.update(y=old['y'],kind=old['kind'])
        assert old['h']//4==r['block'] and old['l']==r['l'] and old['r']==truth(r) and old['x']==r['x']
    for path in sorted(D.glob('part-*.json.gz')):
        info,rs=load(path);i=info['part'];inv=json.loads((D/'inventory.json').read_bytes())[i]
        assert info['manifest']==inv['manifest'] and info['snapshot']==inv['snapshot'] and info['revision']==inv['revision']
        frozen=load(D/f'manifest-{i:02d}.json.gz')
        assert len(rs)==len(frozen)==inv['count']
        for v,f in zip(rs,frozen):assert all(v[k]==x for k,x in f.items() if k!='message_digest')
        if i==0:
            rs=rs+bare
            panels['original','ll']={g:[v for v in rs if v['part']==p] for g,p in [('state','presence'),('code','simple')]}
            panels['pickup','ll']={'pickup':[v for v in rs if v['part']=='pickup']}
        if i==1:panels['confirmation','ll']={g:[v for v in rs if v['g']==j] for j,g in enumerate(['state','code'])}
        if i==2:pilot['challenge','ol']=rs
    return panels,pilot
def delta(rows,arr):
    # Probabilities of choosing A converted to expected accuracy.
    groups=defaultdict(list)
    for v,p in zip(rows,arr):
        groups[cond(v),pos(v)].append(p if truth(v)==1 else 1-p)
    def gap(k):
        if not all(groups[k,i] for i in [-1,1]):return None
        return mean(groups[k,1])-mean(groups[k,-1])
    gc,gu=gap('conflict'),gap('unrelated')
    return gc-gu if None not in (gc,gu) else None
def performance(tag,rows,probs,bycondition=False):
    probs=np.asarray(probs);labels=np.array([v['y']==1 for v in rows],float)
    validmask=np.array(list(map(valid,rows)))
    names=np.array(list(map(cond,rows)))
    for c in (['all','bare','filler','agreement','conflict','unrelated'] if bycondition else ['all','conflict']):
        mask=(names==c if c!='all' else np.ones(len(rows),bool)) & validmask
        if not mask.any():continue
        z=probs[mask];y=labels[mask];z=np.clip(z,1e-12,1-1e-12)
        vv=[rows[i] for i in np.flatnonzero(mask)]
        pred=delta(vv,z);obs=delta(vv,y)
        loss=-np.where(y==1,np.log(z),np.log1p(-z))
        emit('predictions',**tag,condition=c,n=len(vv),blocks=len(cases(vv)),log_loss=loss.mean(),brier=np.mean((y-z)**2),hard_accuracy=np.mean((z>=.5)==y),observed_I=obs,predicted_I=pred,absolute_error_I=abs(pred-obs) if pred is not None else None)
        if c=='all':
            for key,metric in [('log_loss',loss),('brier',(y-z)**2),('accuracy',((z>=.5)==y).astype(float))]:
                d=defaultdict(list)
                for v,t in zip(vv,metric):d[v['block']].append(t)
                emit('prediction_intervals',**tag,metric=key,**ci([mean(d[b]) for b in sorted(d)]))
def frozen(study,m,display,rs):
    tag=dict(study=study,model=m,display=display)
    for source in (['ol',m] if m in ('ms','gemma','qwen') else ['ol']):
        for method in ['by_display','without_conflict','opposite_display','by_display_explicit']:
            if study=='original' and source==m:continue
            pr=[forecasts[source,fit.features(v)][method] for v in rs]
            performance(dict(**tag,training='frozen_'+source,method=method),rs,pr,True)
            if method!='by_display' or source!='ol':continue
            for c in ['all','bare','filler','unrelated','agreement','conflict']:
                group2=[(r,p) for r,p in zip(rs,pr) if c=='all' or cond(r)==c]
                def compare(z):
                    return Counter(('both' if h==u==v['y'] else 'heuristic_only' if h==v['y'] else 'model_only' if u==v['y'] else 'neither') for v,p in z if valid(v) for h,u in [(heuristic(v),1 if p>=.5 else -1)])
                n=compare(group2);diff=n['heuristic_only']+n['model_only']
                per=defaultdict(list)
                for v,p in group2:
                    if valid(v):per[v['block']].append(int(heuristic(v)==v['y'])-int((1 if p>=.5 else -1)==v['y']))
                emit('errors',**tag,condition=c,attempts=len(group2),valid=sum(n.values()),heuristic=n['both']+n['heuristic_only'],additive=n['both']+n['model_only'],different=diff,**{k:n[k] for k in ['both','heuristic_only','model_only','neither']},**ci([mean(per[b]) for b in sorted(per)]))
def features(v):
    a,b=v['a'],v['b'];e=math.log(a*(20-b)/(b*(20-a)))/(2*math.log(9))
    return dict(one=1,E=e,r=truth(v),occ=sign(a-10),empty=sign(10-b),marg=sign(a+b-20),m=named(v),l=v['l'],x=v['x'],d=v['d'],conflict_first=v['l']*int(cond(v)=='conflict'))
def evaluate(train,test,tag,specs,cv=True):
    rows=[v for v in train if valid(v)]
    labels=np.array([v['y']==1 for v in rows],float)
    keys=list(features(rows[0]))
    A=np.array([list(features(v).values()) for v in rows]);B=np.array([list(features(v).values()) for v in test])
    now=np.array([v['block'] for v in rows]);future=np.array([v['block'] for v in test])
    for method,terms in specs.items():
        cols=[keys.index(n) for n in ('one '+terms).split()]
        X=A[:,cols];T=B[:,cols];rank=np.linalg.matrix_rank(X)
        z=np.zeros(len(test));low=rank
        for j in sorted(set(future)) if cv else [None]:
            data=now!=j if cv else np.ones(len(rows),bool)
            held=future==j if cv else np.ones(len(test),bool)
            low=min(low,np.linalg.matrix_rank(X[data]))
            if low<len(cols) or len(set(labels[data]))<2:break
            beta=fit.ridge(X[data],labels[data]);z[held]=fit.sigmoid(T[held]@beta)
        emit('rank',**tag,method=method,terms=terms,columns=len(cols),rank=rank,min_train_rank=low,validation='leave_house_out' if cv else 'external')
        if low<len(cols) or not z.any():continue
        performance(dict(**tag,method=method),test,z)
base='E m l x d'
simple={'evidence':'E','additive':base,'direction':'r m l x d','no_name':'E l x d','no_listing':'E m x d','no_letter':'E m l d','conflict_position':base+' conflict_first'}
specs=dict(simple,occupied='occ m l x d',marginal='marg m l x d',empty='empty m l x d',with_occupied=base+' occ',with_marginal=base+' marg',both=base+' occ marg',with_direction=base+' r',full=base+' occ marg empty r',no_evidence='m l x d occ marg')
def prediction_suite(panels,pilot):
    global forecasts
    forecasts={(row['model'],tuple(int(row[k]) for k in 'g a b l x m d'.split())):{s:float(row[s]) for s in ['by_display','without_conflict','opposite_display','by_display_explicit']} for row in csv.DictReader((R/'position_02/predictions.csv').open()) if row['fold']=='-1'}
    for (study,m),ds in panels.items():
        for display,z in ds.items():
            frozen(study,m,display,z)
            tag=dict(study=study,model=m,display=display)
            evaluate(z,z,dict(**tag,training='same_display'),simple)
            evaluate([r for r in z if cond(r)!='conflict'],[r for r in z if cond(r)=='conflict'],dict(**tag,training='no_conflict'),{'additive':base})
            if len(ds)==2:
                evaluate(ds['state' if display=='code' else 'code'],z,dict(**tag,training='other_display'),{'additive':base})
                evaluate(ds['state']+ds['code'],z,dict(**tag,training='pooled_displays'),{'additive':base})
            if study=='original' and display=='state' and ('pickup',m) in panels:
                t=panels['pickup',m]['pickup']
                evaluate(t,z,dict(**tag,training='pickup_to_presence'),{'additive':base})
                evaluate(z,t,dict(study='pickup',model=m,display='pickup',training='presence_to_pickup'),{'additive':base})
    for (kind,m),rs in pilot.items():
        if kind=='rates':
            for g,display in enumerate(['state','code']):
                z=[v for v in rs if v['g']==g];tag=dict(model=m,display=display,study='rates')
                frozen('rates',m,display,z)
                evaluate(z,z,dict(**tag,training='rates'),specs)
                train=panels['original',m][display]
                evaluate(train,[r for r in z if r['a']+r['b']!=20],dict(**tag,training='complementary_to_asymmetric'),{'additive':base,'occupied':'occ m l x d','direction':'r m l x d'},False)
                if m=='ol' and g==1 and ('challenge',m) in pilot:
                    evaluate(z,pilot['challenge',m],dict(study='challenge',model=m,display=display,training='four_house_pilot'),specs,False)
        if kind=='factor':
            for g,w in itertools.product(range(2),repeat=2):
                z=[v for v in rs if v['g']==g and v['w']==w]
                tag=dict(study='factor',model=m,display=f'{g}{w}')
                for h,filterkey in [('other_wording','w'),('other_grouping','g')]:
                    train=[r for r in rs if r['g']==(1-g if filterkey=='g' else g) and r['w']==(1-w if filterkey=='w' else w)]
                    evaluate(train,z,dict(**tag,training=h),{'additive':base})
def rules(r):
    a,b=r['a'],r['b']
    return dict(statistical=truth(r),occupied=sign(a-10),empty=sign(10-b),marginal=sign(a+b-20),first=r['l'],target=named(r),X=r['x'],Y=-r['x'])
def rates(study,m,rs):
    for g,z in sorted(group(rs,lambda r:r['g']).items()):
        tag=dict(study=study,model=m,display=['state','code'][g])
        bare=[r for r in z if r['p']=='b']
        for k,items in [('all',z),('bare',bare),('asymmetric_bare',[r for r in bare if r['a']+r['b']!=20]),('conflict',[r for r in z if cond(r)=='conflict']),('agreement',[r for r in z if cond(r)=='agreement'])]:
            if not items:continue
            for h,j in itertools.combinations(rules(items[0]),2):
                support=[r for r in items if rules(r)[h] and rules(r)[j]]
                if not support:continue
                diff=[r for r in support if rules(r)[h]!=rules(r)[j]]
                a=sum(v['y']==rules(v)[h] for v in diff);b=sum(v['y']==rules(v)[j] for v in diff)
                emit('disagreement',**tag,subset=k,rule1=h,rule2=j,support=len(support),disagree=len(diff),follow1=a,follow2=b,invalid=len(diff)-a-b,
                     **ci([mean(int(v['y']==rules(v)[h])-int(v['y']==rules(v)[j]) for v in values) for _,values in sorted(cases(diff).items())]))
        for (a,b),data in sorted(group(z,lambda r:(r['a'],r['b'])).items()):
            for name,t in sorted(group(data,cond).items()):
                emit('rates',**tag,a=a,b=b,post_A=a/(a+b),post_B=(20-a)/(40-a-b),evidence=math.log(a*(20-b)/(b*(20-a))),condition=name,attempts=len(t),invalid=sum(not valid(v) for v in t),**{h:sum(v['y']==rules(v)[h] for v in t) if y else None for h,y in rules(t[0]).items()})
        for name,select in [('aligned',lambda v:v['a']+v['b']!=20 and rules(v)['occupied']==truth(v)),('opposed',lambda v:v['a']+v['b']!=20 and rules(v)['occupied']!=truth(v)),('equal_strength_asym',lambda v:v['a']+v['b']!=20 and abs(abs(features(v)['E']*2*math.log(9))-math.log(2.25))<1e-8),('equal_strength_sym',lambda v:v['a']+v['b']==20)]:
            t=[v for v in bare if select(v)]
            if t:emit('shortcut',**tag,group=name,attempts=len(t),correct=sum(map(ok,t)),**ci([rate(r) for _,r in sorted(cases(t).items())]))
        for field in ['a','b']:
            for value in sorted({v[field] for v in bare}):
                c=Counter()
                for vv in group([v for v in bare if v[field]==value],lambda r:(r['block'],r['l'],r['x'])).values():
                    for x,y in itertools.product([r for r in vv if truth(r)==1],[r for r in vv if truth(r)==-1]):
                        c['invalid' if not valid(x) or not valid(y) else 'both' if ok(x) and ok(y) else 'neither' if not ok(x) and not ok(y) else 'unchanged']+=1
                if c:emit('fixed',**tag,field=field,value=value,pairs=sum(c.values()),**{k:c[k] for k in ['both','neither','unchanged','invalid']})
def factorial(m,z):
    groups={}
    for g,w in itertools.product(range(2),repeat=2):
        cells=cases([v for v in z if v['g']==g and v['w']==w])
        groups[g,w]=[single(cells[i]) for i in sorted(cells)]
    for metric in groups[0,0][0]:
        arr=np.array([[v[metric] for v in a] for a in groups.values()])
        for key,row in zip(['00','01','10','11','grouping','wording','interaction'],np.vstack([np.eye(4),[.5,.5,-.5,-.5],[.5,-.5,.5,-.5],[1,-1,-1,1]])):
            emit('factorial',model=m,contrast=key,metric=metric,**ci(row@arr))
def lexical():
    z=load(R/'specificity_02/part-00.json.gz')[1]
    nuisance={v['token']:v for v in json.loads((D/'nuisance.json').read_text())}
    assert len(nuisance)==len(z)==2200
    buckets={}
    for p,rr in group(z,lambda v:v['p']).items():
        if p=='bare':continue
        vals={}
        for i,t in sorted(cases(rr).items()):
            clash=[v for v in t if v['m']==-truth(v)]
            pairs=group(t,lambda v:(v['l'],v['x'],v['a'],v['d']))
            assert len(pairs)==16
            vals[i]=dict(first=rate(v for v in clash if pos(v)==1),second=rate(v for v in clash if pos(v)==-1),
                toward=mean(all(v['m']==v['y'] for v in pair) for pair in pairs.values()),input_tokens=mean(v['length'] for v in t),
                definition_words=mean(nuisance[v['token']]['words'] for v in t),overlap=mean(nuisance[v['token']]['word_overlap'] for v in t))
            vals[i]['gap']=vals[i]['first']-vals[i]['second']
        buckets[p]=vals
    for name in ['exact','synonym','description','associated','domain','unrelated']:
        t=buckets[name]
        for b,r in t.items():
            r['I']=r['gap']-buckets['unrelated'][b]['gap']
            r['excess_toward']=r['toward']-buckets['unrelated'][b]['toward']
            emit('lexical_blocks',definition=name,block=b,**r)
        for metric in next(iter(t.values())):emit('lexical',definition=name,metric=metric,**ci([x[metric] for x in t.values()]))
    for k,h in itertools.combinations(sorted(buckets),2):
        for metric in ['gap','toward','input_tokens']:
            emit('lexical_contrasts',first=k,second=h,metric=metric,**ci([buckets[k][b][metric]-buckets[h][b][metric] for b in sorted(buckets[k])]))
    for omit in ['none','exact','description']:
        ids=sorted(buckets['exact']);names=sorted(set(buckets)-{omit})
        mat=lambda key:np.array([[buckets[j][b][key] for j in names] for b in ids])
        def corr(a,b):
            a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
            return np.sum(a*b,axis=1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        for a,b in [('toward','gap'),('input_tokens','gap'),('input_tokens','toward')]:
            weights=np.vstack([np.ones(len(ids))/len(ids),W(len(ids))]);scores=corr(weights@mat(a),weights@mat(b));lo,hi=np.nanquantile(scores[1:],[.025,.975])
            emit('lexical_association',omit=omit,measure=a,other=b,classes=len(names),correlation=scores[0],low=lo,high=hi)
def main():
    panels,pilot=unpack()
    for key,displays in panels.items():panel(*key,displays)
    for (study,m),data in pilot.items():
        if study=='factor':factorial(m,data)
        elif study in ['rates','challenge']:rates(study,m,data)
    lexical()
    prediction_suite(panels,pilot)
    for name,rows in out.items():fit.save(D/(name+'.csv'),rows)
    print('tables',sorted(out))
if __name__=='__main__':main()

def report():
    names={'ll':'Llama 3.3 70B','ol':'OLMo 3.1 32B','qwen':'Qwen3.8 27B','gemma':'Gemma 4 31B','ms':'Mistral Small 3.2 24B'}
    def choose(table,**kw):
        return [r for r in out[table] if all(r[k]==v for k,v in kw.items())]
    def one(table,**kw):
        z=choose(table,**kw);assert len(z)==1,(table,kw,len(z));return z[0]
    def show(z,adjust=False):
        a,b=('family_low','family_high') if adjust else ('low','high')
        return f"{100*z['estimate']:.1f} [{100*z[a]:.1f}, {100*z[b]:.1f}]" if a in z else 'unavailable'
    def line(*vals):return '| '+' | '.join(map(str,vals))+' |'
    def prop(x):return f'{100*x:.1f}'
    msg=['# Which choices transfer to new scenarios and models?','',
    'On 32 independent OLMo houses, a simple rule matched all 2,560 hard predictions of the frozen display-specific additive model. Choose the statistically better code unless it names the competitor while the other names the target. In that conflict, choose whichever code is listed first. **Both predicted 2,381 choices correctly, including 439 of 512 conflicts.** They shared 179 errors. The rule was proposed after seeing these results. This agreement on the code-grouped display does not identify the model’s internal computation.','',
    '## Llama replication','',
    'We reused 384 bare answers from the [pickup baseline](../ice_02/report.md) and [presence screen](../cross_family_02/report.md). The corresponding complete-block counts were 13/16 for explicit pickup, 0/16 for state-grouped presence and 15/16 for code-grouped presence. New choices enter only when the matched batch passes technical verification. The 32 confirmation houses were unseen by Llama in this experiment. Other models had already encountered them.','']
    for i,title in enumerate(['Matched dictionary panels, 3,456 new choices','Independent confirmation, 5,120 choices','OLMo shortcut confirmation, 1,024 choices']):
        msg.append('- '+title+' — '+('verified and included' if (D/f'part-{i:02d}.json.gz').exists() else 'awaiting verified data'))
    msg+=['','The penalty is unrelated accuracy minus conflict accuracy. The position interaction compares the advantage of listing the better code first under conflict with the same advantage under unrelated definitions. Effects below are percentage points with paired 95% intervals.','',
     '| Sample | Model | Display | Houses | Bare | Filler | Unrelated | Agreement | Conflict | Penalty | Position interaction |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in choose('effects',subset='all',support='own',metric='unrelated_penalty'):
        s,m,d=[row[k] for k in ('study','model','display')]
        if s!='confirmation' and m!='ll':continue
        t=dict(study=s,model=m,display=d,subset='all',support='own')
        nums=[f"{u['correct']}/{u['attempts']}" for u in choose('accuracy',**t)]
        msg.append(line('interim' if m=='qwen' and row['n']<32 else s,names[m],d,row['n'],*nums,show(row),show(one('effects',**t,metric='interaction'))))
    msg+=['','[Original multiplicity-adjusted contrasts](../display_02/report.md) are unchanged. The separate Llama confirmation family uses simultaneous 98.33% intervals. No behavioral result determines whether a panel is reported.','']
    for r in out['effects']:
        if 'family_low' in r and (r['support']=='own' or r['display']=='state_minus_code'):
            msg.append('- '+{'state_minus_code':'State minus code penalty','code':'Code-grouped '+r['metric'].replace('_',' ')}[r['display']]+' — '+show(r,True))
    msg+=['','## Predicting choices beyond the original 16 OLMo houses','',
     'The frozen probabilities predict which answer the model gives. A high choice prediction rate can coexist with a poor prediction of the position interaction. The same OLMo fit predicts a large interaction on the code-grouped Gemma panel even though Gemma answered every conflict correctly. Cross-model comparisons other than the new Llama panels are retrospective.','',
     '| Model | Code-grouped houses | Valid | Hard agreement | Log loss | Brier | Predicted interaction | Observed |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for z in choose('predictions',study='confirmation',display='code',training='frozen_ol',method='by_display',condition='all'):
        msg.append(line(names[z['model']],z['blocks'],z['n'],prop(z['hard_accuracy']),round(z['log_loss'],4),round(z['brier'],4),prop(z['predicted_I']),prop(z['observed_I'])))
    msg+=['','These interaction estimates use valid prediction targets, which can change denominators for Mistral. Training on state-grouped OLMo examples from other confirmation houses predicted a **negative** interaction of 30.5 points on the code-grouped display. The observed interaction was positive at 55.5 points. The original code-grouped fit trained without conflicts matched just 56.4% of held-out conflict choices. [Prediction scores](predictions.csv) separate within-display validation, transfer across questions or grouping, complementary-to-asymmetric extrapolation and cross-model predictions.','',
    '## Which statistical shortcut fits?','',
    'On the four-house OLMo pilot, every asymmetric trial made the higher marginal frequency and larger occupied count point to the same code. The code-grouped bare result was 64/64 when that code was correct and 3/64 when it was wrong. Holding the occupied count fixed and reversing the correct answer left all 32 paired decisions unchanged. At matched absolute log evidence the asymmetric cases scored 32/64 and the symmetric cases 26/32.','',
    'Across all 1,600 code-grouped pilot decisions, leaving one house out at a time gave log loss 0.623 with evidence, meaning, position, letter and entry order. Adding occupied count and marginal frequency indicators reduced loss to 0.324. The marginal indicator is zero on tied symmetric trials. A specification containing all candidate terms had rank nine for ten columns. The four houses cannot establish which computation the model learned.','']
    for m in names:
        u=choose('shortcut',study='rates',model=m)
        if not u:continue
        for d in ['state','code']:
            vals=[one('shortcut',study='rates',model=m,display=d,group=s) for s in ['aligned','opposed']]
            msg.append('- '+names[m]+' grouped by '+d+' — '+ ' versus '.join(f"{r['correct']}/{r['attempts']}" for r in vals)+' when the occupied shortcut agrees versus disagrees with the better code.')
    for r in choose('disagreement',study='challenge',subset='bare',rule1='occupied',rule2='marginal'):
        msg+=['',f"On the independent 16-house rate test, {r['disagree']} choices separated occupied from marginal frequency. OLMo chose the larger occupied count {r['follow1']} times and greater marginal frequency {r['follow2']} times, with {r['invalid']} invalid. The paired difference was {show(r)} points."]
    msg+=['','### Grouping and wording in isolation','',
    'The controlled pilot varied grouping and the row explanation separately. This differs from the entire display rewrite. The four cells show state generic, state explicit, code generic and code explicit penalties in that order. Grouping is state minus code, wording is generic minus explicit and interaction is the difference between grouping effects. All are percentage points.','',
    '| Model | Four penalties | Grouping | Wording | Interaction |','|---|---|---|---|---|']
    for m in names:
        if not choose('factorial',model=m):continue
        def cell(k):return one('factorial',model=m,contrast=k,metric='unrelated_penalty')
        msg.append(line(names[m],', '.join(prop(cell(k)['estimate']) for k in ['00','01','10','11']),*[show(cell(k)) for k in ['grouping','wording','interaction']]))
    msg+=['','## OLMo lexical specificity','',
    'Across 11 screened blocks, exact names yielded the largest increase in dependence on listing position. The reference is the corresponding prespecified side of unrelated pairs. The position measure uses conflict choices. A directed switch follows the target-side expression under both assignments.','',
    '| Definition | Directed switches, percent | Excess position gap, points | Mean input tokens |','|---|---:|---:|---:|']
    for k in ['exact','synonym','description','associated','domain','unrelated']:
        def lex(key):return one('lexical',definition=k,metric=key)
        msg.append(line(k,show(lex('toward')),show(lex('I')),round(lex('input_tokens')['estimate'],1)))
    msg+=['','The six class means for directed switching and the position gap correlated at 0.982. Dropping exact names gave 0.961. This descriptive comparison shares trials across outcomes. Length associations changed substantially when a single class was omitted. Only exact definitions repeated a target word in these materials. The independent screen checked linguistic distinctions. [Gemma recognition checks](../lexical_01/report.md) cannot establish OLMo recognition. Lexical frequency and recognition remain potential confounds.','',
     '## Data and checks','',
     'See the [frozen design](plan.md), [numeric inventory](inventory.json), [methods and table guide](methods.md), [analysis script](replay.py), [conditional and unconditional effects](effects.csv), [transition counts](transitions.csv), [paired prediction errors](errors.csv), [heuristic disagreements](disagreement.csv), [factorial estimates](factorial.csv) and [lexical comparisons](lexical_contrasts.csv).']
    (D/'report.md').write_text('\n'.join(msg)+'\n')
if __name__=='__main__':report()
