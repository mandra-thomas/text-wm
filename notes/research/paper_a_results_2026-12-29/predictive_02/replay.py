"""Score external probabilities on verified numeric releases. Python with NumPy, no network or model access."""
from collections import Counter,defaultdict
from functools import lru_cache
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from freeze import D,R,sha,rows,fit,manifests,calibration,rules,prob,np,json,hashlib
F=R/'transfer_02'
read=lambda f:json.loads(f.read_bytes())
for f,h in read(D/'freeze.json')['sha256'].items():assert sha(R/f)==h,f
sources=['gemma','ol','qwen','ms']
methods=['by_display','additive','by_display_explicit','explicit','opposite_display','without_conflict']
panels=defaultdict(list);out=defaultdict(list);cal={}
pred=rows(D/'forecasts.csv')
key=lambda v:tuple(int(v[t]) for t in 'g a b l x m d'.split())
table={key(r):r for r in pred}
ids={i:(m,j) for m,i,j in fit.load(D/'assignments.json.gz')}
ext=read(D/'extended.json')
pool={(s,g):np.array(ext['pooled'][s+'_'+str(g)]) for s in ['by_display'] for g in [0,1]}
def emit(file,**r):out[file].append(r)
def split(vs,fn):
 d=defaultdict(list)
 for v in vs:d[fn(v)].append(v)
 return d
def valid(v):return v.get('y') in [-1,1]
def case(v):return fit.condition(v)
def truth(v):return fit.direction(v)
def col(v):return ['state','code'][v['g']]
def get(k):
 if k not in table:
    # Only newly introduced open challenge rates need coefficient extrapolation.
    f={};z=fit.design(k)
    for row in coef:
        if row['held_out']!='-1':continue
        d=int(row['display']);s=row['method']
        if d not in (-1,k[0]):
            if s!='by_display':continue
            s='opposite_display'
        b=[float(x) for x in list(row.values())[4:] if x!='']
        f[row['model']+'_'+s]=float(fit.sigmoid(np.dot(z[:len(b)],b)))
    f.update({'rule_'+s:(v+1)/2 for s,v in rules(k).items()})
    table[k]=f
 return table[k]
coef=rows(R/'position_02/coefficients.csv')
def consume():
 for m,z in fit.archive(R):panels[m,'original'].extend(z)
 for f in sorted((R/'display_02').glob('part-*.json.gz')):
    info,z=fit.load(f);p=z[0]['part'];m=info['model']
    if p in ('rates','new','factor'):
        for v in z:panels[m,{'new':'fresh','rates':'rates','factor':'wording'+str(v['w'])}[p]].append(v)
 if (F/'part-02.json.gz').exists():panels['ol','challenge']=fit.load(F/'part-02.json.gz')[1]
 targets={};known=fit.load(R/'ice_02/llama.json.gz')+fit.load(R/'cross_family_02/part-16.json.gz')[1]
 lookup={v['token']:v['y'] for v in known}
 for j in range(2):
    p=F/f'part-{j:02d}.json.gz'
    if p.exists():
        info,z=fit.load(p);expected=fit.load(F/f'manifest-{j:02d}.json.gz')
        assert len(z)==len(expected) and all(all(r[k]==val for k,val in e.items() if k!='message_digest') for r,e in zip(z,expected))
        targets.update({v['token']:v['y'] for v in z})
 ds=R/'deepseek_display_02/observations.json.gz'
 if ds.exists():
    assert sha(ds.parent/'design.json.gz')==read(D/'freeze.json')['hosted_design']
    design_all={v['id']:v for v in fit.load(ds.parent/'design.json.gz')}
    for r in fit.load(ds):
        i=hashlib.sha256(r['id'].encode()).hexdigest()
        sign=design_all[r['id']]['x'];assert r['letter'] in ('X','Y',None) and (r['letter'] is None)==(r['kind']!='literal')
        y={'X':sign,'Y':-sign,None:None}[r['letter']]
        assert i not in targets and ids[i][0]=='ds' and y in (-1,1,None)
        targets[i]=y
 design=defaultdict(list)
 for m,v in manifests():
    i=v['id'];assert ids[i][0]==m and key(pred[ids[i][1]])==fit.features(v)
    p=v['phase']
    if p=='known_bare':v['y']=lookup[i]
    if i in targets:v['y']=targets[i]
    if p in ('known_bare','original'):p='pickup' if v.get('question')=='pickup' else 'original'
    if p=='factor':p='wording'+str(v['w'])
    if p.startswith('rates'):p='rates'
    design[m,p].append(v)
 assert len(ids)==sum(map(len,design.values()))==19968
 cal['ll']=ext['ll'];cal['ds']={}
 for g,s in enumerate(['presence','simple']):
    b=[v for v in design['ds','original'] if v['p']=='b' and v['g']==g and 'y' in v]
    if len(b)==128:cal['ds'][s]=calibration(b,pool,g)
 for (m,p),z in design.items():
    have=[v for v in z if 'y' in v]
    emit('availability',model=m,sample=p,planned=len(z),available=len(have),valid=sum(map(valid,have)),status='complete' if len(have)==len(z) else 'partial' if have else 'unobserved')
    if p=='repeat':
        repeats(design[m,'original'],have)
        continue
    if have:panels[m,p]=have
    for g,vs in split(z,lambda v:v['g']).items():
        names,P=forecasts(m,p,vs,True)
        terms=contrasts(vs,P)
        for i,s in enumerate(names):
            emit('expected',model=m,sample=p,display=col(vs[0]),predictor=s,planned=len(vs),**{k:round(a[i],10) for k,a in terms.items() if k!='bare' or s!='adapted' or p not in ('original','pickup')})
 for (m,p,s),z in split(out['expected'],lambda r:(r['model'],r['sample'],r['predictor'])).items():
    g={v['display']:v for v in z}
    if all(n in g for n in ['state','code']):
        emit('changes',model=m,sample=p,predictor=s,R=g['state']['P']-g['code']['P'],J=g['code']['I']-g['state']['I'])
 (D/'calibration.json').write_text(json.dumps(cal,indent=2,sort_keys=True)+'\n')
def forecasts(m,p,z,planned=False):
 f=[get(fit.features(v)) for v in z]
 names=[]
 for src in sources:
    if m==src and p=='original':continue
    use=methods if m in ['ll','ds',src] else ['by_display']
    names.extend(src+'_'+t for t in use)
 if m in ('ds','ll'):names.extend('pool_'+t for t in methods)
 names.extend('rule_'+r for r in rules(fit.features(z[0])))
 P=np.array([[float(a[n]) for n in names] for a in f])
 if m in cal:
    part='pickup' if p=='pickup' else ('simple' if z[0]['g'] else 'presence')
    b=cal[m].get(part)
    if b and (planned or p not in ['original','pickup'] or all(v['p']!='b' for v in z)):
        names.append('adapted')
        P=np.column_stack((P,[float(a['ll_'+part]) if m=='ll' else prob(fit.features(v),b) for a,v in zip(f,z)]))
 assert np.all(np.isfinite(P)) and np.all((P>=0)&(P<=1))
 return names,P
def masks(z):
 c=np.array(list(map(case,z)));a=np.array([v['l']==truth(v) for v in z])
 return dict(bare=c=='bare',filler=c=='filler',unrelated=c=='unrelated',agreement=c=='agreement',conflict=c=='conflict',cf=(c=='conflict')&a,cs=(c=='conflict')&~a,uf=(c=='unrelated')&a,us=(c=='unrelated')&~a)
def derived(t):
 if 'unrelated' in t and 'conflict' in t:t['P']=t['unrelated']-t['conflict']
 if all(k in t for k in ['cf','cs','uf','us']):t['I']=t['cf']-t['cs']-t['uf']+t['us']
 return t
def contrasts(z,P):
 a=np.where(np.array([truth(v)==1 for v in z])[:,None],P,1-P)
 return derived({k:a[b].mean(0) for k,b in masks(z).items() if b.any()})
@lru_cache(None)
def W(n):
 return np.vstack([np.ones(n),np.random.default_rng(270102).multinomial(n,[1/n]*n,10000)])
def avg(B,idx,A):
 j=B[idx];wt=W(B.shape[1]);den=wt@j.sum(0)
 return (wt@(j.T@A[idx]))/np.where(den>0,den,np.nan)[:,None]
def boot(z,blocks):
 return (np.array([v['block'] for v in z])[:,None]==np.array(blocks)).astype(float)
def ci(x,k=''):
 q=x[1:];q=q[np.isfinite(q)]
 lo,hi=np.quantile(q,[.025,.975]) if len(q) else (None,None)
 return {k+'estimate':x[0],k+'low':lo,k+'high':hi,k+'undefined':10000-len(q)}
def repeats(main,z):
 idx={v['id']:v for v in main}
 for g,vs in split(z,lambda v:v['g']).items():
    for name,sub in [('all',vs),*split(vs,case).items()]:
        pairs=[v for v in sub if 'y' in idx[v['parent']]]
        validpairs=[v for v in pairs if valid(v) and valid(idx[v['parent']])]
        a=np.array([v['y']==idx[v['parent']]['y'] for v in validpairs],float)
        emit('repeats',display=col(vs[0]),condition=name,paired=len(pairs),valid=len(a),same=int(a.sum()),**(ci(avg(boot(validpairs,sorted({v['block'] for v in pairs})),slice(None),a[:,None])[:,0]) if len(a) else {}))
        if validpairs:
            nm,probs=forecasts('ds','original',validpairs)
            B=boot(validpairs,sorted({v['block'] for v in pairs}))
            for side,draw in [('original',[idx[v['parent']] for v in validpairs]),('repeat',validpairs)]:
                y=np.array([v['y']==1 for v in draw])[:,None]
                h=np.where(probs==.5,.5,((probs>.5)==y).astype(float))
                values=avg(B,slice(None),h)
                for j,s in enumerate(nm):
                    if s=='adapted':continue
                    emit('repeat_predictions',display=col(vs[0]),condition=name,draw=side,predictor=s,n=len(a),**ci(values[:,j]))
def compare_effect(tag,names,vals,k):
 if 'adapted' in names:
    pooled=abs(vals[:,names.index('pool_by_display')+1]-vals[:,0])
    adapted=abs(vals[:,names.index('adapted')+1]-vals[:,0])
    emit('adaptation',**tag,metric=k,**ci(adapted-pooled,'absolute_error_change_'))
 for j,name in enumerate(names):
    diff=vals[:,j+1]-vals[:,0]
    emit('effects',**tag,predictor=name,metric=k,observed=vals[0,0],predicted=vals[0,j+1],**ci(abs(diff),'absolute_'),**ci(diff,'signed_'))
def score(m,p,raw,scope,blocks):
 z=[v for v in raw if valid(v)]
 if not z:return
 tag=dict(model=m,sample=p,display='pickup' if p=='pickup' else col(z[0]),scope=scope,blocks=len(blocks),attempts=len(raw),valid=len(z))
 names,P=forecasts(m,p,z)
 B=boot(z,blocks);y=np.array([v['y']==1 for v in z],float)[:,None]
 hit=(P>.5)==y
 hard=np.where(P==.5,.5,hit.astype(float))
 err=(P-y)**2
 numeric=np.array([not s.startswith('rule_') for s in names])
 log=np.zeros_like(P)
 log[:,numeric]=-np.log(np.where(y,P[:,numeric],1-P[:,numeric]))
 assert np.isfinite(log).all()
 masks1=masks(z)
 for c,mask in [('all',np.ones(len(y),bool)),('conflict',masks1['conflict'])]:
    if not mask.any():continue
    a,b,l=[avg(B,mask,t) for t in (hard,err,log)]
    for j,s in enumerate(names):
        emit('scores',**tag,predictor=s,subset=c,n=int(mask.sum()),**ci(a[:,j],'hit_'),**ci(b[:,j],'brier_'),**(ci(l[:,j],'loss_') if numeric[j] else {}))
    for source in sources+['pool']:
        for left,right in [('by_display','additive'),('explicit','additive'),('by_display_explicit','by_display'),('by_display_explicit','explicit'),('adapted','by_display')]:
            if left=='adapted' and source!='pool':continue
            x=source+'_'+left if left!='adapted' else left;u=source+'_'+right
            if x not in names or u not in names:continue
            i,j=names.index(x),names.index(u)
            emit('paired',**tag,subset=c,left=x,right=u,**ci(l[:,i]-l[:,j],'loss_'),**ci(a[:,i]-a[:,j],'hit_'),**ci(b[:,i]-b[:,j],'brier_'))
 if scope in ('all','nonbare'):
    for c,mask in [('all',np.ones(len(y),bool)),*list(masks1.items())[:5]]:
        if not mask.any():continue
        for j,s in enumerate(names):
            if not(s.endswith('_by_display') or s=='adapted'):continue
            if scope=='nonbare' and s!='adapted':continue
            for i,h in enumerate(names):
                if not h.startswith('rule_'):continue
                a,b=hard[mask,j],hard[mask,i];keep=(a!=.5)&(b!=.5)
                x=Counter(zip(a[keep],b[keep]))
                emit('paired_errors',**tag,subset=c,fit=s,rule=h,n=len(a),ties=int((~keep).sum()),different=x[1,0]+x[0,1],both=x[1,1],fit_only=x[1,0],rule_only=x[0,1],neither=x[0,0])
 if p in ('rates','challenge') and scope=='all':
    for cue in ('occupied','empty','marginal','first'):
        i=names.index('rule_'+cue);j=names.index('rule_evidence')
        for status in ['agrees','opposes']:
            keep=np.array([v['a']+v['b']!=20 for v in z]) & masks1['bare'] & (P[:,i]!=.5) & ((P[:,i]==P[:,j])==(status=='agrees'))
            if keep.any():emit('rate_cues',**tag,cue=cue,relation=status,n=int(keep.sum()),correct=int(hard[keep,j].sum()),**ci(avg(B,keep,hard[:,j:j+1])[:,0]))
    for left,right in [('occupied','marginal'),('occupied','empty'),('occupied','evidence'),('evidence','empty'),('evidence','marginal'),('first','evidence'),('first','occupied')]:
        i,j=[names.index('rule_'+k) for k in (left,right)]
        mask=(P[:,i]!=.5)&(P[:,j]!=.5)&(P[:,i]!=P[:,j])&masks1['bare']
        if not mask.any():continue
        for col1,s in enumerate(names):
            emit('disagreements',**tag,cue=left,alternative=right,predictor=s,n=int(mask.sum()),**ci(avg(B,mask,hard[:,col1:col1+1])[:,0]))
 A=np.where(np.array([truth(v)==1 for v in z])[:,None],np.column_stack([y,P]),1-np.column_stack([y,P]))
 eff=derived({k:avg(B,mask,A) for k,mask in masks1.items() if mask.any() and k not in ('bare','filler','agreement')})
 for k in ['P','I']:
    if k in eff:compare_effect(tag,names,eff[k],k)
 return names,{k:v for k,v in eff.items() if k in ['P','I']},tag
def evaluate(m,p,raw):
 displays=split(raw,lambda v:v['g'])
 groups=[set(v['block'] for v in z) for z in displays.values()]
 blocks=sorted(set.union(*groups))
 for g,z in displays.items():
    acc={};tag=dict(model=m,sample=p,display='pickup' if p=='pickup' else col(z[0]))
    for c,u in split(z,case).items():
        correct=sum(truth(v)==v['y'] for v in u)
        acc[c]=correct/len(u)
        emit('competence',**tag,condition=c,attempted=len(u),valid=sum(map(valid,u)),correct=correct,accuracy=acc[c])
    signs={k:np.array([v['y']==truth(v) for v in z])[mask].mean() for k,mask in masks(z).items() if mask.any()}
    derived(signs)
    emit('matrix',**tag,blocks=len(set(v['block'] for v in z)),attempted=len(z),invalid=sum(not valid(v) for v in z),**acc,P=signs.get('P'),I=signs.get('I'))
 scopes=['all']
 if m in cal and p in ('original','pickup') and any(v['p']!='b' for v in raw):scopes.append('nonbare')
 if p=='rates':scopes+=['asymmetric','asymmetric_bare']
 for scope in scopes:
    scores={}
    for g,z in displays.items():
        if scope=='nonbare':z=[v for v in z if v['p']!='b']
        if scope.startswith('asymmetric'):z=[v for v in z if v['a']+v['b']!=20 and (scope=='asymmetric' or v['p']=='b')]
        if z:scores[g]=score(m,p,z,scope,blocks)
    if not all(scores.get(j) for j in (0,1)) or groups[0]!=groups[1]:continue
    n,a,t=scores[0];n1,b,u=scores[1]
    if n!=n1:continue
    tag=dict(t,display='paired',attempts=t['attempts']+u['attempts'],valid=t['valid']+u['valid'])
    if 'P' in a and 'P' in b:compare_effect(tag,n,a['P']-b['P'],'R')
    if 'I' in a and 'I' in b:compare_effect(tag,n,b['I']-a['I'],'J')
def verify():
 # Reuse published external test results to check the sign and pairing.
 prior=rows(F/'errors.csv')
 for c,goal in [('all',2381),('conflict',439)]:
    row,=[r for r in out['paired_errors'] if (r['model'],r['sample'],r['display'],r['subset'],r['fit'],r['rule'])==('ol','fresh','code',c,'ol_by_display','rule_conflict_first')]
    old,=[r for r in prior if (r['model'],r['study'],r['display'],r['condition'])==('ol','confirmation','code',c)]
    assert row['both']==goal==int(old['both']) and row['different']==int(old['different'])==0
 for r in out['scores']:
    if r['model']=='ol' and r['sample']=='challenge' and r['predictor']=='rule_occupied':assert r['hit_estimate']==934/1024
def main():
 consume()
 for (m,p),z in sorted(panels.items()):evaluate(m,p,z)
 verify()
 if not out['adaptation']:out['adaptation'].append(dict(model='unobserved',valid=0))
 if not out['repeat_predictions']:out['repeat_predictions'].append(dict(display='unobserved',n=0))
 if not out['repeats']:out['repeats'].append(dict(display='unobserved',paired=0,valid=0,same=''))
 for k,vs in out.items():
    norm=lambda t:round(float(t),10) if isinstance(t,(float,np.floating)) and np.isfinite(t) else t
    fit.save(D/(k+'.csv'),[{k1:norm(t) for k1,t in v.items()} for v in vs])
 print({k:len(v) for k,v in out.items()})
if __name__=='__main__':main()
