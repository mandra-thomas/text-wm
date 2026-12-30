"""CPU replay, one model, inventory and stage at a time. No inference or network."""
import collections,csv,gzip,itertools,json,math,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else base
def load(p):return json.load(gzip.open(p)) if p.suffix=='.gz' else json.load(p.open())
spec=load(base/'models.json')
pilot=set(load(base/'plan.json')['sample']['houses'])
files=collections.defaultdict(list)
def emit(file,**kw):files[file].append(dict(panel,**kw))
def rate(n,d):return n/d if d else None
def key(v):
 _,_,h,m,r,l,d,x,f=v['id'].split('/')
 c={'A':1,'B':-1,'none':0}
 return int(h),f,c[l],{18:1,2:-1}[int(r)],c[d],dict(aligned=1,swapped=-1,bare=0)[m],c[x]
def sign(z):return 1 if z>0 else -1 if z<0 else 0
def classify(a,b,r):
 if a is None or b is None:return 'unresolved'
 return 'tie' if a==b else 'correct' if (a>b)==(r==1) else 'inverted'
def label(a,b):
 return ''.join({1:'Y',-1:'N',None:'?'}[v] for v in (a,b))
def transition(a,b):
 if '?' in a+b:return 'unresolved'
 if a==b:return 'neither'
 if a[0]==b[0] or a[1]==b[1]:return 'one'
 if a in ('YY','NN'):return 'together'
 return 'toward' if a=='YN' else 'away'
def estimate(meta,name,points):
 # Always draw from all the blocks of this panel, including blocks with zero eligible listings.
 totals=np.zeros((len(blocks),2))
 for h,value in points:
    if value is not None:totals[blocks.index(h//4)]+=[value,1]
 n=int(totals[:,1].sum());v=totals[:,0].sum()
 x,y=(weights@totals).T
 b=x[y>0]/y[y>0]
 lo,hi=np.quantile(b,[.025,.975]) if len(b) else (None,None)
 emit('intervals',**meta,metric=name,n=n,mean=rate(v,n),low=lo,high=hi,empty=10000-len(b),
      positive=int(sum(totals[:,0]>0)),negative=int(sum(totals[:,0]<0)),eligible_blocks=int(sum(totals[:,1]>0)))
 for i,(num,den) in enumerate(totals):
    emit('blocks',**meta,metric=name,block=blocks[i],total=num,n=int(den),mean=rate(num,den))
def process(model,sample,stage,rows):
 global blocks,panel,weights
 panel=dict(model=model,sample=sample,stage=stage)
 data={key(v):v for v in rows};houses=sorted(set(k[0] for k in data));blocks=sorted(set(h//4 for h in houses))
 assert len(data)==len(rows)==len(houses)*80 and len({v['input_hash'] for v in rows})==len(rows)
 weights=np.random.default_rng(301230).multinomial(len(blocks),[1/len(blocks)]*len(blocks),size=10000)
 binary={spec[model]['tokens'][0]:1,spec[model]['tokens'][1]:-1}
 gen=all('literal' in v for v in rows)
 assert gen or all('literal' not in v for v in rows)
 value={}
 for k,v in data.items():
    a,b=v['lp'];assert math.isclose(math.exp(a)+math.exp(b),v['mass'],abs_tol=1e-5)
    z=value[k]=dict(score=a-b,rounded=round(round(a,6)*1e6)-round(round(b,6)*1e6),winner=binary.get(v['winner']))
    if gen:
        for u in ('literal','explicit'):z[u]={None:None,1:1,0:-1}[v.get(u,v['literal'])]
        if v['truncated']:assert z['literal']==z['explicit']==None
 both=(1,-1);forms=('table','tickets')
 def pair(h,f,l,r,d,m,read):
    return tuple(value[h,f,l,r,d,m,x][read] for x in both)
 def competent(h,f,l):
    return all(classify(*pair(h,f,l,r,0,0,'literal'),r)=='correct' for r in both)
 def eligible(h,f,l,s):
    return s=='all' or (competent(h,f,l) and (s=='listing' or competent(h,f,-l)))
 readings=['score','rounded','winner']+(['literal','explicit'] if gen else [])
 scopes=['all','listing','both'] if gen else ['all']
 for f in forms:
    vs=[v for k,v in data.items() if k[1]==f]
    lit=[v for v in vs if v.get('literal')!=None]
    emit('coverage',form=f,n=len(vs),generations=len(vs) if gen else 0,literal=len(lit) if gen else None,
         explicit=sum(v.get('explicit',v.get('literal'))!=None for v in vs) if gen else None,
         truncated=sum(v['truncated'] for v in vs) if gen else None,
         malformed=sum(not v['truncated'] and v['literal']==None for v in vs) if gen else None,
         extra_text=sum(v.get('extra_text',False) for v in vs) if gen else None,
         reasoning_cues=sum(v.get('reasoning_cues',False) for v in vs) if gen else None,
         generated_tokens=sum(v['tokens'] for v in vs) if gen else None,
         noncandidate=sum(v['winner'] not in binary for v in vs),winner_literal_different=sum(binary.get(v['winner'])!=2*v['literal']-1 for v in lit) if gen else None,
         first_top_different=sum(v['winner']!=v['first'] for v in vs) if gen else None,
         mass=sum(v['mass'] for v in vs)/len(vs),min_mass=min(v['mass'] for v in vs))
    for listing,ls in [('all',both),('A',(1,)),('B',(-1,))]:
        hl=list(itertools.product(houses,ls))
        for read in readings:
            pairs=collections.Counter();ok=joint=resolved=strict=0
            for h,l in hl:
                valid=True
                for r in both:
                    a,b=pair(h,f,l,r,0,0,read);state=classify(a,b,r);pairs[state]+=1;valid &= state=='correct'
                    for x,v in [(1,a),(-1,b)]:
                        resolved+=v is not None;ok+=v is not None and sign(v)==x*r
                joint+=valid
                strict+=valid and all(classify(*pair(h,f,-l,r,0,0,read),r)=='correct' for r in both)
            emit('bare',form=f,listing=listing,readout=read,individual=ok,resolved=resolved,n=4*len(hl),correct=pairs['correct'],inverted=pairs['inverted'],tie=pairs['tie'],unresolved=pairs['unresolved'],joint=joint,listings=len(hl),both_houses=strict//len(ls))
        for subset in scopes:
            eligible_hl=[(h,l) for h,l in hl if eligible(h,f,l,subset)]
            meta=dict(form=f,listing=listing,subset=subset)
            emit('eligible',**meta,listings=len(eligible_hl),houses=len({h for h,l in eligible_hl}),blocks=len({h//4 for h,l in eligible_hl}))
            for read in readings:
                changes=collections.Counter();matrix=collections.Counter();states=collections.Counter();n=flips=known=0
                points=[]
                for (h,l),r,d in itertools.product(eligible_hl,both,both):
                    a,b=pair(h,f,l,r,d,1,read);c,e=pair(h,f,l,r,d,-1,read)
                    for m,aa,bb in [(1,a,b),(-1,c,e)]:states['agreement' if r==m else 'conflict',classify(aa,bb,r)]+=1
                    valid=None not in (a,b,c,e);n+=1
                    if not valid:kind='unresolved'
                    elif read in ('score','rounded'):
                        kind='toward' if a>b and c<e else 'away' if a<b and c>e else 'tie' if a==b or c==e else 'stable'
                    else:
                        kind=transition(label(a,b),label(c,e))
                    if read not in ('score','rounded'):
                        matrix[label(a,b),label(c,e)]+=1
                        for u,v in ((a,c),(b,e)):
                            known+=None not in (u,v);flips+=None not in (u,v) and u!=v
                    changes[kind]+=1
                    points.append((h,int(kind=='toward')))
                emit('switches',**meta,readout=read,n=n,**{k:changes[k] for k in ('toward','away','together','one','neither','tie','stable','unresolved')},individual_changes=flips if matrix else None,resolved_changes=known if matrix else None)
                if listing=='all' and read in ('score','literal'):estimate(meta,read+'_switch',points)
                for k in ('agreement','conflict'):
                    emit('pair_accuracy',**meta,readout=read,relation=k,n=n,**{s:states[k,s] for s in ('correct','inverted','tie','unresolved')})
                if read in ('literal','winner','explicit'):
                    for a,b in itertools.product(('YY','YN','NY','NN','Y?','?Y','N?','?N','??'),repeat=2):
                        emit('transitions',**meta,readout=read,before=a,after=b,count=matrix[a,b],category=transition(a,b))
            if not gen:continue
            points=collections.defaultdict(list);hits=collections.Counter();signed=collections.Counter();total=valid=0
            for (h,l),r,d,m,x in itertools.product(eligible_hl,both,both,both,both):
                y=value[h,f,l,r,d,m,x]['literal'];total+=1;valid+=y!=None
                predictors=dict(yes=1,no=-1,x=x,r=r,m=m,xr=x*r,xm=x*m,rm=r*m,xrm=x*r*m,first=x*l,second=-x*l,entry=x*d,last_entry=-x*d,code_B=-x)
                for term,p in predictors.items():
                    hits[term]+=y==p
                    if y!=None:signed[term]+=y*p
                diff=(int(y==r*m)-int(y==x*m))*(1 if f=='table' else -1)
                points['format_advantage'].append((h,diff))
                if x*r==-1:points['disagreement_advantage'].append((h,diff))
                for term in ('xr','xm','rm','first','entry'):points[term].append((h,int(y==predictors[term])))
            for term in hits:
                emit('rules',**meta,rule=term,hits=hits[term],n=total,resolved=valid,agreement=rate(hits[term],total),conditional=rate(hits[term],valid),contrast=rate(signed[term],valid),complete=total==valid)
            for name,pts in points.items():estimate(meta,name,pts)
 if gen:
    for subset in scopes:
        for name,ls in [('all',both),('A',(1,)),('B',(-1,))]:
            hl=[(h,l) for h,l in itertools.product(houses,ls) if all(eligible(h,f,l,subset) for f in forms)]
            for read in ['literal','explicit']:
                v=[];w=[];full=[];parts=collections.Counter()
                for (h,l),r,d in itertools.product(hl,both,both):
                    stats={};known=True
                    for f,u in itertools.product(forms,[read,'score','rounded']):
                        a,b=pair(h,f,l,r,d,1,u);c,e=pair(h,f,l,r,d,-1,u)
                        known &= None not in (a,b,c,e)
                        stats[f,u]=int(None not in (a,b,c,e) and a>b and c<e)
                        parts[f,u]+=stats[f,u]
                    def delta(u):return stats['tickets',u]-stats['table',u]
                    v.append((h,delta(read)-delta('score')));w.append((h,delta(read)-delta('rounded')))
                    if known:full.append(v[-1])
                meta=dict(form='paired',listing=name,subset=subset)
                emit('interaction',**meta,readout=read,listings=len(hl),houses=len({h for h,l in hl}),blocks=len({h//4 for h,l in hl}),n=len(v),complete=len(full),reply_table=parts['table',read],reply_ticket=parts['tickets',read],score_table=parts['table','score'],score_ticket=parts['tickets','score'],effect=rate(sum(t for h,t in v),len(v)),rounded=rate(sum(t for h,t in w),len(w)),complete_effect=rate(sum(t for h,t in full),len(full)))
                estimate(meta,read+'_interaction',v)
def main():
 if out==base and (base.parent/'checkpoint_0520').exists():
    original=load(base.parent/'checkpoint_0520/validation.json.gz')
    fresh=load(base.parent/'replication_2026-12-30/replication.json.gz')
    process('gemma','original','full',original)
    process('gemma','fresh','full',fresh)
    process('gemma','fresh','pilot',[v for v in fresh if key(v)[0] in pilot])
    for m in ['qwen','gemma']:
        scores=load(base/(m+'_scores.json.gz'))
        if m=='gemma':assert {v['input_hash'] for v in scores}=={v['input_hash'] for v in original}
        process(m,'original_score_only','full',scores)
    assert [r['effect'] for r in files['interaction'] if r['listing']==r['subset']=='all' and r['readout']=='literal'][:2]==[389/512,418/512]
 for path in sorted(out.glob('panel_*.json.gz')):
    _,m,stage=path.name.split('.')[0].split('_');rows=load(path)
    assert {key(v)[0] for v in rows}=={'pilot':pilot,'extension':set(range(64))-pilot,'full':set(range(64))}[stage]
    process(m,'fresh',stage,rows)
 for name,rows in files.items():
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
