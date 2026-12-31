"""Analysis of matched controls. Array axes are house, order, task, question, mapping, law, cue, polarity."""
import numpy as np,sys,json,gzip,hashlib,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent;base=root.parent
goals=['explore','identify','retrieve','other','avoid'];qs=['state','action'];laws=['F','N','R'];orders=['AA','AB','BA','BB']
def units(rs,data,gs=goals):
 h=sorted({r['i'] for r in rs});s=(len(h),4,len(gs),2,2,3,2,2)
 x=np.full(s+(8,),np.nan)
 for r in rs:
    v=data[r['id']];l=v['logits'];p=v['logprobs']
    idx=(h.index(r['i']),orders.index(r['first']+r['entry']),gs.index(r['goal']),qs.index(r['question']),r['mapping'],[18,10,2].index(r['rule']),'AB'.index(r['cue']),'sf'.index(r['pol']))
    assert np.isnan(x[idx][0])
    x[idx]=[round(round(p[0],6)*1e6)-round(round(p[1],6)*1e6),l[0]-l[1],p[0]-p[1],v['mass'],v['top'] in v['tokens'],*l,min(v.get('ranks',[-1]))]
 assert np.isfinite(x).all()
 return h,x
def gaps(s,pol=0):
 l=(s[...,0]-s[...,1])/2 if pol==0 else s[...,0] if pol==1 else -s[...,1]
 return l[...,0]-l[...,1]
def parts(d):
 f,n,r=np.moveaxis(d,-1,0)
 return dict(F=f,N=n,R=r,M=(f+r)/2,O=(f-r)/2,J=(f+r)/2-n)
def components(v):
 b=(v[...,0]-v[...,1])/2
 e,i,p,m=b[:,:4].transpose(1,0,2)
 z=dict(T=p-e,R=i-e,C=(p+m)/2-i,G=(p-m)/2,retrieve=p-i)
 if b.shape[1]==5:z['avoid']=b[:,4]-i
 for u in [z,{k:np.diff(v,axis=1) for k,v in z.items()}]:
    assert np.allclose(u['T'],u['R']+u['C']+u['G'],atol=1e-11,rtol=1e-12)
 return b,z
def summary(x,draw=None,primary=False):
 x=np.asarray(x);n=len(x);a=dict(n=n,values=x.tolist(),positive=int((x>0).sum()),zero=int((x==0).sum()),negative=int((x<0).sum()))
 if n:
    a.update(mean=float(x.mean()),min_abs=float(abs(x).min()))
    if n>1:
        y=(x.sum()-x)/(n-1);a['leave_one_range']=[float(y.min()),float(y.max())]
    if draw is not None and n>=4:
        v=x[draw].mean(1);a['ci']=np.quantile(v,[.025,.975]).tolist()
        if primary:a['family_ci']=np.quantile(v,[.025/6,1-.025/6]).tolist()
 return a
def describe(d,gs=goals,full=False,primary=False):
 n=len(d);out={'n':n};draw=np.random.default_rng(281229).integers(n,size=(10000,n)) if n>=4 and full else None
 if not n:return out
 for name,a in parts(d).items():
    b,z=components(a)
    for c,v in z.items():
        for q,t in zip(qs+['interaction'],[v[:,0],v[:,1],v[:,1]-v[:,0]]):
            out['/'.join([name,c,q])]=summary(t,draw,primary and name=='M' and c=='G')
    for j,g in enumerate(gs):
        for i,q in enumerate(qs):
            out['/'.join([name,'B',g,q])]=summary(b[:,j,i],draw)
            for m,mp in enumerate(['aligned','swapped']):out['/'.join([name,mp,g,q])]=summary(a[:,j,i,m],draw)
    for i,q in enumerate(qs):
        x,y=b[:,2,i],b[:,3,i]
        out[name+'/shift/'+q]=dict(reversed=int((x*y<0).sum()),weaker_same_sign=int(((x*y>0)&(abs(y)<abs(x))).sum()),unchanged=int((x==y).sum()),toward=int(((x>0)&(y<0)).sum()),ties=int((x*y==0).sum()))
        if 'avoid' in z:out[name+'/opposing/'+q]=int((z['avoid'][:,i]*z['retrieve'][:,i]<0).sum())
 for j,g in enumerate(gs):
    for i,q in enumerate(qs):
        v=d[:,j,i];a,b=v[:,0,::2],v[:,1,::2]
        out[g+'/'+q+'/switch']=dict(strict=int((a*b<0).sum()),toward=int(((a>0)&(b<0)).sum()),ties=int((a*b==0).sum()),n=2*n)
        for m,mp in enumerate(['aligned','swapped']):
            f,_,r=v[:,m].T
            out[g+'/'+q+'/'+mp]=dict(favorable=int((f>0).sum()),reverse=int((r<0).sum()),joint=int(((f>0)&(r<0)).sum()),ties=int((f==0).sum()+(r==0).sum()),margin=summary(np.minimum(f,-r),draw))
 return out
def probes(rs,data,h,detail):
 out={};d={r['id']:r for r in rs if r['question']=='probe' and r['truth']}
 for g in sorted({r['goal'] for r in d.values()}):
    for other in ['1','2']:
        tmp=[]
        for i,r in d.items():
            if r['goal']!=g or i[:-1]+other not in data:continue
            pair=[data[i],data[i[:-1]+other]]
            u,v=[(round(x['logprobs'][0],6)-round(x['logprobs'][1],6)) for x in pair]
            tmp.append([r['i'],float(u>0),float(v<0),float(u>0 and v<0),float(u==0)+float(v==0),min(x['mass'] for x in pair)])
        if not tmp:continue
        a=np.array(tmp);acc=np.array([a[a[:,0]==i,3].mean() for i in h])
        z=dict(total=len(tmp),true_correct=int(a[:,1].sum()),false_correct=int(a[:,2].sum()),both=int(a[:,3].sum()),ties=int(a[:,4].sum()),mass_min=float(a[:,5].min()),paired_acc=acc.tolist())
        for q in qs+['interaction']:
            for kind in ['G','R','C','avoid','retrieve']:
                b=detail.get('M/'+kind+'/'+q)
                if b:
                    v=np.array(b['values']);z[kind+'/'+q]=float(np.corrcoef(acc,v)[0,1]) if acc.std()>0 and v.std()>0 else None
        out[g+('/noun' if other=='1' else '/verb')]=z
 return out
def regular(rs,data,gs=goals):
 h,x=units([r for r in rs if r['question'] in qs],data,gs)
 d=gaps(x[...,0])/1e6
 out={'houses':h,'pooled':describe(d.mean(1),gs,True,len(gs)==5 and len(h)==32)}
 for j,label in enumerate(orders):out[label]=describe(d[:,j],gs)
 for j,ix in enumerate([[0,1],[2,3],[0,2],[1,3]]):out[['listA','listB','entryA','entryB'][j]]=describe(d[:,ix].mean(1),gs)
 for j,name in [(1,'positive'),(2,'negative')]:out[name]=describe((gaps(x[...,0],j)/1e6).mean(1),gs)
 for j,name in [(1,'logits'),(2,'unrounded')]:out[name]=describe(gaps(x[...,j]).mean(1),gs)
 for name,mask in [('top',x[...,4]==1),('mass',x[...,3]>=.5)]:
    keep=mask.reshape(len(h),-1).all(1)
    out[name]=dict(kept=np.array(h)[keep].tolist(),fraction=float(mask.mean()),results=describe(d[keep].mean(1),gs,True))
    out[name]['matched']={}
    for q,idx in [('state',[0]),('action',[1]),('interaction',[0,1])]:
        for name2,task in [('G',[2,3]),('R',[0,1]),('C',[1,2,3]),('T',[0,2])]:
            sel=mask[:,:,task][:,:,:,idx][...,[0,2],:,:].reshape(len(h),-1).all(1)
            z=np.array(out['pooled']['M/'+name2+'/'+q]['values'])
            out[name]['matched'][name2+'/'+q]=dict(houses=np.array(h)[sel].tolist(),result=summary(z[sel]))
 out['support']={g:dict(mass=np.quantile(x[:,:,j,...,3],[0,.1,.5,.9,1]).tolist(),top=float(x[:,:,j,...,4].mean()),ranks_available=int((x[:,:,j,...,7]>=1).sum())) for j,g in enumerate(gs)}
 out['probes']=probes(rs,data,h,out['pooled'])
 return out
