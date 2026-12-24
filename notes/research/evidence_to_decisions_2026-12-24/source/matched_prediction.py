"""Matched-source supplementary predictions; see PROTOCOL.md. No inference."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

Q=np.array([.1,.3,.5,.7,.9]); TRAIN=[0,2,4]; INNER=[1,3]; ACTIVE=[0,1,3,4]
METHODS=('naming','shared_line','shared_curve','role_line','role_common_curve','role_curve','piecewise','ideal','common_intercept_line','common_intercept_role_line')
SIGN=np.where(Q<.5,1.,-1.)

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def require(x,m):
    if not x:raise ValueError(m)
def read(p):
    def unique(items):
        d=dict(items);require(len(d)==len(items),'duplicate JSON keys');return d
    return json.loads(Path(p).read_text(),object_pairs_hook=unique,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def write(p,x):
    with Path(p).open('x') as f:f.write(canonical(x)+'\n')
def finite(x,shape):
    a=np.asarray(x,float);require(a.shape==shape and np.isfinite(a).all(),'invalid array');return a

def split(grid,ids,identity):
    g=finite(grid,(32,2,5,3,3,16));require(len(ids)==32 and len(set(ids))==32,'family inventory')
    # Native axes: family, role, reliability, companion, focal, variant.
    d=g[:,:,:,2,0,:]-g[:,:,:,2,1,:]
    c=g[:,:,:,0,2,:]-g[:,:,:,1,2,:]
    cf=[];parts=[]
    for k in ACTIVE:
        a,b=(0,1) if SIGN[k]>0 else (1,0)
        cf.append(g[:,:,k,a,0,:]-g[:,:,k,b,1,:])
        parts.append(np.stack((g[:,:,k,a,0,:]-g[:,:,k,a,2,:],g[:,:,k,b,1,:]-g[:,:,k,b,2,:],g[:,:,k,a,2,:]-g[:,:,k,b,2,:]),axis=2))
    train={'kind':'isolated_training','ids':ids[:16],'identity':identity,'D':d[:16,:,TRAIN,:].tolist(),'C':c[:16,:,TRAIN,:].tolist()}
    iso_refs=np.stack((g[:,:,:,2,0,:]-g[:,:,:,2,2,:],g[:,:,:,2,1,:]-g[:,:,:,2,2,:]),axis=3)
    evaluation={'kind':'evaluation','ids':ids[16:],'identity':identity,'isolated':d[16:,:,INNER,:].tolist(),'isolated_references':iso_refs[16:,:,INNER,:,:].tolist(),'conflict':np.stack(cf,axis=2)[16:].tolist(),'conflict_references':np.stack(parts,axis=2)[16:].tolist(),'native_interpretation_boundary':{'status':'programmed fixture or pending native custody'}}
    return train,evaluation

def checked_training(t):
    require(set(t)=={'kind','ids','identity','D','C'} and t['kind']=='isolated_training','training-only input required')
    require(len(t['ids'])==len(set(t['ids']))==16,'training IDs')
    require(isinstance(t['identity'],dict) and bool(t['identity']),'identity required')
    return finite(t['D'],(16,2,3,16)),finite(t['C'],(16,2,3,16))

def predict(t,indices=None):
    d,c=checked_training(t);idx=np.arange(16) if indices is None else indices
    d=d[idx].mean(axis=0);comp=c[idx].mean(axis=(0,2)) # role x variant, average training reliability
    a=d[:,1,:];b=(d[:,2,:]-d[:,0,:])/2;h=(d[:,2,:]+d[:,0,:])/2-a
    u=np.log(Q/(1-Q))/np.log(9.)
    am=a.mean(axis=0,keepdims=True);bm=b.mean(axis=0,keepdims=True);hm=h.mean(axis=0,keepdims=True)
    specs={'naming':(a,0*b,0*h),'shared_line':(a,bm,0*h),'shared_curve':(a,bm,hm),'role_line':(a,b,0*h),'role_common_curve':(a,b,hm),'role_curve':(a,b,h),'common_intercept_line':(am,bm,0*h),'common_intercept_role_line':(am,b,0*h)}
    curves={m:np.broadcast_to(aa[:,None,:]+bb[:,None,:]*u[None,:,None]+hh[:,None,:]*u[None,:,None]**2,(2,5,16)) for m,(aa,bb,hh) in specs.items()}
    curves['piecewise']=np.stack([d[:,1,:]+(d[:,1,:]-d[:,0,:])*v if v<0 else d[:,1,:]+(d[:,2,:]-d[:,1,:])*v for v in u],axis=1)
    curves['ideal']=np.broadcast_to((2*np.log(Q/(1-Q)))[None,:,None],(2,5,16))
    out={}
    for m in METHODS:
        co=np.full_like(comp,2*np.log(4.)) if m=='ideal' else comp
        out[m]={'isolated':curves[m][:,INNER,:].tolist(),'conflict':(curves[m][:,ACTIVE,:]+SIGN[ACTIVE][None,:,None]*co[:,None,:]).tolist()}
    return out

def forecast(t):
    checked_training(t)
    return {'kind':'locked_forecasts','identity':t['identity'],'training_ids':t['ids'],'training_sha256':digest(t),'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'predictions':predict(t)}

def order_changes(error):
    # role, level, style, rule order, display order, code; 1 minus 0, other axes fixed.
    v=error.reshape(error.shape[:2]+(2,2,2,2))
    return {'rule_1_minus_0_by_role_level_style_display_code':(v[:,:,:,1]-v[:,:,:,0]).tolist(),
            'display_1_minus_0_by_role_level_style_rule_code':(v[:,:,:,:,1]-v[:,:,:,:,0]).tolist()}

def losses(pred,e,indices):
    obs={'isolated':finite(e['isolated'],(16,2,2,16))[indices], 'conflict':finite(e['conflict'],(16,2,4,16))[indices]}
    iso_ref=finite(e['isolated_references'],(16,2,2,2,16))[indices]
    require(np.allclose(iso_ref[:,:,:,0]-iso_ref[:,:,:,1],obs['isolated'],rtol=0,atol=1e-10),'isolated reference mismatch')
    ref=finite(e['conflict_references'],(16,2,4,3,16))[indices]
    require(np.allclose(ref[:,:,:,0]-ref[:,:,:,1]+ref[:,:,:,2],obs['conflict'],rtol=0,atol=1e-10),'conflict reference mismatch')
    result={}
    for m in METHODS:
        pp=pred[m];out={}
        for key,which in [('isolated',[0,1]),('conflict_interior',[1,2]),('conflict_endpoint',[0,3])]:
            base='isolated' if key=='isolated' else 'conflict'
            target=obs[base][:,:,which,:];guess=np.asarray(pp[base])[:,which,:]
            error=target-guess[None]
            out[key]={'role_variant_mae':np.abs(error).mean(axis=(0,2)).tolist(),'mae':float(np.abs(error).mean()),'gap_mae':float(np.abs(error[:,0]-error[:,1]).mean()),'signed_role_error':(-error).mean(axis=(0,2,3)).tolist()}
        result[m]=out
    return result

def detail(pred,e):
    out={}
    for m in METHODS:
        out[m]={}
        for kind,qs in [('isolated',Q[INNER]),('conflict',Q[ACTIVE])]:
            obs=np.asarray(e[kind]);guess=np.asarray(pred[m][kind]);err=guess[None]-obs
            refs=np.asarray(e[kind+'_references'])
            out[m][kind]={'reliabilities':qs.tolist(),'variant_order':'style,rule_order,display_order,code; final axis fastest','observed_mean':obs.mean(axis=0).tolist(),'forecast_mean':guess.tolist(),'signed_error':err.mean(axis=0).tolist(),'mae':abs(err).mean(axis=0).tolist(),'reference_component_mean':refs.mean(axis=0).tolist(),'reference_components':['target_minus_withheld','alternative_minus_withheld']+(['target_reference_minus_alternative_reference'] if kind=='conflict' else []),'order_residual_changes':order_changes(err.mean(axis=0))}
    return out

def evaluate(t,f,e,locked_sha,evaluation_sha,draws=10000):
    require(digest(f)==locked_sha,'forecast lock mismatch')
    require(isinstance(evaluation_sha,str) and digest(e)==evaluation_sha,'external evaluation binding mismatch')
    require(f==forecast(t),'changed training/implementation/predictions')
    require(set(e)=={'kind','ids','identity','isolated','isolated_references','conflict','conflict_references','native_interpretation_boundary'} and e['kind']=='evaluation','evaluation schema')
    require(e['identity']==t['identity'] and len(e['ids'])==len(set(e['ids']))==16 and not set(e['ids'])&set(t['ids']),'evaluation identity/split')
    require(isinstance(draws,int) and draws>=20,'bootstrap draws')
    point=losses(f['predictions'],e,np.arange(16));rng=np.random.Generator(np.random.PCG64(241402));boot=[]
    for _ in range(draws):
        it=rng.integers(0,16,16);ie=rng.integers(0,16,16)
        boot.append(losses(predict(t,it),e,ie))
    for m in METHODS:
        for task in point[m]:
            for key in ('mae','gap_mae'):
                vals=np.array([b[m][task][key] for b in boot]);point[m][task][key+'_interval']=np.quantile(vals,[.025,.975]).tolist()
            for ref in ('role_line','shared_curve'):
                vals=np.array([b[m][task]['mae']-b[ref][task]['mae'] for b in boot])
                point[m][task]['mae_minus_'+ref]={'estimate':point[m][task]['mae']-point[ref][task]['mae'],'interval':np.quantile(vals,[.025,.975]).tolist()}
    return {'status':'exploratory supplement conditional on external admission','forecast_sha256':locked_sha,'evaluation_sha256':digest(e),'draws':draws,'results':point,'by_level_role_variant':detail(f['predictions'],e),'native_interpretation_boundary':e['native_interpretation_boundary']}

def export_native(root,decision_path,receipt):
    # Custodian process only, never invoked by forecast(). Requires separately trusted receipt.
    from wf.research.source_role import analysis as a, score as s, stimuli as st
    root=Path(root);commit=receipt['run_commit']
    require(receipt['model']==st.MODEL and receipt['stage']=='dev','release scope')
    require(receipt['gates_sha256']==s.sha(root/'dev/analysis/gates.json') and receipt['decision_sha256']==s.sha(Path(decision_path)),'release binding')
    decision=s.decision_for(root,'dev',commit,Path(decision_path))
    gate=a.verify_report(root,'dev',commit,decision);require(gate['pass'],'native development not assessable')
    require(gate['decision_sha256']==st.canonical(decision),'native decision digest mismatch')
    parts=a.inputs(root,'dev',commit,decision);data={k:a.arrays(v[1]) for k,v in parts.items()}
    check=a.assess(data,'dev');require(check['pass'],'recomputed native gate failed')
    metrics=s.read(root/'dev/analysis/metrics.json')
    require(all(metrics[k]==v for k,v in check.items()),'original report recomputation changed')
    grid=a.unpack(data['primary']['L'])[0]
    identity={'model':st.MODEL,'readout':'codes','release_sha256':digest(receipt),'decision_sha256':receipt['decision_sha256'],'native_source_hashes':s.source_hashes(),'variants':[list(x) for x in a.VARIANTS]}
    t,e=split(grid,[f['id'] for f in st.families('dev')],identity)
    e['native_interpretation_boundary']={'withheld_interpretations':check['withheld_interpretations'],'dissociation_screen':check['dissociation_screen'],'supplement':'descriptive; original withholding remains binding'}
    return t,e

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    x=sub.add_parser('export');x.add_argument('root');x.add_argument('decision');x.add_argument('release');x.add_argument('train_out');x.add_argument('eval_out');x.add_argument('receipt_out')
    x=sub.add_parser('forecast');x.add_argument('train');x.add_argument('out')
    x=sub.add_parser('evaluate');x.add_argument('train');x.add_argument('forecast');x.add_argument('evaluation');x.add_argument('locked_sha');x.add_argument('evaluation_sha');x.add_argument('out');x.add_argument('--draws',type=int,default=10000)
    args=p.parse_args()
    if args.command=='export':
        t,e=export_native(args.root,args.decision,read(args.release));write(args.train_out,t);write(args.eval_out,e);write(args.receipt_out,{'training_sha256':digest(t),'evaluation_sha256':digest(e),'training_ids':t['ids'],'evaluation_ids':e['ids'],'identity':t['identity'],'native_interpretation_boundary':e['native_interpretation_boundary']})
    elif args.command=='forecast':
        f=forecast(read(args.train));write(args.out,f);print(digest(f))
    else:write(args.out,evaluate(read(args.train),read(args.forecast),read(args.evaluation),args.locked_sha,args.evaluation_sha,args.draws))
if __name__=='__main__':main()
