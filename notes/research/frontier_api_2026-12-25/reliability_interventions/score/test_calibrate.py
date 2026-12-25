"""Offline oracle and no-leakage tests for the prospective score assessment."""
import itertools,json,sys,tempfile
from pathlib import Path
import numpy as np
import calibrate as c

def check(test,msg):
    if not test:raise ValueError(msg)
def verify_numeric():
    # Independently enumerate weighted training gains, including empty resampled folds.
    rng=np.random.default_rng(9)
    for k in (2,4):
        for _ in range(30):
            z=rng.integers(-3,4,size=(8,k)).astype(float);g=c.GAIN[:k]
            tr=np.array([1,3,5]);weights=rng.integers(0,3,size=(7,8))
            weights[1]=0
            cuts=c.fit(z,g,tr,weights)
            for j,w in enumerate(weights):
                candidates=sorted(set(z[tr[w[tr]>0]].ravel()),key=lambda x:(abs(x),x))
                choice=float('inf');best=0
                for t in candidates:
                    gain=sum(int(w[i])*sum(g[z[i]>t])for i in tr)
                    if gain>best:best,choice=gain,t
                check(choice==cuts[j],'training optimizer')
            other=z.copy();other[[0,2,4,6,7]]=1.e5
            check(np.array_equal(cuts,c.fit(other,g,tr,weights)),'test leakage')
    # For two missing values, extreme completions can attain each ceiling endpoint.
    z=np.array([[1.,np.nan],[np.nan,1.],[-1.,0.]])
    vals=[]
    for a,b in itertools.product((-5,-1,0,1,5),repeat=2):
        trial=z.copy();trial[np.isnan(trial)]=[a,b]
        vals.append(max(.5+.2*np.mean((trial[:,0]>v).astype(int)-(trial[:,1]>v)) for v in np.unique(trial)))
    np.testing.assert_allclose(c.ceiling(z,c.GAIN[:2]),[min(vals),max(vals)])
    vals={k:{'mean':[.05,.05],'outer95':[.001,.1]} for k in ('reversed','positive','settled_success','settled_failure')}
    vals['random_absolute_gap']={'outer95':[-1,-.1]}
    check(all(c.decision(vals).values()),'boundary gain')
    vals['settled_failure']['outer95'][0]=-.02
    check(not all(c.decision(vals).values()),'strict preservation')
    vals['settled_failure']['outer95'][0]=0
    vals['reversed']['mean'][0]=.0499
    check(not all(c.decision(vals).values()),'materiality')
    vals['reversed']['mean'][0]=.05
    vals['random_absolute_gap']['outer95'][1]=0
    check(not all(c.decision(vals).values()),'strict random')
def test_fixture(package,house):
    import importlib.util
    spec=importlib.util.spec_from_file_location('fixture_render',package/'panels.py')
    render=importlib.util.module_from_spec(spec);spec.loader.exec_module(render);render.configure(house)
    with tempfile.TemporaryDirectory() as tmp:
        live=Path(tmp)
        check(c.run(live,package,house)=={},'premature result')
        d=live/'deepseek-flash'/'none';d.mkdir(parents=True)
        def write(stage,kind,obj):(d/f'hetero_score_{stage}.{kind}.json').write_text(json.dumps(obj))
        for stage in ('core8','fixed8','to24'):
            rows=[]
            for r in render.build('hetero_prediction_'+stage):
                t,h,l,a=r['treatment'],r['hist'],r['level'],r['cue']
                signal=1 if a=='A'else -1
                if h!='H0':v=1 if h=='Hs'else -1
                elif t in ('original','sham','repeat'):v=signal
                else:v=np.sign(l)*signal
                for pol in ('s','f'):
                    rows.append({**{k:r[k] for k in ('family','section','treatment','hist','level','cue','prior','posterior')},
                                 'readout':pol,'odds':float(v if pol=='s'else -v),'id':r['id']+'_'+pol})
            write(stage,'observations',rows);write(stage,'summary',{})
        write('pilot','summary',{'gate':{'score':False}})
        try:c.run(live,package,house)
        except ValueError:pass
        else:raise AssertionError('Rejected pilot admitted')
        write('pilot','summary',{'gate':{'score':True}})
        out=c.run(live,package,house);json.dumps(out,allow_nan=False)
        check(len(out)==3,'missing expansion')
        for key,data in out.items():
            for label in ('positive','reversed','common'):
                inc=data['treatments']['table'][label]['increasing']
                np.testing.assert_allclose(inc['ceiling'],[.7,.7]);np.testing.assert_allclose(inc['heldout']['value'],.7)
            before=data['treatments']['sham']
            np.testing.assert_allclose(before['common']['increasing']['ceiling'],[.5,.5])
            np.testing.assert_allclose(before['reversed']['decreasing']['heldout']['value'],.7)
            if key.endswith('core8'):
                for trial in data['selectivity'].values():check(trial['all_criteria_met'],'oracle should pass joint rule')
            else:check('selectivity' not in data,'mismatched controls admitted')
        x=np.tile([1.,-1.,-1.,1.],(8,1));x[0,0]=np.nan
        p=c.policies(x,[(np.arange(4),np.arange(4,8)),(np.arange(4,8),np.arange(4))])
        check(isinstance(p['positive']['increasing']['heldout'],str),'hidden deletion')
        check(isinstance(p['reversed']['increasing']['heldout'],dict),'unaffected law lost')
        print('Oracle scored',len(out),'tiers and',len(data['treatments']),'formats')
if __name__=='__main__':
    verify_numeric();test_fixture(*map(Path,sys.argv[1:]))
    print('Calibration and joint-rule checks passed')
