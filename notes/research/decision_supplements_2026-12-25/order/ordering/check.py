"""Offline numerical and policy checks. Run with Python 3.10+ and NumPy."""
from pathlib import Path
import json
import numpy as np
from replay import (REPS,SEED,CAL_SEED,paired_draws,menu,verify_all,
                    prerequisite_first,contrasts,intervals)


def close(x,y,tol=2e-12):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)


def fixtures():
    history = ('- craft valve: requires 1 gear and 1 wire\n'
               '- craft gear: requires 1 wire and 1 iron')
    actions = ['gather sand','craft valve','craft gear','gather iron','gather wire']
    ranks = prerequisite_first(history,'valve',actions)
    # Wire also has a shorter path. Iron precedes it in the incoming order.
    assert ranks==[3,4,2,1,0]
    order = np.array([ranks,ranks])
    s = np.array([[1,2,0,1,3],[0,1,1,0,1]])
    cost = np.array([[1,0,1,1,1],[0,0,1,0,1]])
    for policy in ['first','best']:
        c,passing,a,p = menu(s,1,cost,order,policy)
        verify_all(s,1,cost,order,policy,c,passing,a,p)
        assert passing.sum(1).tolist()==[2,0]
        assert [a.tolist(),p.tolist()]==([[1,0],[4,3]] if policy=='first' else [[1,1],[4,4]])
        close(c['U'],[.5,.4 if policy=='first' else 2/3])
    z = contrasts({o+arm:np.array([.1,.3]) for o in ('N','P','U') for arm in ('A','B')})
    close(z['D'],0)


def bracket_check(rec):
    q = (REPS-1)*np.array([.025,.975])
    b = np.array(rec['brackets'])
    assert b.shape==(2,2) and (np.diff(b.ravel())>=0).all()
    close(b[:,0]+(q%1)*(b[:,1]-b[:,0]),rec['ci'])


def distribution_check(rec,draws):
    bracket_check(rec)
    y = np.concatenate([np.full(n,v) for v,n in rec['frequency']])
    assert len(y)==81 and (np.diff(y)>=0).all()
    close(y.mean(),rec['mean'])
    loo=(y.sum()-y)/80
    close([loo.min(),loo.max()],rec['leave_one_out'])
    return np.asarray(intervals(y[draws].mean(1))['ci'])


def main():
    assert __debug__, 'Run without -O to enable all assertions'
    fixtures()
    report = json.loads(Path(__file__).with_name('results.json').read_text())
    assert (report['replicates'],report['evaluation_seed'],report['calibration_seed'],
            report['stratified_calibration_seed'])==(REPS,SEED,CAL_SEED,CAL_SEED+1)
    assert (report['games'],report['menus'],report['calibration_menus'])==(81,552,129)
    draws = paired_draws()
    errors,checked = [],0
    for model,record in report['models'].items():
        for config,condition in record['conditions'].items():
            metrics = condition['metrics']
            v = {k:m['mean'] for k,m in metrics.items()}
            for k,rec in metrics.items():
                ci = distribution_check(rec,draws)
                errors.append(max(abs(ci-rec['ci'])))
                if k=='D' and config=='main':
                    print(model, 'conditional interaction', round(v[k],6))
                    print('  original limits',np.round(rec['ci'],6))
                    print('  marginal resampling limits',ci.round(6))
            for tag in ('A','B'):
                r=condition['counts'][tag]
                all_menus=r['all']
                for name,count in all_menus.items():
                    assert count==r['passed'][name]+r['rejected'][name]
                for x in (all_menus,r['passed'],r['rejected']):
                    assert x['n']==x['improve']+x['worsen']+x['tie']
                    assert x['tie']==x['unchanged']+x['changed_equal_cost']
                assert all_menus['n']==sum(r[k] for k in ['passing_order_only','default_only','both','neither'])==552
                close(v['G_'+tag],v['N'+tag]-v['P'+tag])
                for o in ('N','P','U'):
                    if config=='main':
                        close(v['verification_gain_'+o+tag],v['unverified_'+o]-v[o+tag])
            for o in ('N','P','U'):
                close(v['delta_'+o],v[o+'A']-v[o+'B'])
            close(v['D'],v['G_A']-v['G_B'])
            close(v['D'],v['delta_N']-v['delta_P'])
            for k in ('D','G_A','G_B'):
                close(v[k],v[k+'_pass']+v[k+'_reject'])
            for k in ('pass','reject'):
                close(v['D_'+k],v['G_A_'+k]-v['G_B_'+k])
            for k,summary in condition.get('concentration',{}).items():
                assert sum(summary[t] for t in ('positive','negative','zero'))==81
                assert sum(d['games'] for d in summary['depth'].values())==81
                close(sum(d['contribution'] for d in summary['depth'].values()),v[k])
                close(sum(d['games']*d['mean'] for d in summary['depth'].values())/81,v[k])
        for key,rec in record['paired_D_changes'].items():
            other=key.removeprefix('main_minus_')
            ci = distribution_check(rec,draws)
            errors.append(max(abs(ci-rec['ci'])))
            close(rec['mean'],record['conditions']['main']['metrics']['D']['mean']-
                  record['conditions'][other]['metrics']['D']['mean'])
        for field in ['calibration','calibration_stratified']:
            for rec in record[field]['metrics'].values():
                bracket_check(rec)
                checked+=1
    print(len(errors),'single-metric frequency tables checked.')
    print('Largest absolute change in a limit after marginal resampling',round(max(errors),6))
    print(checked,'calibration-refit intervals checked from aggregate brackets.')


if __name__=='__main__':
    main()
