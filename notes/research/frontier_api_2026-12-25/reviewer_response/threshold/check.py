"""Compare independent outputs with the published numerical results, after analysis."""
from analyze import HERE, MODEL, load, dump, sha, ARMS, LAWS, np, Path, sys, defaultdict

q=Path(sys.argv[1])/'reliability_interventions/live'
d=q/MODEL/'none'
out=Path(sys.argv[2]) if len(sys.argv)>2 else HERE
ours=load(out/'metrics.json')
checks=defaultdict(int);files={}
def source(f):
    files[str(f.relative_to(q))]=sha(f)
    return load(f)
def same(key,a,b):
    if isinstance(a,dict):a=a['mean']+a['outer95'];b=b.get('mean',b.get('bounds'))+b['outer95']
    if not np.allclose(a,b,rtol=0,atol=1e-12):raise ValueError((key,a,b))
    checks[key]+=1
def check_scores(summ,est):
    for token,v in summ.items():
        section,t,h,law,prior,k=token.split('|')
        t=t.replace('factorial interaction','interaction')
        if section=='offset':continue
        if section=='core' and k=='fixed_posterior_diff':
            name='route_low' if law=='1/10' else 'route_high'
        elif section=='core' and law=='both':
            if k.endswith('unidentified'):continue
            name={'M':'margin','B':'persistent','R':'responsive','strict_both':'joint'}.get(k,k.replace('_wrong','_wrong_order').replace('_tie','_tied'))
        elif section=='core':
            name=('favorable_' if law=='2' else 'reversed_')+('D' if k=='gap' else k)
        elif section=='random':
            if k=='oracle_loss':continue
            name={'absolute_gap':'random_abs','gap':'random_D','payoff':'random_payoff','fixed_posterior_diff':'random_D'}[k]
        else:
            name=('settled_success' if h=='Hs' else 'settled_failure')+{'payoff':'','gap':'_D','fixed_posterior_diff':'_D','oracle_loss':'_loss'}[k]
        same('score '+section,est[t][name],v)

def check_generated(summ,est):
    for token,v in summ.items():
        t,k=token.rsplit('.',1)
        if k=="above_minus_below":continue
        t=t.replace('.minus_',' minus ').replace('law_main','table main').replace('posterior_main','posterior main')
        if t not in est:
            assert t in ('repeat',) or t.startswith(('above','below','tie'))
            continue
        name={'B':'persistent','M':'margin','R':'responsive','strict':'joint','tie':'margin_tied','wrong':'margin_wrong','oracle_gap':'reversed_oracle_loss',
              'random_gap':'random_D','Hs_gap':'settled_success_D','Hf_gap':'settled_failure_D','Hs_value':'settled_success','Hf_value':'settled_failure'}.get(k,
              k.replace('positive','favorable').replace('_gap','_D').replace('_wrong','_wrong_order').replace('_tie','_tied').replace('_value','_payoff'))
        same('ordinary',est[t][name],v)

cal=source(q/'score_calibration.json')
for tier,alias in [('original8','core8'),('additional16','additional_16'),('cumulative24','cumulative_24')]:
    val=ours['tiers'][tier]['readouts']
    x=val['balanced']
    old=cal[MODEL+'/none/'+alias]
    for t in ARMS:
        for law in (*LAWS,'common'):
            prior=old['treatments'][t]['positive' if law=='favorable' else law]
            same('calibration zero',x['estimates'][t][law+'_payoff' if law!='common' else 'common_zero'],prior['zero'])
            for direction in ('increasing','decreasing'):
                side=prior[direction];z=x['policies'][t][law][direction]
                same('calibration ceiling',[z['ceiling']]*2,side['ceiling'])
                assert z['signed_cutoff']==side['ceiling_signed_cutoff'] and z['signed_cutoffs_by_test_family']==side['cutoffs_signed']
                assert z['empty_weighted_training_folds']==side['resampled_test_folds_without_training']
                for label in (['heldout','favorable','reversed'] if law=='common' else ['heldout']):
                    a=z[label];b=side[{'heldout':'heldout','favorable':'positive_test','reversed':'reversed_test'}[label]]
                    same('heldout and intervals',[a['value'],*a['outer95']],[b['value'],*b['outer95']])
    stage='core8' if tier=='original8' else 'to24'
    scores=source(d/('hetero_score_'+stage+'.summary.json'))
    check_scores((scores if stage=='core8' else scores[alias])['summaries'],x['estimates'])
    if tier!='additional16':
        pred=source(d/('hetero_prediction_'+stage+'.summary.json'))['stages'][stage]
        check_generated(pred['metrics'],val['ordinary']['estimates'])
    if stage=='core8':
        check_scores(source(d/'hetero_score_fixed8.summary.json')['summaries'],x['controls'])
        predc=source(d/'hetero_prediction_fixed8.summary.json')['stages']['fixed8']
        check_generated(predc['metrics'],val['ordinary']['controls'])
        for t in ['both','posterior','table']:
            assert val['ordinary']['selectivity'][t]['passed']==predc['tests'][t]['selective']
            for ref in ['original','sham']:
                a=x['selectivity'][t][ref]['criteria']
                b=old['selectivity'][t][ref]['criteria']
                assert {k.replace('favorable_payoff','positive'):v for k,v in a.items()}==b
                c=val['ordinary']['selectivity'][t][ref]['criteria']
                assert dict(positive_preserved=c['favorable_payoff_preserved'],reversed_gain=c['reversal_material'] and c['reversal_positive'],
                  random_reduced=c['random_reduced'],settled_success_preserved=c['settled_success_preserved'],settled_failure_preserved=c['settled_failure_preserved'])==predc['tests'][t][ref]
                checks['selectivity comparisons']+=2
print(dict(checks))
dump(out/'verification.json',dict(checks=checks,references_sha256=files,max_allowed_difference=1e-12))
