"""Checks on the original strict rules, exhaustively bounded menu replay and archived score vectors."""
import copy
from collections import defaultdict
from itertools import product
import json,math,subprocess,sys
from pathlib import Path
import unittest
import analysis as A
import downstream as D
import robust_downstream as B
from verify import fake
from panels import state

REV='30174c3e4c7107b8745f556dd94f7dd009608bc8'
DIAG='notes/research/calibration_decisions_2026-12-25/orders/diagonals.json'


def fixture():
    return [fake(r) for tier in ('craft_1','craft_2') for r in A.load(tier)]


def run_validation():
    rows=fixture()
    strict=D.analyze(rows,A.parse,A.metric)
    report=B.analyze(rows)
    for arm in B.ARMS:
        for p in B.POLICIES:
            for k in B.KEYS:
                oldkey=k if k!='regret' else 'executed_failure'
                if report['arms'][arm][p+'/'+k]['mean_bounds']!=strict[arm][p][oldkey]['mean_bounds']:
                    raise ValueError('complete-data replay changed')
        for key,b in report['arms'][arm]['forecast']['loss_bounds'].items():
            if max(abs(x-y) for x,y in zip(b,strict[arm]['predictive_test'][key]['mean_bounds']))>1e-12:
                raise ValueError('complete-data forecast changed')
    chosen=next(r for r in rows if r['stage']=='opening' and r['unit']==4 and r['arm']=='aware' and A.parse(r)==1)
    chosen['result']['text']='Yes.'
    failure=D.analyze(rows,A.parse,A.metric)
    if failure.get('status')!='not assessable with incomplete menus':
        raise ValueError('strict regression')
    robust=B.analyze(rows)
    alt=B.analyze(rows,True)
    if not (robust['unresolved']==1 and alt['unresolved']==0):
        raise ValueError('period behavior')
    return dict(strict_status=failure['status'],case='one terminal period',scheduled=robust['scheduled'],
                menus=robust['menus'],incomplete_menus=robust['incomplete_menus'],
                strict_missing=robust['unresolved'],period_missing=alt['unresolved'],
                identified_execution=sum(robust['arms'][a]['original/executed_failure']['identified'] for a in B.ARMS),
                identified_rejection=sum(robust['arms'][a]['original/all_rejected']['identified'] for a in B.ARMS))


def historical():
    data=json.loads(subprocess.check_output(['git','show',REV+':'+DIAG]))
    counts=defaultdict(lambda:defaultdict(int))
    subsets=defaultdict(list)
    for i,g in enumerate(data):
        for key in ('AA','BB','NN'):
            step=g[key]['trace'][0]
            truth=tuple(map(int,step['feas']))
            full=tuple(int(v>step['scores']['tau']) for v in step['scores']['L'])
            if B.decision(full,truth,'original')[3]!=1-int(step['ok']):
                raise ValueError('observed historical action mismatch')
            complete=B.menu(full,truth)
            for kind in ('one','targeted','all'):
                bits=list(full)
                if kind=='one':
                    bits[i%len(bits)]=None
                elif kind=='targeted':
                    if not step['ok']:
                        bits[step['chosen_idx']]=None
                        bits[-1]=None
                else:
                    bits=[None]*len(bits)
                bounds=B.menu(bits,truth)
                if not all(bounds[k][0]<=v[0]<=bounds[k][1] for k,v in complete.items()):
                    raise ValueError('archived truth outside menu bounds')
                group=counts[kind]
                group['menus']+=1
                group['missing_bits']+=bits.count(None)
                for out in ('executed_failure','all_rejected','harmful_fallback','wrong_accept','regret'):
                    z=bounds['original/'+out]
                    group[out+'_identified']+=int(z[0]==z[1])
                if kind=='targeted':
                    subsets[key,g[key]['depth'],truth].append((i%30<15,tuple(bits),full))
    n=0
    for (_,_,truth),entries in subsets.items():
        train,test=[[r for r in entries if r[0]==part] for part in (True,False)]
        if not train or not test:
            raise ValueError('insufficient archive controls')
        actual=B.bounds([r[2] for r in train],[r[2] for r in test],truth)
        partial=B.bounds([r[1] for r in train],[r[1] for r in test],truth)
        for k,b in actual['risk'].items():
            lo,hi=partial['risk'][k]
            if not lo-1e-12<=b[0]<=hi+1e-12:
                raise ValueError('archive forecast out of bounds')
            n+=1
    return dict(archive=REV,model='qwen3.5-9b',artificial_omissions=dict(counts),prediction_checks=n)


class Audit(unittest.TestCase):
    def test_strict(self):
        self.assertEqual(run_validation()['scheduled'],1472)

    def test_archive(self):
        self.assertEqual(historical()['artificial_omissions']['one']['menus'],540)

    def test_partial(self):
        for n in (4,7,8):
            truth=(0,)*(n//2)+(1,)*(n-n//2)
            x=B.menu((None,)*n,truth)
            self.assertEqual(x['last_fallback_minus_original/executed_failure'],(-1,0))
            self.assertEqual(x['prerequisite_first_minus_original/executed_failure'],(-1,0))
            self.assertEqual(B.menu((1,)+(None,)*(n-1),truth)['original/executed_failure'],(1,1))

    def test_training(self):
        train=[(None,0,None,1),(1,0,0,None),(0,0,0,0)]
        test=[(None,0,0,1),(0,None,1,1)]
        truth=(0,0,1,1)
        out=B.bounds(train,test,truth)
        wide=B.bounds(train,test,truth,1)
        empirical=defaultdict(list)
        for cells in product(*(list(B.completions(v)) for v in train+test)):
            fit=D.estimate(cells[:3],truth)
            y=[B.decision(v,truth,'original')[3] for v in cells[3:]]
            scores={m:sum((fit[m]-z)**2 for z in y)/len(y) for m in B.METHODS}
            for m,v in scores.items():
                empirical[m+'_loss'].append(v)
                if m!='joint':
                    empirical[m+'_minus_joint_loss'].append(v-scores['joint'])
        for k,v in empirical.items():
            self.assertAlmostEqual(out['risk'][k][0],min(v))
            self.assertAlmostEqual(out['risk'][k][1],max(v))
            self.assertLessEqual(wide['risk'][k][0]-1e-12,min(v))
            self.assertGreaterEqual(wide['risk'][k][1]+1e-12,max(v))

    def test_forecast_all_missing(self):
        x=[(None,)*8]*24
        out=B.bounds(x,x,(0,)*4+(1,)*4)
        self.assertFalse(out['exact_enumeration'])
        for method in B.METHODS:
            self.assertEqual(out['risk'][method+'_loss'],(0.,1.))

    def test_parse(self):
        cases=[('Yes',1,1),(' No\n',0,0),(' Yes. ',None,1),('No.',None,0),('No!',None,None),
               ('yes',None,None),('Yes. Explanation',None,None),('',None,None)]
        for text,a,b in cases:
            item=dict(result=dict(text=text,status='completed'))
            self.assertEqual(B.parse(item),a)
            self.assertEqual(B.parse(item,True),b)
            item['result']['status']='truncated'
            self.assertIsNone(B.parse(item,True))

    def test_progress(self):
        from panels import advance
        st=state(4)
        st.step=lambda action:(True,'')
        with self.assertRaises(ValueError):
            advance(st,1)

if __name__=='__main__':
    if '--report' in sys.argv:
        print(json.dumps(dict(single=run_validation(),historical=historical()),indent=2,sort_keys=True))
    else:
        unittest.main()
