"""Read one numerical dictionary-exchange release, then replay all policies by arm."""
from pathlib import Path
from calibrate import panel
from replay import check
import sys,json
def compare(data,ref):
    arms={}
    for arm in sorted(ref['arms']):
        rows=[[r['i'],r['rule'],r['first'],r['cue'],r['pol'],round(1e6*r['score'])] for r in data['rows'] if r['arm']==arm and 'probe' not in r]
        assert len(rows)==768
        d,_=panel(rows,20,4)
        check(rows,d)
        previous=ref['arms'][arm]['orders']
        for order in ['first','second','average']:
            assert previous[order]['joint']==d[order]['joint']
            for r in ['18','10','2']:
                assert abs(d[order][r]['gap']['mean']-previous[order][r]['gap']['mean'])<1e-10
        arms[arm]=d
    # A supplementary intervention averages over both dictionaries at fixed code.
    # Doubling the input precision preserves all half-micro-nat ties in the pair.
    k=lambda r:(r['i'],r['rule'],r['first'],r['cue'],r['pol'])
    index={(r['arm'],k(r)):round(r['score']*1e6) for r in data['rows'] if 'probe' not in r}
    keys=[z for arm,z in index if arm=='aligned']
    both=[[*z,index['aligned',z]+index['swapped',z]] for z in keys]
    d,_=panel(both,20,4)
    check(both,d)
    for method in d.values():
        for r in ['18','10','2']:
            gap=method[r]['gap']
            gap['mean']/=2
            for field in ['interval','blocks']:gap[field]=[x/2 for x in gap[field]]
    for r in ['18','10','2']:
        expected=(arms['aligned']['average'][r]['gap']['mean']+arms['swapped']['average'][r]['gap']['mean'])/2
        assert abs(d['average'][r]['gap']['mean']-expected)<1e-10
    arms['both_mappings']=d
    return arms
if __name__=='__main__':
    src=Path(sys.argv[1])
    data=json.loads((src/'data.json').read_bytes())
    ref=json.loads((src/'metrics.json').read_bytes())['results']
    print(json.dumps(compare(data,ref),indent=2,sort_keys=True))
