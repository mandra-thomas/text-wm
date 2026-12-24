"""Reproduce reported pooled estimates and interval endpoints from public game totals."""
import argparse
import json
from pathlib import Path
import numpy as np


def verify(path):
    data=json.loads(Path(path).read_text())
    checked=0
    selectors={'signed':('items','delta'), 'absolute':('items','absolute_delta'),
               'candidate_corruption':('items','joint_corruption'),
               'candidate_correction':('items','joint_correction'),
               'candidate_net_harm':('items','joint_net_harm'),
               'pair_corruption':('pairs','corruption'),'pair_correction':('pairs','correction')}
    selectors.update({k:('menus','joint',k) for k in
                      ('corruption','correction','net_harm','cost_change','regret','changed')})
    for cells in data['models'].values():
        for cell in cells.values():
            records=cell['per_game_sufficient']; families=sorted(records)
            method=cell['intervals']; rng=np.random.default_rng(method['seed'])
            weights=rng.multinomial(len(families),np.full(len(families),1/len(families)),size=method['draws'])
            for name,selector in selectors.items():
                totals=[]
                for family in families:
                    row=records[family]
                    for key in selector: row=row[key]
                    totals.append(row)
                sums=np.array([r['sum'] for r in totals]); ns=np.array([r['n'] for r in totals])
                if ns.sum()==0: continue
                target=method['metrics'][name]
                if not np.isclose(sums.sum()/ns.sum(),target['estimate'],atol=2e-13,rtol=2e-13):
                    raise ValueError('Estimate mismatch '+name)
                den=weights@ns
                draws=np.divide(weights@sums,den,out=np.full(len(den),np.nan),where=den>0)
                if target['lower'] is not None:
                    bounds=np.quantile(draws[np.isfinite(draws)],[.025,.975])
                    if not np.allclose(bounds,[target['lower'],target['upper']],atol=2e-13,rtol=2e-13):
                        raise ValueError('Interval mismatch '+name)
                checked+=1
    return checked


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metrics',type=Path);a=p.parse_args()
    print(f'Verified {verify(a.metrics)} pooled estimates and all available corresponding intervals')
