"""Paired effect of swapping answer codes on both competing-sources controls."""
import numpy as np
from audit import CSA,OUT,load,csa_rows,csa_estimates,pairs,stats
import csv

def run():
    rows=[]
    for model in load(CSA/'CSA_analysis/metrics.json')['models']:
        folder=CSA/'scores'/model
        meta=load(folder/'run_meta.json')
        load(folder/'gates.json')
        for split in ('dev','conf'):
            cells,_,_=csa_rows(model,split,meta)
            controls,_=csa_estimates(cells,split)
            for k in ['G2','GC']:
                delta=controls[k+'/mapping1']-controls[k+'/mapping0']
                rows.append(dict(model=model,split=split,control=k,**stats(pairs(delta))))
    with open(OUT/'mapping_contrasts.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    run()
