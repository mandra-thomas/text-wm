"""Empirical cutoff envelopes on the original 96 uninspected reversed pairs."""
import argparse,csv
from replay import SCORES, load
from itertools import groupby
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def make(repo,out):
    data = load(repo, SCORES)['scores']
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.8),sharex=True,sharey=True,layout='constrained')
    for ax,(m,title) in zip(axes,[('gemma4-31b-it','Gemma-4-31B'),('qwen3.8-27b','Qwen3.8-27B')]):
        obs=[];src=data[m]['evaluation']
        for cue,numerator in [('A',1),('B',9)]:
            success=src[f'goal|-2|H0|{cue}|s'];failure=src[f'goal|-2|H0|{cue}|f']
            for (ys,ns),(yf,nf) in zip(success,failure,strict=True):
                obs.append((ys-ns-yf+nf,numerator))
        assert len(obs)==192
        groups=[(len(g),sum(p for _,p in g)) for _,z in groupby(sorted(obs),lambda v:v[0]) for g in [list(z)]]
        for cents in range(101):
            # Each row has equal mass. All payoffs in cents before normalization.
            attempt=sum(10*p for _,p in obs);total_pass=len(obs)*cents
            score=attempt;inc=dec=max(attempt,total_pass)
            for n,wins in groups:
                score+=n*cents-10*wins
                inc=max(inc,score)
                dec=max(dec,attempt+total_pass-score)
            blind=max(attempt,total_pass)
            assert inc==blind
            norm=100*len(obs);oracle=sum(max(10*p,cents) for _,p in obs)
            rows.append(dict(model=m,price=cents/100,blind=blind/norm,increasing=inc/norm,decreasing=dec/norm,oracle=oracle/norm))
        sub=[x for x in rows if x['model']==m]
        for k,c,ls,label in [('oracle','#12644b','-','Known law and cue'),('decreasing','#b55324','--','Best decreasing'),('increasing','#244b82','-.','Best increasing = blind')]:
            ax.plot([x['price'] for x in sub],[x[k] for x in sub],c=c,ls=ls,lw=1.9,label=label)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Guaranteed payoff');ax.grid(axis='y',alpha=.16)
        ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8)
    axes[0].set_ylabel('Expected payoff');axes[0].legend(frameon=False,fontsize=7,loc='upper left')
    fig.savefig(out/'price_curve.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    with (out/'price_curve.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    make(args.repo, args.out)
