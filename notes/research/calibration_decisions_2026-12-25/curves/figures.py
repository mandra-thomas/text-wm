"""Generate one two-column vector figure per model."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from curves import AXES
out=Path('results')
figdir=Path('figures');figdir.mkdir(exist_ok=True)
def rows(filename):
    with (out/(filename+'.csv')).open() as f:return list(csv.DictReader(f))
sweep=rows('thresholds')
mix=rows('mixtures')
diff=rows('differences')
summary=json.loads((out/'metrics.json').read_text())
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'axes.linewidth':.6,'xtick.labelsize':7,'ytick.labelsize':7})
def read(r,k):
    return np.array([float(x[k]) for x in r])
colors=['#173c6a','#c34719']
labels=['Qwen3.5-9B','Qwen3-8B','Mistral-7B','Gemma-4-31B']
for (model,data),label in zip(summary['models'].items(),labels):
    fig,axs=plt.subplots(2,4,figsize=(7.6,3.98),gridspec_kw={'wspace':.47,'hspace':.42})
    fig.subplots_adjust(left=.075,bottom=.14,right=.984,top=.819)
    for j,title in enumerate(['Common cutoff','Candidate acceptance','Infeasible acceptance','Menu coverage']):
        a,b=axs[:,j];a.set_title(title,pad=6,fontweight='bold')
        for ax in (a,b):
            ax.tick_params(length=2,pad=2)
            ax.grid(axis='y',alpha=.28,lw=.5);ax.set_axisbelow(True)
            if j:
                ax.set_xlim(-.01,1.01);ax.set_xticks([0,.5,1]);ax.xaxis.set_major_formatter(PercentFormatter(1,0))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        a.set_ylim(-.035,1.035);a.set_yticks([0,.5,1]);a.yaxis.set_major_formatter(PercentFormatter(1,0))
        if j==0:
            a.set_ylabel('First-action failure')
            b.set_ylabel('All rejected')
            b.set_ylim(-.035,1.035);b.set_yticks([0,.5,1]);b.yaxis.set_major_formatter(PercentFormatter(1,0))
            b.set_xlabel('Score threshold (nats)')
            subset=[r for r in sweep if r['model']==model and r['prompt'] in ('blind','aware') and np.isfinite(float(r['cutoff']))]
            lim=read(subset,'cutoff');lo,hi=lim.min(),lim.max()
            pad=(hi-lo)*.025
        else:
            b.axhline(0,lw=.7,color='0.3');b.set_ylim(-1.02,1.02)
            b.set_yticks([-1,-.5,0,.5,1]);b.set_yticklabels(['−100','−50','0','50','100'])
            b.set_xlabel('Matched rate')
            if j==1:b.set_ylabel('Gap (points)',labelpad=1)
            rs=[r for r in diff if r['model']==model and r['contrast']=='aware-blind' and r['axis']==AXES[j-1]]
            main=[r for r in rs if r['representative']=='strictest'];alt=[r for r in rs if r['representative']=='permissive']
            x=read(main,'q');b.fill_between(x[5:96],read(main[5:96],'central_lo'),read(main[5:96],'central_hi'),color='#d0dfed',lw=0)
            b.plot(x,read(main,'difference'),lw=1.3,c='#282f3a')
            b.plot(x,read(alt,'difference'),lw=.9,ls=':',c='#9d4d87')
        for p,color in zip(['blind','aware'],colors):
            if not j:
                rr=[r for r in subset if r['prompt']==p][::-1]
                x=np.r_[lo-pad,read(rr,'cutoff'),hi+pad]
                for ax,metric in [(a,'failure'),(b,'rejection')]:
                    y=read(rr,metric)
                    ax.step(x,np.r_[int(metric=='failure'),y,y[-1]],where='post',lw=1.3,c=color)
                    ax.axvline(data['cutoffs'][p],ls=':',lw=.9,c=color)
                    ax.set_xlim(lo-pad,hi+pad)
            else:
                rr=[r for r in mix if r['model']==model and r['representative']=='strictest' and r['prompt']==p and r['axis']==AXES[j-1]]
                a.plot(read(rr,'q'),read(rr,'failure'),color=color,lw=1.4)
    handles=[Line2D([],[],c=colors[0],label='Omitted'),Line2D([],[],c=colors[1],label='Shown'),
             Line2D([],[],c='#282f3a',label='Shown minus omitted'),
             Line2D([],[],c='#9d4d87',ls=':',label='Permissive plateau'),
             Patch(color='#d0dfed',label='Joint 95% band (5–95%)')]
    fig.suptitle(label+'   /   180 paired crafting openings',x=.08,y=.995,ha='left',fontweight='bold',fontsize=10)
    fig.legend(handles=handles,ncol=5,loc='upper center',bbox_to_anchor=(.514,.946),frameon=False,
               columnspacing=1.3,handlelength=1.8,fontsize=7.5)
    fig.savefig(figdir/(model+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    if model=='qwen3.5-9b':fig.savefig(figdir/'preview.png',dpi=160)
    plt.close(fig)
