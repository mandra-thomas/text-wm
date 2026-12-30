"""Make the score-plane plot from the published exchange records."""
from pathlib import Path
import json,gzip
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
rows=json.load(gzip.open(root/'exchanges.json.gz'))
fig,axes=plt.subplots(1,2,figsize=(9.3,4.95))
fig.subplots_adjust(left=.085,right=.977,bottom=.23,top=.86,wspace=.19)
palette=['#097873','#bc4c1c']
pts={}
for form in ['table','tickets']:
    for m in ['aligned','swapped']:
        z=[r for r in rows if r['model']=='gemma' and r['form']==form]
        c=np.array([r['center_'+m] for r in z])
        d=np.array([r['gap_'+m] for r in z])
        pts[form,m]=c+d/2,c-d/2
lim=5*np.ceil((max(np.max(np.abs(v)) for v in pts.values())+1)/5)
for ax,form,title in zip(axes,['table','tickets'],['Count tables','Tickets']):
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal')
    for sign in [-1,1]:
        ax.fill_between([0,sign*lim],0,sign*lim,color='#edf0f3',lw=0)
    ax.plot([-lim,lim],[-lim,lim],lw=.85,color='#697885',ls='--')
    ax.axhline(0,lw=.8,color='#475867')
    ax.axvline(0,lw=.8,color='#475867')
    for m,color in zip(['aligned','swapped'],palette):
        ax.scatter(*pts[form,m],s=9,color=color,alpha=.46,linewidths=0)
    for x,y,txt in [(.04,.93,'No / Yes'),(.96,.93,'Yes / Yes'),(.04,.04,'No / No'),(.96,.04,'Yes / No')]:
        ax.text(x,y,txt,ha='left' if x<.5 else 'right',va='bottom',transform=ax.transAxes,color='#314357',
                fontsize=8.7,bbox=dict(boxstyle='round,pad=.2',fc='white',ec='none',alpha=.86))
    ax.set_xlabel('Code A score (nats)',fontsize=10)
    ax.set_title(title,pad=10,fontsize=12,fontweight='bold',color='#1b3345')
    for s in ax.spines.values():s.set_color('#a5b0ba')
    ax.tick_params(labelsize=8,colors='#35485b')
axes[0].set_ylabel('Code B score (nats)',fontsize=10)
fig.legend(handles=[Line2D([],[],ls='',marker='o',color=c,markersize=6,label=l) for c,l in zip(palette,['Aligned','Exchanged'])]+
        [Line2D([],[],ls='--',color='#697885',lw=.9,label='Equal scores'),mpl.patches.Patch(color='#edf0f3',label='Same choice for A and B')],
        loc='lower center',ncol=4,frameon=False,fontsize=9,bbox_to_anchor=(.5,.022))
fig.savefig(root/'score_plane.png',dpi=175,facecolor='white')
