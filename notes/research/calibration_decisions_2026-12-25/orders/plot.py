import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
ROOT=Path(__file__).resolve().parent
mpl.rcParams.update({'font.size':8.0,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':'#849199','xtick.color':'#40505B',
    'ytick.color':'#1A303E','text.color':'#172F3D','axes.labelcolor':'#172F3D',
    'pdf.fonttype':42,'font.family':'DejaVu Sans'})
data=json.loads((ROOT/'episodes.json').read_bytes())
labels={'native':'Native','escalate':'Switch after failures','mixture':'Per-turn mixture',
        'uniform':'Uniform shuffle','prerequisite':'Prerequisite first'}
fig,axes=plt.subplots(1,3,figsize=(7.3,2.75),gridspec_kw={'width_ratios':[1,1.15,1.15]})
fig.subplots_adjust(left=.185,right=.985,top=.76,bottom=.28,wspace=.2)
for ax,col,heading,subtitle,color in zip(axes,['none','benefit','penalty'],
    ['A   No verifier','B   Verifier saving','C   Objective penalty'],
    ['Interactions','No verifier − omitted','Shown − omitted'],['#435766','#007367','#AA4F14']):
    ax.text(0,1.20,heading,transform=ax.transAxes,fontsize=8.8,fontweight='bold')
    ax.text(0,1.07,subtitle,transform=ax.transAxes,color='#495D6A',fontsize=7.6)
    ax.set_yticks(range(5),list(labels.values()) if ax==axes[0] else ['']*5)
    ax.set_ylim(4.49,-.49)
    ax.set_xlim((0,18) if col=='none' else (-5.7,8.75))
    ax.tick_params(axis='y',length=0)
    ax.tick_params(axis='x',length=2)
    ax.xaxis.set_major_locator(MultipleLocator(5 if col=='none' else 4))
    ax.grid(axis='x',color='#D8E2E8',lw=.55)
    if col!='none': ax.axvline(0,lw=.8,color='#506575')
    for i,name in enumerate(labels):
        m=data[name][col]
        lo,hi=m['range']
        cis=[m['lo_ci'],m['hi_ci']]
        for j,ci in enumerate(cis[:1] if lo==hi else cis):
            y=i if lo==hi else i+(-.13 if j==0 else .13)
            ax.plot(ci,[y,y],color='#243C49',lw=.9,zorder=4,marker='|',ms=3.2,mew=.8)
        if lo==hi: ax.scatter([lo],[i],marker='o',s=15,c=color,zorder=5)
        else: ax.plot([lo,hi],[i,i],solid_capstyle='round',lw=3.5,color=color,zorder=5)
fig.legend([Line2D([],[],color='#425666',lw=0,marker='o',ms=4),Line2D([],[],color='#425666',lw=3.5),
            Line2D([],[],color='#243C49',lw=.9,marker='|',ms=4)],
           ['Exact mean','Outer bounds','95% interval for mean or endpoint'],
           frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.53,.0),fontsize=7.7)
fig.savefig(ROOT/'orders.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(ROOT/'orders.png',dpi=180)
