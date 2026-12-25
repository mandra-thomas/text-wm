"""Two-column vector figure from the saved utility table."""
import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from analyze import MODELS,LABEL,HERE
out=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'
data={(v['model'],v['readout'],int(v['level'])):v for v in csv.DictReader((out/'utility.csv').open())}
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(7.15,3.46))
axes=fig.subplots(1,2,sharey=True)
fig.subplots_adjust(left=.18,right=.987,top=.775,bottom=.215,wspace=.085)
colors=['#a24825','#006b6b','#1e354a']
for j,(ax,l,oracle) in enumerate(zip(axes,[-2,-1],[.7,.625])):
    y=np.arange(7)[::-1]
    for i,m in enumerate(MODELS):
        row=data[m,'goal',l];lo,hi,orig,top,held=[float(row[x]) for x in ['zero_p025','zero_p975','zero','maximum','held_verb']]
        ax.plot([orig,top],[y[i],y[i]],color='#c8d0d1',lw=.95,zorder=1)
        ax.plot([lo,hi],[y[i],y[i]],color=colors[0],lw=1.5,zorder=3,solid_capstyle='round')
        ax.plot(orig,y[i],'o',ms=4.6,mec='white',mew=.45,mfc=colors[0],zorder=5)
        ax.plot(top,y[i]+.208,'D',ms=4.4,mec='white',mew=.4,mfc=colors[1],zorder=6)
        ax.plot(held,y[i]-.208,'^',ms=4,mew=.3,mec='white',color=colors[2],zorder=4)
        ax.text(.549,y[i],f'{top:.4f}',va='center',fontsize=7.35,color=colors[1])
    ax.set_yticks(y,LABEL)
    ax.set_ylim(-.55,6.71)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.tick_params(axis='x',width=.5,length=3)
    ax.set_xlim(.281,.717)
    ax.set_xticks([.3,.4,.5,.6,.7])
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e4e8e8',linewidth=.5)
    ax.spines['bottom'].set_color('#879297')
    for x,txt in [(0.5,'Blind'),(oracle,'Rule')]:
        ax.axvline(x,ls=(0,(3,2)),color='#869198',lw=.9)
        ax.text(x,6.92,txt,ha='center',color=colors[2],fontsize=7.5)
    ax.set_title(['A   Reversed 90/10','B   Reversed 75/25'][j],loc='left',pad=17,fontsize=9.3,fontweight='bold')
fig.text(.58,.105,'Expected payoff per decision',ha='center',fontsize=8)
fig.legend([Line2D([],[],color=c,marker=m,ls='None',ms=5.2) for c,m in zip(colors,['o','D','^'])],
           ['Original cutoff and 95% interval','Best on the panel','Fitted on other verbs'],
           loc='lower center',ncol=3,frameon=False,columnspacing=1.45,handletextpad=.25,bbox_to_anchor=(.53,.001))
fig.savefig(out/'ceiling.pdf',metadata={'Creator':None,'Producer':None,'CreationDate':None})
if '--preview' in sys.argv:fig.savefig(out/'preview.png',dpi=175)
