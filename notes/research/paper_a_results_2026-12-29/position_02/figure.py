"""Render the two research panels from a verified position_02 release."""
import csv,sys,os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(sys.argv[1])
def table(name):return list(csv.DictReader((root/(name+'.csv')).open()))
data=table('positions');scores=table('prediction_scores');summaries=table('interaction')
for s,n in [('archive',16),('fresh',32)]:
 a={(t['display'],t['condition']):t for t in data if t['study']==s and t['model']=='ol' and t['subset']=='all'}
 if not a:continue
 assert int(a['code','conflict']['pairs'])==8*n
 plt.rcParams.update({'font.size':9,'axes.labelcolor':'#26374A','text.color':'#19304B','xtick.color':'#344960','ytick.color':'#344960','pdf.fonttype':42})
 fig,axes=plt.subplots(1,3,figsize=(9.2,3.75),sharey=True,gridspec_kw={'width_ratios':[1,1,1.3]})
 fig.subplots_adjust(left=.078,right=.978,top=.73,bottom=.245,wspace=.28)
 navy='#19304B';teal='#067871';rust='#B6431F';violet='#6152A4'
 fig.text(.022,.94,'Which choice depends on listing order?',fontsize=15,weight='bold',va='top')
 fig.text(.022,.845,'OLMo 3.1 32B    /    '+('Original 16 houses, retrospective' if s=='archive' else 'Independent 32-house confirmation')+'    /    Object presence',fontsize=9)
 for ax,title in zip(axes,['A    Grouped by state','B    Grouped by code','C    Conflict under code grouping']):
    ax.set_title(title,loc='left',weight='bold',pad=9,fontsize=9.7)
    ax.set_ylim(-6,106);ax.set_yticks(range(0,101,25));ax.set_xlim(-.34,1.34)
    ax.set_xticks([0,1],['First','Second'])
    ax.grid(axis='y',color='#D6DFE7',lw=.7);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=4)
 axes[0].set_ylabel('Correct choices (%)',fontsize=9.4)
 for d,ax in zip(['state','code'],axes[:2]):
    for name,c,marker in [('unrelated',teal,'s'),('conflict',rust,'o')]:
        t=a[d,name];vals=[100*int(t[k])/int(t['pairs']) for k in ['first','second']]
        ax.plot([0,1],vals,color=c,marker=marker,markersize=5.3,lw=1.8)
        for i,v in enumerate(vals):
            ax.annotate(f'{v:.1f}',(i,v),xytext=((-6 if i==0 else 6),0),textcoords='offset points',ha='right' if i==0 else 'left',va='center',fontsize=8.2,color=c,weight='bold')
 for name,c,style,marker in [('without_conflict',navy,':','+'),('by_display',violet,'--','D'),('by_display_explicit','#337EB7','-.','^')]:
    t=next(t for t in scores if t['study']==s and t['model']=='ol' and t['display']=='code' and t['method']==name and t['subset']=='conflict')
    axes[2].plot([0,1],[100*float(t['predicted_'+x]) for x in ['first','second']],color=c,ls=style,marker=marker,lw=1.6,ms=6)
 axes[2].plot([0,1],[100*float(t['observed_'+x]) for x in ['first','second']],lw=1.75,marker='o',color=rust,ms=5,markerfacecolor='white',markeredgewidth=1.5)
 fig.text(.52,.143,'Position of the statistically better code in the evidence',ha='center',fontsize=9.4)
 fig.legend([*axes[0].lines,*axes[2].lines[:3]],['Unrelated','Conflict','Trained without conflicts','Additive','With conflict term'],loc='lower center',ncol=5,frameon=False,fontsize=8.2,bbox_to_anchor=(.52,.014))
 for ext in ['pdf','png']:
    fig.savefig('olmo_position_'+s+'.'+ext,dpi=150,metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
 plt.close(fig)
