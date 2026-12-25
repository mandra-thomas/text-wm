from run import write
from test_cancel import read,D
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=[x for p in ('','failure_','omission_') for x in read(p+'results.csv')]
groups=defaultdict(list)
for x in r:
    if x['status'].startswith('not assessable') or x['status']=='additional_template':continue
    groups[tuple(x[k] for k in ('study','history','readout','arm','ref'))].append(x)
def value(x,k):
    return float(x.get(k) or 'nan')
out=[]
for keys,xs in groups.items():
    row=dict(zip(('study','history','readout','arm','ref'),keys))|dict(rows=len(xs))
    for k,flag in [('Cscore','score_flag'),('Cdecision','decision_flag')]:
        valid=[value(x,k) for x in xs if x[flag]=='reported']
        row[k+'_available']=len(valid)
        row[k+'_undefined']=sum(x[flag]=='undefined' for x in xs)
        row[k+'_flagged']=len(xs)-len(valid)-row[k+'_undefined']
        for threshold in [.5,.75,.9]:
            row[k+'_at_least_'+str(threshold)]=sum(v>=threshold-1e-12 for v in valid)
    for k in ['separation','drank','dauc','net']:
        row[k+'_present']=sum(np.isfinite(value(x,k)) for x in xs)
        row[k+'_positive']=sum(value(x,k)>1e-12 for x in xs)
        row[k+'_negative']=sum(value(x,k)<-1e-12 for x in xs)
    out.append(row)
write('prevalence.csv',out)
labels={'llama3.1-8b':'Llama 3.1 8B','mistral-7b-v0.3':'Mistral 7B','olmo2-7b-instruct':'OLMo 2 7B','qwen3-8b':'Qwen3 8B','qwen3.5-9b':'Qwen3.5 9B','gemma4-31b-it':'Gemma 4 31B','qwen3.8-27b':'Qwen3.8 27B'}
xs=[x for x in r if x['study'] in ['X1','PA67'] and x['history']=='original' and x['readout']=='full' and x['ref']=='absent' and x['arm'] in ['aligned','swapped']]
xs=sorted(xs,key=lambda x:(x['study']!='X1',list(labels).index(x['model']),x['arm']))
compact=[]
for x in xs:
    row={k:x[k] for k in ['study','model','arm','ref','status','harm','repair','switch_games','decision_flag']}
    for k in ['signed','absolute','Cscore','failure','success','separation','drank','dauc','turnover','net','Cdecision']:
        row[k]='' if not x[k] else f"{value(x,k):.4f} [{value(x,k+'_lo'):.4f}, {value(x,k+'_hi'):.4f}]"
    compact.append(row)
write('original_histories.csv',compact)
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,axes=plt.subplots(1,4,figsize=(10.1,5.35),gridspec_kw={'width_ratios':[1.05,1.07,1.1,1.12]})
fig.subplots_adjust(left=.18,right=.985,top=.83,bottom=.123,wspace=.20)
axis_labels=[]
for i,x in enumerate(xs):
    j=i//2+int(i>=8)*.65
    if i%2==0:axis_labels.append((j,labels[x['model']]))
    j+=.15 if i%2 else -.15
    c='#a04320' if i%2 else '#006981'
    for ax,(k,scale) in zip(axes,[('Cscore',1),('dauc',100),('turnover',100),('net',100)]):
        q=[value(x,k+s)*scale for s in ['_lo','','_hi']]
        ax.plot([q[0],q[2]],[j,j],c=c,lw=1.4)
        ax.plot(q[1],j,'o' if i%2 else 's',color=c,ms=4,label=('Other object' if i else 'Matching object') if i<2 else None)
for i,(ax,title,limits,ticks) in enumerate(zip(axes,['Score cancellation','AUROC change','Gross switches','Error change'],[(-.025,1.025),(-11,5),(-1,40),(-13,40)],[[0,.5,1],[-10,-5,0,5],[0,10,20,30,40],[-10,0,10,20,30,40]])):
    ax.set_xlim(*limits);ax.set_xticks(ticks)
    ax.set_ylim(11.23,-.7);ax.set_yticks([p for p,_ in axis_labels],labels=[l if i==0 else '' for _,l in axis_labels])
    ax.tick_params(axis='both',length=0,pad=5,labelsize=8.5)
    ax.xaxis.grid(True,color='#dce2e6',lw=.6)
    ax.axhline(3.8,color='#9faeb7',lw=.8)
    if i in (1,3):ax.axvline(0,color='#8597a2',lw=.9,zorder=0)
    ax.set_title(title,fontsize=10,fontweight='bold',pad=11)
    ax.set_xlabel(['Fraction','Points','Percent','Percentage points'][i],fontsize=8)
    for spine in ax.spines.values():spine.set_visible(False)
fig.text(.015,.713,'289 pairs',rotation=90,va='center',fontsize=9,color='#496172',weight='bold')
fig.text(.015,.347,'91 pairs',rotation=90,va='center',fontsize=9,color='#496172',weight='bold')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=2,bbox_to_anchor=(.58,1))
fig.savefig(D/'cancellation.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(D/'cancellation.png',dpi=150)
