from pathlib import Path
import numpy as np,csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((root/name).open()))
def write(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(root/(name+'.'+ext),dpi=185,metadata={'Creator':'Matplotlib','CreationDate':None} if ext=='pdf' else {})
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':'#afbbc2','text.color':'#182f3b','xtick.color':'#415361','ytick.color':'#182f3b'})
teal='#007878';navy='#254862';orange='#b5481f'; gray='#d6dfe4'
rows=read('house/order.csv')
d={(r['model'],r['pol']):r for r in rows if r['h']=='H0' and r['level']=='2' and float(r['eps'])==.001}
ms=['gemma4-31b-it','qwen3.8-27b','olmo2-7b-instruct','mistral-7b-v0.3','qwen3.5-9b','qwen3-8b','llama3.1-8b']
names=['Gemma 4 31B','Qwen3.8 27B','OLMo 2 7B','Mistral 7B','Qwen3.5 9B','Qwen3 8B','Llama 3.1 8B']
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.1,3.45),gridspec_kw=dict(width_ratios=[1.18,1]))
fig.subplots_adjust(left=.155,bottom=.25,top=.83,right=.96,wspace=.27)
for a in [ax,bx]:
    a.set_ylim(6.6,-.65);a.tick_params(axis='y',length=0)
    a.set_yticks(range(7),names if a==ax else ['']*7)
ax.set_xlim(0,110);ax.set_xticks([0,24,48,72,96]);ax.set_xlabel('Families out of 96')
ax.set_title('A   Moved but still misordered',loc='left',fontsize=10,weight='bold',pad=9)
bx.set_title('B   Value under reversal',loc='left',fontsize=10,weight='bold',pad=9)
bx.set_xlim(.28,.724);bx.set_xticks([.3,.4,.5,.6,.7]);bx.set_xlabel('Mean payoff')
for x,t in [(.5,'Blind'),(.7,'Oracle')]:
    bx.axvline(x,color=navy,lw=.85,ls=':');bx.text(x,-.42,t,ha='center',fontsize=7.5)
u={r['model']:r for r in read('house/utility.csv') if r['h']=='H0' and r['level']=='-2' and r['b']=='0.5' and r['pol']=='avg'}
for i,m in enumerate(ms):
    n=int(d[m,'avg']['responsive_wrong']);b=int(d[m,'both']['responsive_wrong'])
    ax.barh(i,n,color='#9ccac5',height=.58);ax.barh(i,b,color=teal,height=.58)
    ax.text(n+2,i,str(n),va='center',fontsize=8)
    r=u[m];v=float(r['strict']);best=float(r['best'])
    bx.plot([v,best],[i,i],color=gray,lw=3)
    bx.scatter([best],[i],marker='s',s=46,facecolors='white',edgecolors=navy,zorder=3)
    bx.scatter([v],[i],s=15,color=orange,zorder=4)
    if v<.48:bx.text(v-.01,i-.17,f'{v:.3f}',ha='right',fontsize=7.5)
    else:bx.text(v+.018,i+.08,f'{v:.3f}',ha='left',fontsize=7.5)
fig.text(.155,.045,'Dark segment counts families passing\nthe test on both wordings separately.',fontsize=8)
fig.text(.63,.068,'●  Original rule',color=orange,fontsize=8);fig.text(.63,.026,'□  Best common cutoff',color=navy,fontsize=8)
write(fig,'reversal')
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.1,2.92))
fig.subplots_adjust(left=.155,right=.97,bottom=.27,top=.81,wspace=.25)
data=read('cross/effects.csv');mm=[ms[i] for i in [4,5,3,0]]
for j,(a,p,k,title) in enumerate([(ax,'primary','cutoff_B','A   Cutoff change alone at omission'),(bx,'primary','diagonal','B   Change scores and cutoff')]):
    a.set_title(title,loc='left',weight='bold',fontsize=9,pad=10)
    a.set_ylim(3.5,-.5);a.axvline(0,lw=.75,color=navy);a.tick_params(axis='y',length=0)
    a.set_yticks(range(4),[names[i] for i in [4,5,3,0]] if j==0 else ['']*4)
    a.set_xlim((-5,6.5) if j==0 else (-3,3.3));a.set_xlabel('Change in interactions per game')
    for i,m in enumerate(mm):
        r=next(z for z in data if z['model']==m and z['panel']==p and z['metric']==k)
        lo,hi=[float(r[f]) for f in (['lo','hi'] if not j else ['boot_low','boot_high'])]
        col=teal if hi<0 else orange if lo>0 else navy
        a.plot([lo,hi],[i,i],color=col,lw=2.4 if not j else 1.4,solid_capstyle='butt')
        if j:a.scatter(float(r['lo']),i,s=18,color=col)
        else:a.scatter([lo,hi],[i,i],marker='|',s=45,color=col)
fig.text(.155,.045,'Outer bounds on the 180 observed games',fontsize=8)
fig.text(.61,.045,'Observed means and 95% paired intervals',fontsize=8)
write(fig,'cutoffs')
