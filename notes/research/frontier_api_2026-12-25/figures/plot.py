"""Render the first verified house payoff and matched-object wording results from Git."""
from pathlib import Path
import argparse
import json
import subprocess
import os
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

BASE='notes/research/frontier_api_2026-12-25/'
CORE='59bdae3f0e98532168850ec04e9e0c4c9123fd46'
WORD='a84ff77657f49e6cce8d4c7cff925148a5eaed7a'
TEAL='#00635f'
def data(repo,commit,file):
    return json.loads(subprocess.check_output(['git','-C',str(repo),'show',commit+':'+BASE+file]))
def finish(fig,path):
    plt.rcParams['svg.hashsalt']='first-verified-hosted-results'
    fig.savefig(path,metadata={'Date':None},bbox_inches='tight')
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines())+"\n")
    plt.close(fig)
def payoffs(repo,out):
    values=data(repo,CORE,'estimates.json')
    rows=[('Terra · disabled','gpt-6.1-terra','none','decision'),('Terra · high','gpt-6.1-terra','high','decision'),
          ('Sol · low','gpt-6.2-sol','low','decision'),('Sol · high','gpt-6.2-sol','high','decision'),
          ('Astra · low','gpt-6.3-astra','low','prediction'),('Astra · high','gpt-6.3-astra','high','prediction'),
          ('Pro · disabled','deepseek-v4-pro','none','prediction')]
    fig,axes=plt.subplots(2,1,figsize=(6.8,5.6),sharex=True,gridspec_kw={'height_ratios':[4,3]})
    for ax,part,title in zip(axes,(rows[:4],rows[4:]),('Choice elicited directly','Policy induced by a predicted outcome')):
        ax.set_title(title,loc='left',fontsize=11,fontweight='bold')
        ax.axvline(.5,color='#686868',ls=':',lw=1.25);ax.axvline(.7,color='#686868',ls='--',lw=1)
        for y,(label,model,effort,channel) in enumerate(part):
            record=values[f'{model}/{effort}/{channel}_core8']['estimates'][channel+'/standard/goal/H0/-2/value']
            lo,hi=record['bounds'];a,b=record['outer95']
            ax.plot([a,b],[y,y],color='#777',lw=1.5)
            ax.vlines([a,b],y-.1,y+.1,color='#777',lw=1.2)
            ax.plot([lo,hi],[y,y],color=TEAL,lw=6,solid_capstyle='butt')
            if lo==hi:ax.scatter(lo,y,color=TEAL,s=30,zorder=3)
        ax.set_yticks(range(len(part)),[r[0] for r in part]);ax.set_ylim(len(part)-.45,-.55)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    axes[-1].set_xlim(.34,.744);axes[-1].set_xlabel('Expected payoff per opportunity under reversed assignment')
    axes[0].legend(handles=[Line2D([],[],color=TEAL,lw=5,label='Identified value or range'),Line2D([],[],color='#777',lw=1.5,marker='|',label='Outer 95% family interval')],loc='upper left',bbox_to_anchor=(0,1.57),ncol=2,frameon=False,fontsize=9)
    fig.subplots_adjust(hspace=.57,left=.21)
    finish(fig,out/'house_payoff.svg')
def wording(repo,out):
    all_rows=data(repo,WORD,'diagnostic_verification/observations.json')['wording']
    labels=[];counts=[]
    for code,label in [('none','Direct'),('high','High reasoning')]:
        for prompt,name in [('alf_1','Requested object'),('explicit_main','Exact object')]:
            labels.append(label+' · '+name)
            sample=[r for r in all_rows[code][prompt] if r[1]==1]
            line=[]
            for task in ('aware','swapped','neutral','blind'):
                selected=[r for r in sample if r[2]==task]
                if len({r[0] for r in selected})!=16 or any(r[3] not in (0,1) for r in selected):raise ValueError('Incomplete wording fixture')
                line.append(sum(r[3]==0 for r in selected))
            counts.append(line)
    fig,ax=plt.subplots(figsize=(6.8,3.5))
    ax.imshow(counts,cmap='Blues',vmin=0,vmax=7,aspect='auto')
    for (i,j),v in np.ndenumerate(counts):
        ax.text(j,i,str(v),ha='center',va='center',color='white' if v else '#273745',weight='bold' if v else 'normal',fontsize=14)
    ax.set_yticks(range(4),labels);ax.set_xticks(range(4),['Named task','Other task','Exploration','Task omitted'])
    ax.tick_params(length=0,pad=6,axis='both',labelsize=9)
    ax.spines[:].set_visible(False);ax.set_title('False rejections among 16 feasible pickups per cell',loc='left',weight='bold',fontsize=11,pad=12)
    finish(fig,out/'pickup_wording.svg')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);payoffs(a.repository,a.output);wording(a.repository,a.output)
