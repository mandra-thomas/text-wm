"""Render the episode accounting for the two primary model comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('metrics',type=Path)
p.add_argument('output',type=Path)
a = p.parse_args()
data = json.loads(a.metrics.read_text())['models']
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
fig, axes = plt.subplots(1,2,figsize=(8.6,3.2),sharey=True,layout='constrained')
models = ['qwen3.5-9b','gemma4-31b-it']
for ax, baseline in zip(axes,('neutral','blind'),strict=True):
    ax.axvline(0,color='#707070',lw=.8)
    ax.xaxis.grid(True,alpha=.18)
    for q, (metric,label,color) in enumerate((('first','First different action','#09667e'),
                                              ('after','Later actions','#aa4c18'),
                                              ('spent','Total difference','#2d2933'))):
        obs = np.asarray([data[m]['comparisons']['aware-'+baseline]['unconditional'][metric] for m in models])
        ax.errorbar(obs[:,0],np.arange(2)+(.19-q*.19),xerr=np.abs(obs[:,[1,2]].T-obs[:,0]),
                    fmt='o',color=color,capsize=2.5,lw=1.4,label=label)
    ax.set_xlim(-.72,3.5)
    ax.set_yticks([0,1],['Qwen3.5-9B','Gemma-4-31B'])
    ax.set_title('Actual goal versus '+('neutral exploration' if baseline=='neutral' else 'task omission'))
    ax.set_xlabel('Extra interactions per episode')
axes[0].invert_yaxis()
axes[0].legend(loc='lower right',frameon=False,fontsize=8)
fig.savefig(a.output)
