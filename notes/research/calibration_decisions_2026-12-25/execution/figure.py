import json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
p=json.loads(Path('fallback_results.json').read_bytes())['paired']
fig,ax=plt.subplots(1,2,figsize=(10.8,3.3),gridspec_kw={'width_ratios':[1.1,1]})
for a in ax:
    a.spines[['top','right','left']].set_visible(False)
    a.tick_params(axis='y',length=0)
    a.grid(axis='x',alpha=.2)
    a.set_axisbelow(True)
    a.axvline(0,color='#596578',lw=.8)
    a.set_xlabel('Interactions per game')
    a.set_ylim(-.52,2.55)
def mark(a,y,l,h,col):
    lo,hi=[p[k]['estimate'] for k in (l,h)]
    if l!=h:
        a.plot([lo,hi],[y,y],color=col,lw=5,solid_capstyle='butt')
        for k,off in [(l,.11),(h,-.11)]:
            a.plot(p[k]['ci95'],[y+off]*2,color=col,lw=1.4)
        s=f'{lo:.2f} to {hi:.2f}'
    else:
        a.plot(p[l]['ci95'],[y]*2,color=col,lw=1.4)
        a.scatter([lo],[y],s=38,color=col)
        s=f'{lo:.2f}'
    a.text((lo+hi)/2,y+.22,s,ha='center',va='bottom',color=col,fontsize=9)
for a,title,names,keys,x in [
    (ax[0],'A   Shown minus omitted cost',['First passing','Change only fallback','Always highest'],['original_gap','best_gap','argmax_gap'],(-1.85,3.25)),
    (ax[1],'B   Reduction from changing fallback',['First changed action','Later actions','Total'],['difference_immediate','difference_later','difference_saving'],(-.25,4.45))]:
    a.set_title(title,loc='left',fontweight='bold',pad=13,fontsize=11)
    a.set_xlim(*x);a.set_yticks([2,1,0],names)
    for y,k,c in zip([2,1,0],keys,['#374f65','#08776c','#924318']):
        mark(a,y,k if k in p else k+'_lo',k if k in p else k+'_hi',c)
fig.subplots_adjust(left=.155,right=.985,top=.83,bottom=.24,wspace=.61)
fig.text(.5,.015,'Qwen3.5-9B   •   180 games   •   Dots show exact means, thick segments show possible ranges, thin lines show marginal 95% intervals.',ha='center',fontsize=9)
fig.savefig('fallback.pdf',metadata={'CreationDate':None})
fig.savefig('fallback.png',dpi=135)
