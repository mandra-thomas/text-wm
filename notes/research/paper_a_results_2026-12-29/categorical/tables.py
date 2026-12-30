"""Compact views of paired tables. Run after analyze.py."""
import csv, json, gzip
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent
rows=json.load(gzip.open(p/'exchanges.json.gz'))
def read(name):return list(csv.DictReader(open(p/(name+'.csv'))))
def table(keys,values):
    def line(t):return '| '+' | '.join(map(str,t))+' |'
    return '\n'.join([line(keys),line(['---']*len(keys))]+[line(r) for r in values])+'\n'
forms=dict(count='Prose counts',percent='Percentages',table='Count tables',tickets='Tickets')
pairs=['YN','NY','YY','NN']
out=['# Single-presentation choices by mapping','Y denotes Yes and N denotes No. The first letter is the prediction given A. The second is the prediction given B. The left column names the aligned pair. The four numerical columns give the exchanged pair. Each panel totals 512 paired comparisons. [Stratified tables](pairs.csv) also restrict to cases with a directed continuous switch.']
for model in ('gemma','qwen'):
 out.append('## '+model.capitalize())
 t=[]
 for f,name in forms.items():
    z=Counter((v['aligned'],v['swapped']) for v in rows if v['model']==model and v['form']==f)
    assert sum(z.values())==512
    t.extend([[name if i==0 else '',a]+[z[a,b] for b in pairs] for i,a in enumerate(pairs)])
 out.append(table(['Format','Aligned']+pairs,t))
out.extend(['## Score distributions','Each row describes 512 pairs. For the level, gap and separation margin the table gives median and interquartile range in nats. Positive margins count pairs with opposite categorical choices. The [distribution file](distributions.csv) also reports means, standard deviations, extreme values and quantiles for changes.'])
t=[]
for z in read('strata'):
 if not z['rule']==z['listing']==z['entry']=='*':continue
 for arm in ['aligned','swapped']:
    def val(var):
        d=next(r for r in read('distributions') if r['form']==z['form'] and r['model']==z['model'] and r['variable']==var+'_'+arm)
        return '{:.2f} [{:.2f}, {:.2f}]'.format(*[float(d[k]) for k in ['median','p25','p75']])
    n=int(z['positive_'+arm])
    t.append([z['model'].capitalize(),forms[z['form']],arm,val('center'),val('gap'),val('margin'),f'{n}/512 ({100*n/512:.1f}%)'])
out.append(table(['Model','Format','Mapping','Common level','A minus B','Separation margin','Positive'],t))
out.extend(['## Switches at each joint presentation','The first letter identifies the statistically defined code listed first in the evidence. The second identifies which code comes first in the dictionary. Each cell shows ranking switches followed by categorical switches. Each count is out of 128. The last column averages scores or votes first and then compares codes.'])
t=[]
for m in ('gemma','qwen'):
 for f,name in forms.items():
    z=[v for v in read('orders') if v['model']==m and v['form']==f]
    def cell(o):return ' / '.join(next(v['directed'] for v in z if v['order']==o and v['method']==k) for k in ['continuous','categorical'])
    t.append([m.capitalize(),name,*[cell(o) for o in ['AA','AB','BA','BB','**']]])
out.append(table(['Model','Format','AA','AB','BA','BB','After averaging'],t))
out.extend(['## Gemma by rule and presentation','Each row covers 64 exchanges per format. A joint change takes both forecasts from Yes to No or both from No to Yes. The last two columns use only presentations with a correct bare distinction. Each cell lists wrong, tied and still correct after the conflicting dictionary was introduced.'])
t=[]
for r in ['18','2']:
 for o in ('AA','AB','BA','BB'):
    a,b=[next(v for v in read('strata') if v['model']=='gemma' and v['form']==f and v['rule']==r and v['listing']+v['entry']==o) for f in ('table','tickets')]
    loss=lambda z:' / '.join(z[k] for k in ('conflict_wrong','conflict_tied','conflict_correct'))
    t.append(['Favorable' if r=='18' else 'Reversed',o,a['continuous'],a['categorical'],int(a['YY_NN'])+int(a['NN_YY']),b['continuous'],b['categorical'],loss(a),loss(b)])
out.append(table(['Rule','Order','Table ranking','Table binary','Table joint change','Ticket ranking','Ticket binary','Table conflict','Ticket conflict'],t))
(p/'tables.md').write_text('\n\n'.join(out).rstrip()+'\n')
