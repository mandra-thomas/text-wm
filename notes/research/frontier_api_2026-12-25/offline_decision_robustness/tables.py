"""Build audit tables directly from CSVs, with numerical assertions on the price sweep."""
from pathlib import Path
import argparse, csv
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out",type=Path,required=True)
R=parser.parse_args().out
def read(name):
    with (R/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)
def table(headers,data):
    return '\n'.join('| '+' | '.join(row)+' |' for row in [headers,['---']*len(headers),*data])+'\n'
def n(r,k):return f"{float(r[k]):.4f}"
def interval(r,kind='noun'):
    return '['+n(r,kind+'_lo')+', '+n(r,kind+'_hi')+']'
def span(r,omit):return n(r,'omit_'+omit+'_min')+' to '+n(r,'omit_'+omit+'_max')
M='gemma4-31b-it';Q='qwen3.8-27b'
models={M:'Gemma-4-31B',Q:'Qwen3.8-27B','qwen3.5-9b':'Qwen3.5-9B','qwen3-8b':'Qwen3-8B','llama3.1-8b':'Llama-3.1-8B','mistral-7b-v0.3':'Mistral-7B','olmo2-7b-instruct':'OLMo-2-7B'}
S={(r['model'],r['readout'],r['metric']):r for r in read('score_intervals') if r['history']=='H0'}
P={(r['model'],r['readout'],r['policy'],r['quantity']):r for r in read('policy_intervals')}
C={(r['model'],r['readout'],r['strength'],float(r['guarantee'])):r for r in read('ceilings') if r['history']=='H0' and r['law']=='reversed'}
t=['# Derived tables\n','Every table concerns the uninspected house. The primary comparison uses the strong favorable and reversed laws with a half-unit guarantee. The first two checkpoints pass all question checks. Other rows describe recorded scores under the original gate qualifications.\n']
t+=['## How much does reversal change the target advantage?\n','The first table reports the favorable target-minus-alternative gap minus the corresponding reversed gap, in nats. Every interval is pointwise. The noun bootstrap reweights both endpoints. The block bootstrap resamples adjacent edges. The sandwich calculation allows covariance between families sharing a noun. The last two columns report the range of the mean under single deletions.\n']
data=[]
for m,name in models.items():
    r=S[m,'paired','strong_favorable_minus_reversed']
    data.append([name,n(r,'mean'),r['above_zero'],interval(r),interval(r,'block'),interval(r,'dyad'),span(r,'noun'),span(r,'verb')])
t.append(table(['Checkpoint','Mean','Positive of 96','Noun','Block','Sandwich','Delete noun','Delete verb'],data))
t.append('The next table gives the two instructions separately against their own 50/50 numerical baselines. A is the target instruction and B the alternative. Gap columns report target minus alternative in the indicated rule.\n')
data=[]
for m,name in models.items():
    data.append([name]+[n(S[m,'paired',k],'mean') for k in ['favorable_gap','random_gap','reversed_gap','favorable_A_vs_random','favorable_B_vs_random','reversed_A_vs_random','reversed_B_vs_random']])
t.append(table(['Checkpoint','Favorable gap','Random gap','Reversed gap','Favorable A shift','Favorable B shift','Reversed A shift','Reversed B shift'],data))
t+=['## Policy comparison\n','For each model the first two columns show held-out payoff by law. The next columns show equal-weight mean payoff, its paired noun-bootstrap interval, the paired change from the raw common increasing rule, its interval, and favorable minus reversed with its interval. Both the training and evaluation samples are reweighted in each replicate. The exact blind and Bayesian references are 0.500 and 0.700 for either law.\n']
policies=[('paired','zero','Positive raw score'),('paired','common_up','One increasing cutoff'),('paired','common_down','One decreasing cutoff'),('paired','common_either','Choose common direction'),('paired','isotonic_up','Increasing isotonic'),('paired','task_up','Task-specific increasing'),('paired','task_either','Task-specific direction'),('paired','law_up','Rule-specific increasing'),('paired','law_either','Rule-specific direction'),('minus_neutral','common_up','Subtract exploration, increasing'),('minus_random','common_up','Subtract own random cue, increasing')]
for m,name in models.items():
    data=[]
    for r,p,label in policies:
        f,b,avg,d=[P[m,r,p,j] for j in ['favorable','reversed','equal_mix','favorable_minus_reversed']]
        data.append([label,n(f,'mean'),n(b,'mean'),n(avg,'mean'),interval(avg),n(avg,'vs_raw_up_mean'),interval(avg,'vs_raw_up_noun'),n(d,'mean'),interval(d)])
    t+=['### '+name+'\n',table(['Policy','Favorable','Reversed','Mix','Mix interval','Change','Change interval','Difference','Difference interval'],data)]
t+=['## Measurement and reward checks\n','Each entry is the best **increasing** cutoff on the full reversed sample in hindsight. A result above 0.500 requires an improvement over the best constant. Baseline-subtracted scores require additional observations. The grid columns count the tested guarantees out of 13 where this maximum beats the constant.\n']
data=[]
for m in [M,Q]:
    for r in ['paired','success','inv_failure','log_yes_success','negative_log_yes_failure','raw_margin','normalized_margin','sigmoid_paired','minus_neutral','minus_random']:
        counts=[]
        for k in ['2','1']:
            seq=[v for (a,b,c,_),v in C.items() if (a,b,c)==(m,r,k)]
            assert len(seq)==13
            cnt=sum(float(v['up'])>float(v['constant'])+1e-12 for v in seq)
            if float(C[m,r,k,.5]['up'])==.5:assert cnt==0
            counts.append(str(cnt))
        data.append([models[m],r,n(C[m,r,'2',.5],'up'),n(C[m,r,'1',.5],'up'),*counts])
t.append(table(['Checkpoint','Readout','Strong','Weak','Strong prices improved','Weak prices improved'],data))
data=[]
for m,name in models.items():
    for k,label in [('2','Strong'),('1','Weak')]:
        vals=sorted([(price,float(v['up'])-float(v['constant'])) for (a,b,c,price),v in C.items() if (a,b,c)==(m,'paired',k)])
        data.append([name,label,', '.join(f'{p:.2f}' for p,g in vals if g>1e-12) or 'None',f'{max(g for p,g in vals):.5f}'])
t+=['The final table uses the paired score and reports any prices allowing an increasing rule to improve over a constant.\n',table(['Checkpoint','Reversal','Prices improved','Max gain'],data)]
(R/'TABLES.md').write_text('\n'.join(t))
