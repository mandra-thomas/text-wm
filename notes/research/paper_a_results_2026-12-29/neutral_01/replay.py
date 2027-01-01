"""Replay the cumulative verified Gemma neutral comparison with Python and NumPy."""
from pathlib import Path
import csv,sys,gzip,json,hashlib
d=Path(__file__).resolve().parent
root=d.parent
base=root/'open_31'
sys.path[:0]=[str(base/'controls'),str(root/'overnight_01')]
from secondary import native
load=lambda p:json.load(gzip.open(p))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
prior=load(base/'gemma/observations.json.gz')
byid={r['id']:r for r in prior}
messages=load(base/'bindings.json.gz')
data=[];seen=set();blocks=set();cost=0
batch=[]
for i in range(8):
    f=(root/'overnight_01' if i==0 else d)/f'native-{i:02d}'
    if not f.exists():continue
    cert=json.loads((f/'receipt.json').read_text())
    assert cert['precision']=='fp32' and cert['mode']=='native' and cert['greedy'] and cert['token_cap']==16384
    assert cert['revision']=='842da3794eaa0b77d5f08bae87a17459d91ff475'
    for name in ['observations','bindings']:assert sha(f/(name+'.json.gz'))==cert[name]
    bind=load(f/'bindings.json.gz')
    rows=load(f/'observations.json.gz')
    assert len(rows)==cert['rows']==len(bind)==160
    assert {z['h']//4 for z in rows}=={2*i,2*i+1}
    for z in rows:
        key=z['id'];old=byid[key];msg,short,_=messages['gemma/'+key]
        assert key not in seen and old['p'] in ('q1b','q1h1')
        assert short==old['token']==z['short_token']!=z['token']
        assert bind[key]==[msg,z['token']]
        assert all(old[k]==z[k] for k in ('p','r','d','x','l','m','f','h'))
        assert z['literal']==z['y'] and z['final'] in (None,1,-1)
        if z['literal'] is not None:assert z['final']==z['literal']
        if z['truncated']:assert z['final'] is None
        seen.add(key);blocks.add(z['h']//4)
    data+=rows;cost+=cert['gpu_seconds']
    batch.append([i,2*i+1,2*i+2,len(rows),sum(z['tokens'] for z in rows),sum(z['seconds'] for z in rows),cert['gpu_seconds'],cert['journal']])
assert len(seen)==len(data)==80*len(blocks)
assert len({r['token'] for r in data})==len(data)
native(data,prior).export(d)
with (d/'batches.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['batch','first_block','last_block','choices','generated_tokens','generation_seconds','allocated_gpu_seconds','journal_sha256'])
    w.writerows(batch)
with (d/'estimates.csv').open() as f:
    stats={(r['subset'],r['context'],r['metric']):(int(float(r['sum'])),int(float(r['n']))) for r in csv.DictReader(f) if r['format']=='both'}
def cell(x):
    a,b=x
    return f'{a}/{b}' if b else '—'
def table(sub):
    out=['| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |','|---|---:|---:|---:|---:|---:|---:|']
    for c in ['bare','agreement','conflict']:
        out.append('| '+c.title()+' | '+' | '.join(cell(stats[sub,c,k]) for k in ['immediate','literal','final','literal_invalid','final_invalid','truncated'])+' |')
    out+=['','| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |','|---|---|---:|---:|---:|']
    for c in ['bare','agreement','conflict']:
        for key in ['literal','final']:
            out.append('| '+c.title()+' | '+key.title()+' | '+' | '.join(cell(stats[sub,c,key+'_'+metric]) for metric in ['wrong_to_correct','correct_to_wrong','correct_to_invalid'])+' |')
    return '\n'.join(out)
state='Complete' if len(data)==1280 else 'Interim'
(d/'report.md').write_text(f"""# Matched Gemma reasoning on neutral direct choices

**{state}.** Verified {len(data):,} of 1,280 choices across {len(blocks)} of 16 houses. This cumulative report includes the [first two houses](../overnight_01/report.md) once. The denominator in each table covers verified observations only. Missing batches contribute no outcomes.

Gemma 4 31B selected the card that made pickup success more likely under an explicit probability question and a neutral dictionary heading. The immediate and reasoning runs share all user messages, mappings, evidence formats, listings and answer labels. The reasoning configuration also changes the chat template and generation behavior. This comparison cannot isolate the causal effect of more computation.

Literal scoring requires a terminated X or Y after trimming whitespace. The prespecified final rule additionally accepts an exact final line of the form `Answer: X` or `Answer: Y` with one case-sensitive marker. Truncations count as invalid. Transition denominators are initially wrong or initially correct choices, as indicated. A dash means no eligible observations.

## All matched choices

{table('all')}

## Settings with immediate bare competence

Both statistical directions had to be correct without definitions at the same house, format, statistical listing and response label assignment. The subset depends only on immediate answers.

{table('bare_pass')}

## Runtime and verification

Reasoning generated {sum(z['tokens'] for z in data):,} tokens in {sum(z['seconds'] for z in data):,.1f} generation seconds and used {cost:,} allocated GPU seconds ({cost/3600:.2f} GPU hours). The immediate answers were reused. [Batch receipts](batches.csv) record allocation time including any restarts. No monetary cost is inferred.

Run `python3 -B replay.py` here with NumPy. [Estimates](estimates.csv) separate formats and include unresolved outcomes, token counts and timing. [Block totals](blocks.csv) keep whole house and code blocks together. The original bootstrap samples the 16 planned blocks, giving unobserved blocks zero counts and omitting draws with empty denominators. Treat incomplete results as descriptive. Input bindings permit verification against the immediate choices. Visible text and internal reasoning remain private, so the numerical release cannot independently reconstruct extraction from raw generations.
""")
