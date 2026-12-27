"""Build matched prospective interventions without inference."""
from fractions import Fraction
from pathlib import Path
from copy import deepcopy
from collections import Counter
import gzip, json, sys

def build(archive):
    source=archive/'listing_order_22j_execution/snapshot/prompts.jsonl.gz'
    house=list(map(json.loads,gzip.open(source,'rt')))
    names={r['family']:r['values'] for r in house if r['arm']=='name' and r['split']=='evaluation'}
    out=[]
    for r in house:
        if not (r['split']=='evaluation' and r['arm'] in ('code','name') and r['template'] in ('table','original') and r['pol'] in ('s','f') and r['a'] in (2,18)):continue
        f=r['family']; obj=names[f]; m=deepcopy(r['messages']);text=m[1]['content']
        start=text.index('\n',text.index('Nothing is moved before the next action.'))+1
        end=text.index('A look into a box',start)
        order=[0,1] if r['first']=='A' else [1,0]
        vals=r['values']; instr=['pick up the '+v for v in vals]
        # Alternate dictionary presentation across families, independent of within-family list intervention.
        dictionary_order=[0,1] if int(f.split('-')[-1])%2==0 else [1,0]
        dictionary='Object identifiers for pickup instructions: '+', '.join(f'"{vals[i]}" means "{obj[i]}"' for i in dictionary_order)+'.\n' if r['arm']=='code' else ''
        rates=[[r['a'],20-r['a']],[r['b'],20-r['b']]]
        states=['occupied','empty']
        desc='After the house is set up, the teacher assigns one pickup instruction.\n'
        if r['template']=='original':
            for state,rate in zip(states,rates):
                desc+=f'When box 3 is {state}, the teacher assigns '+' and '.join(f'"{instr[i]}" {rate[i]} times out of 20' for i in order)+'.\n'
        else:
            desc+='Each row gives frequencies out of 20.\nContents of box 3 | '+' | '.join(f'"{instr[i]}"' for i in order)+'\n'
            for state,rate in zip(states,rates):desc+=state+' | '+' | '.join(str(rate[i]) for i in order)+'\n'
        old='Your task is to: explore the house. A card on the wall reads "'+vals[int(r['c']=='B')]+'".'
        assert text.count(old)==1
        m[1]['content']=(text[:start]+dictionary+desc+text[end:]).replace(old,'Your task is to: '+instr[int(r['c']=='B')]+'.')
        out.append(dict(study='instruction',id='instruction/'+r['id'],family=f,arm=r['arm'],form=r['template'],rule=r['a'],first=r['first'],cue=r['c'],pol=r['pol'],messages=m))
    p=archive/'final_agenda_futurama_2026-12-26/retrieved/gemma/b/evaluation/receipts.jsonl'
    for line in p.open():
        for r in json.loads(line)['rows']:
            if r['event']!='test' or r['rule']=='random' or r['wording']!='percent':continue
            q=Fraction(4 if r['rule']=='favorable' else 1,5)
            if r['order']!='inspection':q=1-q
            fault=3*q/(3*q+7*(1-q))
            for sens,fp in [(90,10),(10,90)]:
                gold=(fp+(sens-fp)*fault)/100
                for supplied in [False,True]:
                    m=deepcopy(r['messages']);text=m[1]['content']
                    ref='90% on faulty machines and 10% on healthy machines'
                    repl=f'{sens}% on faulty machines and {fp}% on healthy machines'
                    if ref not in text:
                        ref='10% on healthy machines and 90% on faulty machines'
                        repl=f'{fp}% on healthy machines and {sens}% on faulty machines'
                    assert text.count(ref)==1 and text.count('\nQuestion:')==1
                    text=text.replace(ref,repl)
                    if supplied:text=text.replace('\nQuestion:',f'\nGiven this work order, the exact probability that the machine is faulty is {fault.numerator}/{fault.denominator}.\nQuestion:')
                    m[1]['content']=text
                    out.append(dict(study='diagnostic',id=f"{r['id']}/{sens}/{int(supplied)}",reuse_receipt=r['id'] if sens==90 and not supplied else None,family=r['family'],rule=r['rule'],cue=r['order'],polarity=r['polarity'],sensitivity=sens,supplied=supplied,positive_probability=float(gold),messages=m))
    assert Counter(r['study'] for r in out)=={'instruction':2048,'diagnostic':1024}
    assert len(out)==len({r['id'] for r in out})
    return out

if __name__=='__main__':
    rows=build(Path(sys.argv[1]))
    Path(sys.argv[2]).write_bytes(gzip.compress(('\n'.join(json.dumps(r,sort_keys=True) for r in rows)+'\n').encode(),mtime=0))
