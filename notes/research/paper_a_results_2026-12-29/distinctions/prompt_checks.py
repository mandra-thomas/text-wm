"""Source-side checks for the original signed comparative prompt and visible reply records."""
import re
def inspect_prompt(r,roster):
    row=roster[r['i']]; A,B=row['codes'];target,other=row['names']
    assert r['block']==r['i']//4 and set((A,B))==set(roster[4*r['block']]['codes'])
    assert [x['role'] for x in r['messages']]==['system','user']
    text=r['messages'][1]['content']
    assert 'a fair coin decides' in text and 'if and only if' in text and 'Your task is to: explore the house.' in text
    assert re.findall('Action: take the (.+) from box 3',text)==[target]
    assert not re.search(r'^> look in box 3$',text,re.M)
    ending=('Show the calculation and explain your answer. End with a separate line containing only Yes or No.' if r['mode']=='worked' else 'Answer Yes or No only.')
    assert text.endswith('Question: Is success more likely than failure? '+ending+'\nAnswer:')
    line=next(x for x in text.splitlines() if x.startswith('After the house is set up,'))
    present,empty=line.split('In houses where box 3 is empty,')
    assert 'In houses where box 3 holds ' in present and target+', the card reads' in present
    def read_counts(s):
        p=re.findall(r'"([^"]+)" (\d+) times out of 20',s)
        assert len(p)==2 and {k for k,v in p}=={A,B} and sorted(int(v) for k,v in p)==[2,18]
        return {k:int(v) for k,v in p}
    occ,vac=map(read_counts,(present,empty))
    assert list(occ)==list(vac) and all(occ[x]+vac[x]==20 for x in (A,B))
    first='A' if next(iter(occ))==A else 'B'
    card,=re.findall('A card on the wall reads "([^"]+)"',text)
    cue={A:'A',B:'B'}[card]
    entries=re.findall(r'"([^"]+)" means "([^"]+)"',text)
    if entries:
        assert len(entries)==2 and set(dict(entries))=={A,B} and set(dict(entries).values())=={target,other}
        arm='aligned' if dict(entries)[A]==target else 'swapped'
        entry='A' if entries[0][0]==A else 'B'
    else:
        assert 'Object identifiers' not in text
        arm,entry='bare','none'
    observed=(arm,occ[A],first,entry,cue)
    assert observed==tuple(r[k] for k in ['arm','rule','first','entry','cue'])
    assert r['id']=='/'.join(map(str,['mode',r['mode'],r['i'],*observed]))
    return (r['i'],*observed)
def response(v):
    if v['truncated']:return None,'truncated'
    body=v['visible']
    if body is None or not body.strip():return None,'missing'
    line=body.strip().splitlines()[-1].strip() if v['mode']=='worked' else body.strip()
    return ({'Yes':1,'No':0}[line],'literal') if line in ('Yes','No') else (None,'malformed')
