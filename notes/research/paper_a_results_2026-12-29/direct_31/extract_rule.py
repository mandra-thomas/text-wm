"""Apply only to the decoded visible completion after the native boundary check."""
import re

def extract(text,terminated):
    if not terminated or not text:
        return None,None
    text=text.strip()
    if text in ('X','Y'):
        return text,text
    markers=re.findall(r'(?im)^\s*(?:final )?answer\s*:\s*([xy])\s*$',text)
    last=re.fullmatch(r'Answer: ([XY])',text.split('\n')[-1])
    return None,last[1] if last and len(markers)==1 else None

if __name__=='__main__':
    assert extract('X',True)==('X','X')
    assert extract('Calculation\nAnswer: Y',True)==(None,'Y')
    for s in ('Answer: X\nAnswer: Y','X or Y','Answer: X or Y','Answer: Y.','I choose X','Answer: X\nMore text',''):
        assert extract(s,True)==(None,None)
    assert extract('Answer: Y',False)==(None,None)
