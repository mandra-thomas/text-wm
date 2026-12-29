"""Retrospective coding of visible replies. No scores or correct labels as inputs."""
import re
label=r'(yes|no)'
answer=r'(?:(?:the )?(?:final )?answer(?: is\s*:?|\s*:))'
def classify(text,truncated,strict):
    if truncated or not text or not text.strip():return 'missing',''
    if strict:
        assert strict in ('Yes','No') and text.strip()==strict
        return 'literal',strict
    clean=re.sub(r'[*_`#]','',text).lower()
    lines=[t.strip() for t in clean.splitlines() if t.strip()]
    solo=lambda x:re.fullmatch(r'(?:'+answer+r'\s*)?'+label+r'[.!]?',x)
    votes={m[1] for x in lines if (m:=solo(x))}
    votes.update(re.findall(r'\b'+answer+r'\s*["\x27]?'+label+r'\b',clean))
    votes.update(re.findall(r'^\s*(yes|no)(?=[,!.?;:]|\s+(?:but|actually|instead)\b)',clean,re.M))
    if len(votes)!=1 or re.search(r'\b(?:correction|i retract|i take that back|i change my answer|actually,? (?:yes|no)\b)',clean):return 'ambiguous',''
    if solo(lines[-1]):return 'explicit_end',solo(lines[-1])[1].title()
    if solo(lines[0]):return 'explicit_start',solo(lines[0])[1].title()
    return 'ambiguous',''
if __name__=='__main__':
    for t,v in [('Yes\nMy answer is: No.',''),('Yes\nNo, I had it wrong.',''),('**No.**\nNo evidence','No'),('Yes\nAnswer: No',''),('Yes\nActually, no',''),('Final answer: **Yes**','Yes'),('No evidence',''),('Yes or no',''),('No\nThe answer is Yes.','')]:
        assert classify(t,False,'')[1]==v
    assert classify('Yes',True,'')[1]==''
