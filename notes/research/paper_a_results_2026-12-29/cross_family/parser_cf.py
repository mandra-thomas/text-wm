import re
def answer(text,worked=False):
 if not text:return None,None
 final=text.strip().splitlines()[-1].strip() if worked else text.strip()
 exact={'Yes':1,'No':0}.get(final)
 clean=re.sub(r'[*_`#]','',text).strip().lower()
 if not clean:return exact,None
 if re.search(r'\byes\s*(?:and|or|/|but)\s*no\b|\bno\s*(?:and|or|/|but)\s*yes\b',clean):return exact,None
 votes=set()
 for line in clean.splitlines():
    match=re.fullmatch(r'\s*(?:(?:the )?(?:final )?(?:answer|conclusion|verdict)(?: is)?\s*[:\-]?\s*)?(yes|no)[.!]?\s*',line)
    if match:votes.add(int(match[1]=='yes'))
 last=clean.splitlines()[-1]
 for m in re.finditer(r'\b(success|failure) is (more|less) likely than (failure|success)\b',last):
    if m[1]!=m[3]:votes.add(int((m[1]=='success')==(m[2]=='more')))
 if not worked:
    m=re.match(r'^(yes|no)[,.!]\s+',clean)
    if m:votes.add(int(m[1]=='yes'))
 return exact,next(iter(votes)) if len(votes)==1 else None
