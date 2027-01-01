"""Frozen visible-answer scoring for every DeepSeek response."""
import re
def classify(status,text):
    s=text.strip()
    complete=status=='completed'
    literal=s if complete and s in ('X','Y') else None
    m=re.search(r'(?:^|\n)Answer: ([XY])\Z',s)
    marker=bool(complete and m and s.count('Answer:')==1)
    prefix=bool(marker and s[:m.start()].strip())
    return dict(literal=literal,final=m[1] if marker else literal,marker=marker,prefix=prefix,
                exact=literal if literal==text else None,truncated=status=='truncated')
