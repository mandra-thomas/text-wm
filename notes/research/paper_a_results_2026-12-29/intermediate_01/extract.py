def classify(text,terminated):
    t=(text or '').strip() if terminated else ''
    lines=t.splitlines()
    literal=t if t in ('X','Y') else ''
    marker=lines[-1][-1] if t.count('Answer:')==1 and lines[-1] in ('Answer: X','Answer: Y') else ''
    return dict(literal=literal,final=literal or marker,marker=bool(marker),prefix=bool(marker and len(lines)>1),
                kind='truncated' if not terminated else 'literal' if literal else 'marked' if marker else 'invalid')
