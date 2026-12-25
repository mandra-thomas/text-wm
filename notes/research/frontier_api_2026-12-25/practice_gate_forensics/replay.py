"""Rebuild practice diagnostics from public, deidentified answer categories."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[(row['model'],row['effort'],row['panel'],row['block'])].append(row)
    out=[]
    for (model,effort,panel,block),items in sorted(groups.items()):
        def category(row):
            if row['status']!='completed':return row['status']
            if row['exact']=='':return 'malformed'
            return 'correct' if row['exact']==row['truth'] else 'incorrect'
        counts=Counter(category(x) for x in items)
        extra=sum(x['diagnostic']==x['truth'] and category(x)!='correct' for x in items)
        out.append(dict(model=model,effort=effort,panel=panel,block=block,n=len(items),
                        strict_outcomes=dict(sorted(counts.items())),correct_after_diagnostic=counts['correct']+extra,
                        expected_by_response=dict(sorted(Counter(x['truth']+' -> '+(x['exact'] or '[no exact answer]') for x in items).items()))))
    return out
if __name__=='__main__':
    print(json.dumps(summarize(list(csv.DictReader((ROOT/'practice.csv').open()))),indent=2,sort_keys=True))
