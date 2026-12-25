"""Disaggregate status labels in one pinned, public readiness snapshot, without changing gates."""
import collections,csv,sys
from pathlib import Path
rows=list(csv.DictReader(Path(sys.argv[1]).open()))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['model','effort','environment','panel','channel','prerequisite','original_status','recorded_gate','practice_calls','interpretation'])
for x in rows:
    why=x['status']
    if why=='not assessable':
        why=('recorded gate failure' if x['gate']=='fail' else 'no pass on record')
        if not x['practice_calls']:why+='; no practice count in this row'
    out.writerow([x[n] for n in ('model','effort','environment','panel','channel','practice_panel','status','gate','practice_calls')]+[why])
