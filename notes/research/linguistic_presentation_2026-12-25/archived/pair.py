"""Pair the two question forms using integer micro-nats until final serialization."""
import csv
import gzip
from pathlib import Path

BASE = Path(__file__).resolve().parent

def pair():
    with gzip.open(BASE / 'inputs.csv.gz', 'rt') as src, (BASE / 'families.csv').open('w', newline='') as out:
        reader = csv.DictReader(src)
        fields = reader.fieldnames[:-8]
        writer = csv.DictWriter(out, fields + ['SA', 'SB', 'sA', 'sB', 'fA', 'fB'])
        writer.writeheader()
        for row in reader:
            result = {k: row[k] for k in fields}
            for cue in 'AB':
                s = int(row['s'+cue+'_yes']) - int(row['s'+cue+'_no'])
                f = int(row['f'+cue+'_no']) - int(row['f'+cue+'_yes'])
                result['s'+cue] = s / 1000000
                result['f'+cue] = f / 1000000
                result['S'+cue] = (s+f) / 2000000
            writer.writerow(result)

if __name__ == '__main__':
    pair()
