"""Score order interventions one family item at a time on a single H100."""
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MODELS = {
    'gemma': ('google/gemma-4-31B-it', '842da3794eaa0b77d5f08bae87a17459d91ff475'),
    'qwen': ('Qwen/Qwen3.8-27B', '37561816e66b5b9153b1b64c10968c18c1e6f4a0'),
}
FILES = {'card':'card.jsonl.gz','baseline':'anchors.jsonl.gz'}
PANELS = ('card',)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as stream:
        stream.write(canonical(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read_rows(name):
    with gzip.open(ROOT / FILES[name], 'rt') as src:
        rows = [json.loads(line) for line in src]
    if not rows or len(set(r['id'] for r in rows)) != len(rows):
        raise ValueError('Missing or duplicate IDs in ' + name)
    return rows


def recovered(path, rows, binding):
    """Accept a verified prefix. Keep any interrupted final write for inspection."""
    if not path.exists():
        return 0
    count = 0
    with path.open('rb+') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return count
            if not line.endswith(b'\n'):
                recovery = path.parent / (path.name + '.torn.' + hashlib.sha256(line).hexdigest())
                recovery.write_bytes(line)
                stream.truncate(start)
                stream.flush()
                os.fsync(stream.fileno())
                return count
            envelope = json.loads(line)
            v = envelope['value']
            if (count >= len(rows) or envelope['sha256'] != digest(v)
                    or v['binding'] != binding or v['row_hash'] != digest(rows[count])
                    or v['id'] != rows[count]['id'] or not math.isfinite(v['score'])):
                raise ValueError(f'Invalid retained {path.name} row {count}')
            count += 1


def deadline():
    raw = os.getenv('SLURM_JOB_END_TIME', '')
    if raw.isdigit():
        return int(raw)
    details = subprocess.check_output(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']], text=True)
    end = next(item.removeprefix('EndTime=') for item in details.split() if item.startswith('EndTime='))
    return time.mktime(time.strptime(end, '%Y-%m-%dT%H:%M:%S'))


