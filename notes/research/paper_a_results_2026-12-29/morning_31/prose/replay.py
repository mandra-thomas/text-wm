"""Rebuild each verified prose cohort cumulatively and per shard."""
import sys,json,gzip
from pathlib import Path
p=Path(__file__).resolve().parent
o=p.parents[1]
sys.path.insert(0,str(o/'distinctions'))
import replies
replies.root=p
replies.source=p
def assemble(f):
 name=f.name
 model=name.split('-')[0]
 prior=json.load(gzip.open(o/'checkpoint_0520'/name))
 additions=['strict_baseline/native_increment','cross_family/native_increment'] if model=='gemma' else ['fresh_formats/native_increment','replication_2026-12-30/native_increment','fresh_formats/worked']
 for rel in additions:prior+=json.load(gzip.open(o/(rel+'.json.gz')))
 prior+=json.load(gzip.open(o/'update_1918/prose'/name))+json.load(gzip.open(o/'update_2252/prose'/name))
 if model=='gemma':prior+=json.load(gzip.open(o/'update_0026/prose'/name))
 prior+=json.load(gzip.open(f))
 assert len(prior)==len({r['id'] for r in prior})=={'gemma':7200,'qwen':7680}[model]
 return prior
replies.load=assemble
replies.run()
