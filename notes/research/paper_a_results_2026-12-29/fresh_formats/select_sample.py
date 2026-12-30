"""Replay the frozen sampling procedure with the screened lists and pinned tokenizer."""
from pathlib import Path
import random,collections,json,sys,tokenizers
tok=tokenizers.Tokenizer.from_file(str(Path(sys.argv[1])/'tokenizer.json'))
def lens(x):return tuple(len(tok.encode(p+x+q,add_special_tokens=False).ids) for p,q in [('', ''),(' "', '"'),(' ','')])
screen=json.load(open('screen.json'));groups=screen['eligible_codes'];sample=json.load(open('manifest.json'))
rng=random.Random(301229);buckets=collections.defaultdict(list)
for word in screen['noun_pool']:buckets[lens(word)].append(word)
for vs in buckets.values():rng.shuffle(vs)
pairs=[]
for u in rng.sample(sorted(groups),8):
 vs=sorted(rng.sample(groups[u],4));pairs.extend([vs[:2],vs[2:]])
for i,z in enumerate(sample):
 assert [buckets[tuple(length)].pop() for length in z['lengths']]==z['names']
 assert pairs[i//4][::-1 if i%2 else 1]==z['codes']
print('64 matched scenarios and 16 code pairs replayed')
