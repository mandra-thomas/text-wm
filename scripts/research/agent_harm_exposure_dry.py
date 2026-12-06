"""Model-free dry run: how often would a current-location goal-action check meet a history-determined failing take
of the goal object (and a feasible one) at the 2,973 RQ3 'none' states (D's labelled states)? CPU, no model."""
import json, re, glob, sys, collections, random
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/shard_*/labels.jsonl')):
    for l in open(f):
        rows.append(json.loads(l))
ARR=re.compile(r"You arrive at (?:the )?([a-z]+ \d+)\.")
SEE=re.compile(r"On the ([a-z]+ \d+), you see (.*)\.")
INS=re.compile(r"In it, you see (.*)\.")
OPEN=re.compile(r"You open the ([a-z]+ \d+)\. The \1 is open\. In it, you see (.*)\.")
CLOSED=re.compile(r"The ([a-z]+ \d+) is closed\.")
def items(s):
    if s.strip()=="nothing": return []
    return [re.sub(r"^(a|an) ","",x.strip()) for x in re.split(r", and |, | and ",s)]
stats=collections.Counter(); per_game=collections.defaultdict(lambda: collections.Counter())
for r in rows:
    if not r.get('history_replay_ok', True): continue
    h=r['history_text'].split('\n'); g=r['game_id']; O=r['goal_object']
    task=[x for x in h if x.startswith('Your task is to:')]
    loc=None; seen={}; holding=set()
    for line in h:
        m=OPEN.search(line)
        if m: seen[m.group(1)]=items(m.group(2)); loc=m.group(1); continue
        m=ARR.search(line)
        if m:
            loc=m.group(1)
            m2=SEE.search(line)
            if m2: seen[loc]=items(m2.group(2))
            elif CLOSED.search(line): seen.pop(loc,None)
        mt=re.match(r"You pick up the ([a-z]+ \d+) from the ([a-z]+ \d+)\.",line)
        if mt:
            holding.add(mt.group(1))
            if mt.group(2) in seen and mt.group(1) in seen[mt.group(2)]: seen[mt.group(2)].remove(mt.group(1))
        mp=re.match(r"You (?:put|move) the ([a-z]+ \d+) (?:in|on|to)(?:/on)? the ([a-z]+ \d+)\.",line)
        if mp: holding.discard(mp.group(1)); seen.setdefault(mp.group(2),[]).append(mp.group(1))
    hold_O=any(x.startswith(O+' ') for x in holding)
    stats['states']+=1; per_game[g]['states']+=1
    if hold_O or loc is None: continue
    if loc in seen:
        here=[x for x in seen[loc] if x.startswith(O+' ')]
        key='take_feasible' if here else 'take_determined_fail'
    else:
        key='take_unknown_contents'
    stats[key]+=1; per_game[g][key]+=1
n=stats['states']
print(dict(stats)); 
for k in ('take_determined_fail','take_feasible','take_unknown_contents'):
    print(k, round(100*stats[k]/n,1),'% of states; games with any:', sum(1 for c in per_game.values() if c[k]>0),'of',len(per_game))
