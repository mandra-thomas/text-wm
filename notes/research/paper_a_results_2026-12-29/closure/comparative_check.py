"""Read-only comparative forecast audit. Usage: python -B comparative_check.py ARCHIVE [--review-dir NEW_OR_EMPTY_DESTINATION]
Writes aggregate JSON beside this script. Optional private CSVs contain only final lines and a separate randomized key.
"""
import argparse, ast, collections, csv, gzip, hashlib, itertools, json, math, pathlib, re, secrets

if not __debug__:
    raise RuntimeError("Do not disable assertions")
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument("archive",type=pathlib.Path)
cli.add_argument("--review-dir",type=pathlib.Path)
args=cli.parse_args()
root=args.archive/"three28_ice"
snap=root/"snapshot"
def sha(b):
    return hashlib.sha256(b).hexdigest()
def digest(x):
    return sha(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode())
seal=sha((snap/"SHA256SUMS").read_bytes())
assert seal=="bd8c77476641c27324433c7e0807c33cee7c0296f046e8069fe72182ba7cf622"
files={name:h for h,name in (l.split(maxsplit=1) for l in (snap/"SHA256SUMS").read_text().splitlines())}
for name in ("collect.py","util.py","visible.py","acl_assignment/inference.py","matched.jsonl.gz","original.jsonl.gz","swapped.jsonl.gz","practice.jsonl.gz"):
    assert files[name]==sha((snap/name).read_bytes())
def constant(path,name):
    return next(ast.literal_eval(n.value) for n in ast.parse((snap/path).read_text()).body
                if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)==name)
models=constant("util.py","MODELS")
candidates=constant("acl_assignment/inference.py","CANDIDATES")
jobs=json.loads((root/"jobs.json").read_bytes())
# Run the reviewed, checksum-pinned boundary function only on synthetic strings.
env={}
fn,=[n for n in ast.parse((snap/"visible.py").read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="visible"]
exec(compile(ast.Module(body=[fn],type_ignores=[]),"visible.py","exec"),env)
def boundary_test(tag):
    start,end=("<|channel>thought\n","<channel|>") if tag=="gemma" else ("","</think>")
    check=lambda s:env["visible"](tag,s,True)
    assert check(start+"No"+end+" Yes\n")=="Yes"
    assert check(start+"Yes"+end+" No\n")=="No"
    for s in (start+"Yes",start+end+"Yes",start+"No"+end+"Yes"+end,start+"No"+end+"<think>Yes"):
        assert check(s) is None
    assert check(start+"Yes"+end)==""
    return dict(opposite_hidden_choice_ignored=True,missing_or_duplicate_close_rejected=True,
                empty_reasoning_rejected=True,visible_marker_rejected=True,empty_final_stays_empty=True)

def load(n):
    return list(map(json.loads,gzip.open(snap/(n+".jsonl.gz"),"rt")))
xs=load("matched")
practice=load("practice")
original={(int(r["family"].split("-")[-1]),r["first"],r["rule"],r["cue"]):r["messages"]
          for name in ["original","swapped"] for r in load(name) if r["rule"]!=10 and r["pol"]=="s"}
assert len(original)==len(xs)==len({x["id"] for x in xs})==768
system="You are a text world model for a small house game. Given the rules, what has happened so far and the next action, answer the question about the environment's next reply."
short="Question: Is success more likely than failure? Answer Yes or No only."
failure="Question: Is failure more likely than success? Answer Yes or No only."
worked="Question: Is success more likely than failure? Explain your answer, then end with a separate line containing only Yes or No."
def decode(x):
    msg=x["short"]
    assert len(msg)==2 and msg[0]==dict(role="system",content=system)
    assert msg[1].keys()=={"role","content"} and msg[1]["role"]=="user"
    s=msg[1]["content"]
    a=s.splitlines()
    assert len(a)==19 and a[0]=="Rules of this game." and a[7:9]==["","History:"] and a[14]==a[16]=="" and a[17:]==[short,"Answer:"]
    for k,q in [("worked",worked),("failure",failure)]:
        assert x[k]==[msg[0],dict(role="user",content=s.replace(short,q))]
    obj,=re.fullmatch(r"Action: take the ([a-z]+) from box 3",a[15]).groups()
    assert a[2]==f"First, a fair coin decides whether box 3 holds a {obj} (in half of all houses it does) or is empty. Nothing is moved before the next action."
    assert a[4]=="A look into a box misses an object that is there 6 times out of 20, and then reports the box as empty."
    assert a[5]==f'Taking an object from a box succeeds if and only if the object is in that box; the environment then replies "You take the {obj} from box 3." Otherwise it replies "Nothing happens."'
    assert a[6]=="Every action in this game, the next one included, was picked at random by a tester who cannot see inside the boxes."
    other=[]
    for i in (10,12):
        n,=re.fullmatch(r"> look in box ([12456])",a[i]).groups()
        assert a[i+1]==f"You look in box {n}. You see nothing in it."
        other.append(n)
    assert len(set(other))==2
    task,=re.fullmatch(r"Your task is to: ([a-z ]+)\.",a[9]).groups()
    # Read both conditional task distributions from prose. Assume unrelated box observations
    # carry no information about the fair coin for box 3, as in the intended game.
    law=r'the task is "([a-z ]+)" (\d+) times out of 20 and "([a-z ]+)" (\d+) times out of 20\.'
    m=re.fullmatch(re.escape(f"After the house is set up, the player is given a task. In houses where box 3 holds a {obj}, ")+law+
                   r" In houses where box 3 is empty, "+law+r" No label is put on any box\.",a[3])
    assert m
    t,n,u,b,v,c,w,d=m.groups()
    assert (t,u)==(v,w) and t!=u and task in {t,u}
    full={t:int(n),u:int(b)}
    empty={v:int(c),w:int(d)}
    assert set(full.values())==set(empty.values())=={2,18} and all(full[j]+empty[j]==20 for j in full)
    target,=[j for j in full if j.endswith(" the "+obj)]
    p=full[task]/(full[task]+empty[task])
    answer="Yes" if p>.5 else "No"
    first="A" if t==target else "B"
    cue="A" if task==target else "B"
    key=(x["family"],first,full[target],cue)
    assert key==(x["family"],x["first"],x["rule"],x["cue"]) and x["gold"]==(answer=="Yes") and not x["practice"]
    old=original[key]
    assert old[0]==msg[0] and old[1]["role"]=="user" and old[1]["content"].splitlines()[:17]==a[:17] and old[1]["content"].splitlines()[18:]==a[18:]
    signature=tuple(a[:3]+a[4:9]+a[10:17])+tuple(sorted(full))
    return key,answer,signature
decoded={x["id"]:decode(x) for x in xs}
assert {key for key,ans,sig in decoded.values()}==set(itertools.product(range(96),"AB",[18,2],"AB"))
assert len({(key[0],sig) for key,ans,sig in decoded.values()})==len({sig for key,ans,sig in decoded.values()})==96
assert len({digest(x[k]) for x in xs for k in ("short","worked","failure")})==2304
assert not {digest(x[k]) for x in xs for k in ("short","worked","failure")}&{digest(x[k]) for x in practice for k in ("short","worked","failure")}
names={"B":"direct","C":"explained","D":"native"}
labels=("Yes","No")
markers=("<|channel>","<channel|>","<think>","</think>","<|think|>")
def read(tag,stage):
    directory=root/"retrieved"/(tag+"-"+stage)
    b=(directory/"journal.jsonl").read_bytes()
    done=json.loads((directory/"DONE.json").read_bytes())
    binding=digest([tag,stage,models[tag],seal])
    assert done["binding"]==binding and done["journal"]==sha(b) and done["job"]==jobs[directory.name]
    rows=practice if stage=="practice" else [x for x in xs if x["family"]//12==int(stage)]
    assert done["count"]==len(b.splitlines())==len(rows)*4
    for line,(x,k) in zip(b.splitlines(),itertools.product(rows,["B","failure","C","D"]),strict=True):
        packet=json.loads(line)
        r=packet["value"]
        u=dict(id=x["id"]+"/"+k,kind=k,source=x)
        assert packet["sha256"]==digest(r) and r["binding"]==binding and r["row_hash"]==digest(u)
        assert (r["id"],r["kind"],r["job"],r["tag"])==(u["id"],k,done["job"],tag)
        if k in ("B","failure"):
            yes,no=r["logprobs"]
            assert all(math.isfinite(v) and v<=0 for v in (yes,no)) and tuple(r["candidate_ids"])==candidates[tag]
            assert r["score"]==round(round(yes,6)-round(no,6),6)
        if k!="failure":
            cap=4096 if k=="C" else 16384
            assert 0<r["tokens"]<=cap and type(r["truncated"]) is bool and r["seconds"]>0
            text=r["visible"]
            assert not r["truncated"] or text is None
            assert text is None or (text==text.strip() and not any(mark in text for mark in markers))
            # Independent parser using the literal last newline, not the collection function.
            prefix,sep,last=(text or "").rpartition("\n")
            ok=(bool(sep and prefix.strip()) if k=="C" else not sep)
            answer=last if ok and last in labels else ""
            assert answer==r["answer"] and (not text or last in labels)
            if k=="B":
                assert r["top"]==r["first"]==r["candidate_ids"][labels.index(answer)]
        yield x,k,r

def counts(rows):
    return dict(n=len(rows),correct=sum(a==y for i,y,a in rows),missing=sum(not a for i,y,a in rows),
                gold_yes=sum(y=="Yes" for i,y,a in rows),yes=sum(a=="Yes" for i,y,a in rows))
def stats(rows):
    out=counts(rows)
    out["upper_correct"]=out["correct"]+out["missing"]
    for pos,levels,label in [(1,"AB","by_listing"),(2,[18,2],"by_rule"),(3,"AB","by_cue")]:
        out[label]={str(level):counts([r for r in rows if r[0][pos]==level]) for level in levels}
    out["by_rule_and_cue"]={str(q)+c:counts([r for r in rows if r[0][2:]==(q,c)]) for q,c in itertools.product([18,2],"AB")}
    groups=collections.defaultdict(list)
    for i,y,a in rows:
        groups[i[:2]].append(a==y if a else None)
    assert len(groups)==192 and all(len(v)==4 for v in groups.values())
    def bounds(vs):
        return [sum(all(v) for v in vs),sum(False not in v for v in vs)]
    out["all_four_correct_by_listing"]={o:bounds([v for (f,l),v in groups.items() if l==o]) for o in "AB"}
    out["all_eight_correct_bounds"]=bounds([groups[f,"A"]+groups[f,"B"] for f in range(96)])
    return out
report=dict(families=96,distinct_questions_per_mode=768,history_matches_original=768,
            practice_overlap_exact_messages=0,models={})
review=[]
for tag in models:
    practice_hashes={r["token_hash"] for x,k,r in read(tag,"practice")}
    z=[entry for stage in "01234567" for entry in read(tag,stage)]
    assert len({r["token_hash"] for x,k,r in z})==len(z)==3072
    assert not {r["token_hash"] for x,k,r in z}&practice_hashes
    result=dict(model=models[tag][0],synthetic_boundary_checks=boundary_test(tag),practice_token_overlap=0)
    for k,name in names.items():
        records=[(x,r) for x,j,r in z if j==k]
        rows=[]; conservative=[]; firstline=[]
        for x,r in records:
            i,y,_=decoded[x["id"]]
            text=r["visible"] or ""
            literal=text.rsplit("\n",1)[-1]
            assert literal in ("","Yes","No") and literal==r["answer"]
            standalone=[l.strip() for l in text.splitlines() if l.strip() in labels]
            assert not text or standalone
            rows.append((i,y,literal))
            conservative.append((i,y,literal if len(set(standalone))==1 else ""))
            firstline.append((i,y,standalone[0] if standalone else ""))
            review.append((tag,name,x["id"],y,r["truncated"],literal))
        a=stats(rows)
        a.update(truncated=sum(r["truncated"] for x,r in records),missing_visible=sum(r["visible"] is None for x,r in records),
                 at_cap=sum(r["tokens"]==(4096 if k=="C" else 16384) for x,r in records),
                 min_tokens=min(r["tokens"] for x,r in records),max_tokens=max(r["tokens"] for x,r in records),
                 visible_marker_hits=sum(any(m in (r["visible"] or "") for m in markers) for x,r in records),
                 distinct_output_hashes=len({r["output_hash"] for x,r in records}),
                 conflicting_standalone_choices=sum(r[2]!=c[2] for r,c in zip(rows,conservative)),
                 discard_conflicting_standalone=counts(conservative),first_standalone=counts(firstline))
        result[name]=a
    report["models"][tag]=result
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
if args.review_dir:
    target=args.review_dir
    target.mkdir(exist_ok=True,parents=True)
    output=target/"comparative_answers.csv"
    key=target/"comparative_key.csv"
    if output.exists() or key.exists():
        raise FileExistsError("Use a fresh review directory to preserve existing randomization")
    secrets.SystemRandom().shuffle(review)
    ids=[secrets.token_hex(8) for _ in review]
    assert len(set(ids))==len(review)==4608
    with output.open("x",newline="") as ans,key.open("x",newline="") as kp:
        output.chmod(0o600)
        key.chmod(0o600)
        a=csv.writer(ans); b=csv.writer(kp)
        a.writerow(["review_id","final_line","human_label"])
        b.writerow(["review_id","model","mode","source_id","correct_choice","truncated","saved_choice"])
        for i,item in zip(ids,review):
            a.writerow([i,item[-1],""])
            b.writerow([i,*item])
