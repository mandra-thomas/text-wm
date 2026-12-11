"""Failed retries of the object the task names, in B's regenerated training episodes (B's own streams; no model score)."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from wf.research.house import data as D, world as W

def replay(gen, seed, eps, stream):
    rng = np.random.default_rng([seed, stream, D._gen_id(gen)]); out = []
    for ep in eps:
        lay, carried, st = W.sample_layout(gen, ep.task, rng), set(), []
        for s in ep.steps:
            o = W.step(lay, carried, s.action, rng)
            if s.action[0] == "take" and o: carried.add(s.action[1])
            st.append((s.action, o))
        out.append(st)
    return out

def count(hists, tasks):
    """named retries: (carried takes precedence, as B2; any repeat of a failed take, carried or not)."""
    a = b = 0
    for st, g in zip(hists, tasks):
        if g == 2: continue
        carried, tried = False, set()
        for act, o in st:
            if act[0] != "take" or act[1] != g: continue
            if act[2] in tried:
                b += 1; a += int(not carried)
            if o: carried = True
            else: tried.add(act[2])
    return a, b

def job(x):
    gen, seed = x
    r = {}
    P = D.episodes_for_seed(gen, "P", 20000, seed); S = D.episodes_for_seed(gen, "S", 20000, seed)
    tp, ts = [e.task for e in P], [e.task for e in S]
    sets = {"P": ([[(s.action, s.obs) for s in e.steps] for e in P], tp), "S": ([[(s.action, s.obs) for s in e.steps] for e in S], ts),
            "PR_B_stream": (replay(gen, seed, P, 6), tp), "PR_other_stream": (replay(gen, seed, P, 4321), tp)}
    for k, (h, t) in sets.items():
        blocks = [count(h[i:i + 4000], t[i:i + 4000])[0] for i in range(0, 20000, 4000)]
        r[k] = {"all20000": count(h, t), "blocks_of_4000": blocks}
    # check against B's own training text for the PR arm
    txt = [s.text for s in D.build_sequences(gen, "PR", 200, seed)]
    mine = [D.render(W.task_text(t), h)[0] for h, t in zip(sets["PR_B_stream"][0][:200], tp[:200])]
    r["PR_text_matches_B"] = txt == mine
    return f"{gen} seed {seed}", r

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        out = dict(ex.map(job, [(g, s) for g in ("LR9", "LR1") for s in (0, 1, 2)]))
    for k, v in out.items(): print(k, json.dumps(v))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
