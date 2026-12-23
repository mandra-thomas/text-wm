import json, time, sys, random, collections
sys.path.insert(0, '.')
from wf.research.clx import ctg
from wf.textcraft import world as W
# usage: python scripts/clx_ctg_validate.py CLX_v3_pool.json  (ILP against breadth-first search; approx vs exact)
rows = json.load(open(sys.argv[1]))['rows']
rows = [r for r in rows if r['depth'] >= 2 and not r['fewshot'] and r['plan']]
t=time.time(); res={}
for r in rows: res[r['iid']] = ctg.ilp_cost_to_go(r['iid'], {})
print('ilp all', len(rows), round(time.time()-t,1), 's; None:', sum(v is None for v in res.values()))
diff = collections.Counter((r['plan'] - res[r['iid']]) for r in rows if res[r['iid']] is not None)
print('approx - ilp:', sorted(diff.items()))
# compare with BFS on small ones + random walks
rng = random.Random(1); mism = 0; n = 0
small = [r for r in rows if res[r['iid']] is not None and res[r['iid']] <= 7]
for r in rng.sample(small, 40):
    g = r['iid']
    b = ctg.bfs_cost_to_go(g, {}, node_cap=200000)
    if b[1]: n += 1; mism += b[0] != res[g]
    # random walk: execute random feasible actions from the variants/bases, then compare
    env, _ = W.new_env(list(W.recipe_tree(g)), g)
    for _ in range(rng.randint(1, 4)):
        opts = [f"get {rng.randint(1,9)} {W.name_of(x)}" for x in ctg._bases(g)]
        opts += ["craft %d %s using %s" % (oc, W.name_of(o), ", ".join(f"{c} {W.name_of(i)}" for i, c in inp)) for o, oc, inp in ctg._variants(g) if o != g]
        W.step(env, rng.choice(opts))
    inv = dict(env.inventory)
    a = ctg.ilp_cost_to_go(g, inv); b = ctg.bfs_cost_to_go(g, inv, node_cap=200000)
    if b[1]: n += 1; mism += (b[0] != a); 
    if b[1] and b[0] != a: print('MISMATCH', r['name'], inv, a, b)
print('bfs comparisons', n, 'mismatches', mism)
long = sorted([(res[k], k) for k in res if res[k] is not None])
print('ilp hist', sorted(collections.Counter(res.values()).items()))
