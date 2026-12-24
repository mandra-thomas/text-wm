"""Run at the CLX pilot commit with the pinned frozen recipe database present."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import argparse
import sys
from math import ceil, sqrt

SOURCE_COMMIT = "509eace175fcd6654e46227f16268cd924b01758"
PINNED = {
    "wf/research/clx/ctg.py": "11fbb54019d0cd05e0c315c90dc708a5e9e60a367fcbc0eeb234b81d49438987",
    "wf/research/clx/data/clx_v4_pool_goals.json": "2ea24b18010103912fb6fd9c2315f1768990917dfd77a11905525c85dac14115",
    "wf/research/clx/data/pilot_goals.json": "1e9730c7c3413b0fc3ef582871bf2c762ef067a20c99212354044ce17e60e645",
    "wf/textcraft/__init__.py": "6c25d796bb64d4f040013114807f509ba39e5bc14c9401805f43eef50b88d344",
    "wf/textcraft/data/recipes_frozen.json": "5216d3a58a708a6181d3b948cc45e81c8f3ea6197246b4657fffd302df26d65f",
    "wf/textcraft/freeze.py": "82d2bd7921a141527c01793f2b69cd24c79ec1cc1a395a12d446d22797e39475",
    "wf/textcraft/upstream/__init__.py": "8c7bc2c56758c8aa8036bc2bd20006488ff31ae6788f4ff736e0033cbc8ba156",
    "wf/textcraft/upstream/crafting_tree.py": "5aa670109f3422de1c0d683078732b821dc4ec34863d6fc0694156f7d4ba9ff5",
    "wf/textcraft/upstream/environment.py": "690ec9c1f659fe6930afcd79e02f86723069fcc242d063cf7f1142d53ae6aefb",
    "wf/textcraft/upstream/utils.py": "db45542eba4148c82c506197713fa646d4b2aa0743ed979b653829f855264d42",
    "wf/textcraft/world.py": "8c6862389f5513d255951aa0e7f1a7420f12c81f8438a0e25475a43b39678749",
    "notes/research/paperA_cpu/CLXP_analysis_2026-12-23/metrics.json": "fef37f591af398f9c36e0f1cc746be9bf30c2f793393996596c70d10c8d59dc8"
}
METRICS = "notes/research/paperA_cpu/CLXP_analysis_2026-12-23/metrics.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(root):
    for path, digest in PINNED.items():
        require(sha256((root/path).read_bytes()).hexdigest() == digest, f"input changed: {path}")
    sys.path.insert(0, str(root))
    from wf.research.clx import ctg
    from wf.textcraft import world
    for module in (ctg,world):
        require(Path(module.__file__).resolve().is_relative_to(root), "wrong source module")
    return ctg, world


def setup(root):
    global ctg, W
    ctg, W = load_inputs(root)


    folder = Path(ctg.__file__).parent / "data"
    pilot = json.loads((folder / "pilot_goals.json").read_text())
    pool = json.loads((folder / "clx_v4_pool_goals.json").read_text())
    excluded = {"blue dye", "dark oak planks", "golden carrot", "acacia sign",
                "birch sign", "fire charge", "gold ingot", "granite", "light gray dye"}
    used = {row[0] for row in pilot["episodes"]}
    outside = [i for i,d in W.goal_pool() if d >= 2 and i not in pool["goals"]
               and W.name_of(i) not in excluded]
    require(len(outside) == 147 and len(used) == 47 and used <= set(outside), "inventory mismatch")
    unseen = sorted(set(outside)-used)
    return pilot, pool, used, outside, unseen


def shape(goal):
    by_output = defaultdict(list)
    for item, produce, inputs in ctg._variants(goal):
        by_output[item].append((produce, inputs))
    @lru_cache(None)
    def tree(i):
        return tuple(sorted((produce, tuple(sorted((n,tree(k)) for k,n in inputs)))
                            for produce,inputs in by_output[i]))
    return sha256(repr(tree(goal)).encode()).hexdigest()

def order_cost(goal, batches):
    """Minimum number of gets and crafts to complete a fixed batch order."""
    variants = ctg._variants(goal)
    bases = ctg._bases(goal)
    items = sorted({o for o, _, _ in variants} |
                   {i for _, _, inp in variants for i, _ in inp})
    item_id = {item:j for j,item in enumerate(items)}
    n = len(variants)
    # A goal is never its own ancestor. A successful single-batch plan repeated
    # k times is feasible, so an optimum cannot use more crafts than this.
    feasible = ctg.ilp_cost_to_go(goal, {})
    if feasible is None:
        raise ArithmeticError("single-batch solver failed")
    bound = batches * feasible
    matrix = np.zeros((len(items) + 1, n + len(bases)))
    for j,(out,produce,inputs) in enumerate(variants):
        matrix[item_id[out],j] += produce
        for i, amount in inputs:
            matrix[item_id[i],j] -= amount
        matrix[-1,j] = int(out == goal)
    for j, base in enumerate(bases):
        maximum = max(dict(inputs).get(base,0) for _,_,inputs in variants)
        matrix[item_id[base],n+j] = maximum*bound
    lower = np.zeros(len(items) + 1)
    lower[-1] = batches
    result = milp(c=np.ones(matrix.shape[1]),
        constraints=LinearConstraint(matrix, lower, np.inf),
        integrality=np.ones(matrix.shape[1]),
        bounds=Bounds(np.zeros(matrix.shape[1]),np.r_[np.full(n,bound),np.ones(len(bases))]),
        options={"mip_rel_gap":0.0})
    if not result.success:
        raise ArithmeticError(result.message)
    rounded = np.rint(result.x)
    require(np.all(matrix @ rounded >= lower) and abs(result.fun-rounded.sum()) < 1e-6,
            "integer solution violated a constraint")
    return int(rounded.sum())


def grouped(goals):
    """Conservatively merge targets linked by final noun or anonymous recipe tree."""
    parts = []
    for goal in sorted(goals):
        part = {("tree",shape(goal)),("noun",W.name_of(goal).split()[-1])}
        hits = [other for other in parts if part & other]
        for other in hits:
            parts.remove(other)
            part.update(other)
        parts.append(part)
    return parts


def size(root):
    pilot, pool, used, outside, unseen = setup(root)
    base = {i:ctg.ilp_cost_to_go(i,{}) for i in outside}
    require(all(base[i] == order_cost(i,1) for i in outside), "single-batch parity")
    require({i for i,n in base.items() if n is not None and 15<=n<=28} == {r["iid"] for r in pilot["long"]},
            "long pilot selection not reproduced")
    prior_shape = {shape(i) for i in used | set(pool['goals'])}
    output = dict(outside=len(outside), pilot=len(used), unused=len(unseen),
                  remaining_single_batch_histogram=dict(sorted(Counter(base[i] for i in unseen).items())),
                  distinct_long_shapes=len({shape(r["iid"]) for r in pilot["long"]}),
                  grouped_long=len(grouped([r["iid"] for r in pilot["long"]])),
                  long_banner_count=sum(r["iid"].endswith("_banner") for r in pilot["long"]),
                  orders={})
    for k in (4,8,12):
        plans = {i:order_cost(i,k) for i in unseen}
        eligible = [i for i,n in plans.items() if n is not None and 15<=n<=28]
        novel = [i for i in eligible if shape(i) not in prior_shape]
        clusters = grouped(novel)
        # One deterministic representative per component, drawing no inference from this order.
        def key(i):
            return sha256(("development-orders-20261224|"+i).encode()).hexdigest()
        reps = sorted((min((i for i in novel if ("tree",shape(i)) in group),key=key)
                       for group in clusters), key=key)
        output["orders"][k] = dict(unresolved=sum(n is None for n in plans.values()),
            eligible_goals=len(eligible), coarse_shapes=len({shape(i) for i in eligible}),
            shapes_absent_from_pilot_and_pool=len({shape(i) for i in novel}),
            distinct_goals_with_absent_shapes=len(novel),
            grouped_distinct=len(grouped(novel)),
            development_representatives=[dict(goal=i, batches=k, optimal_steps=plans[i]) for i in reps],
            plans=dict(sorted(Counter(plans[i] for i in eligible).items())))
    output.update(source=SOURCE_COMMIT, pinned_sha256=PINNED, single_batch_parity=len(base))
    pilot_metrics = json.loads((root/METRICS).read_text())
    qwen = pilot_metrics["models"]["qwen3.8-27b"]
    sd = qwen["rungs"]["3.0"]["long"]["sd"]
    n = output["orders"][12]["grouped_distinct"]
    output["precision_sensitivity"] = {
        "design_only": True, "historical_single_goal_long_pair_sd":sd,
        "four_seeds_per_component": [
            dict(intraclass_correlation=rho, assumed_independent_components=n,
                 normal_half_width=1.96*sd*sqrt((1+3*rho)/(4*n)),
                 components_for_one_interaction_half_width=ceil((1.96*sd)**2*(1+3*rho)/4))
            for rho in (0.0, 0.25, 0.5, 1.0)
        ]}
    incl = output["orders"][12]["development_representatives"][:2]
    output["two_family_one_seed_proposer_scenario"] = dict(
        arms=2, seconds_per_new_state=qwen["s_per_new_state"],
        no_cache_state_budget=2*sum(3*r["optimal_steps"]+6 for r in incl),
        historical_pace_hours_plus_30pct=1.3*qwen["s_per_new_state"]*2*
        sum(3*r["optimal_steps"]+6 for r in incl)/3600)
    return output


def publish(data, out):
    out.mkdir(parents=True,exist_ok=False)
    (out/"metrics.json").write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    rows = []
    for k, r in data["orders"].items():
        rows.append(f"| {k} | {r['eligible_goals']} | {r['coarse_shapes']} | "
                    f"{r['distinct_goals_with_absent_shapes']} | "
                    f"{r['shapes_absent_from_pilot_and_pool']} | {r['grouped_distinct']} |")
    intro = f"""# TextCraft development inventory and precision sensitivity

Only task definitions and published pilot summaries enter this CPU calculation. No proposal was generated. The original single-batch solver and the new integer program agreed for all {data['single_batch_parity']} targets outside the reserved pool. The {data['unused']} targets absent from the pilot have no plan lengths from 15 through 28. The pilot itself had {data['long_banner_count']} banners among 20 long targets and {data['grouped_long']} groups under the rule below.

A new order requires multiple successful batches of one target. This changes the task. The first two columns after batch count restrict optimal length to 15 through 28. The remaining columns also remove recipe shapes present in either the pilot or reserved pool. A group joins remaining targets that share an anonymous recipe shape or final noun, transitively. These groups are a design sensitivity, with no guarantee of statistical independence or novelty in the model's training data.

| Batches | Targets | Shapes | Retained targets | Retained shapes | Groups |
|---|---:|---:|---:|---:|---:|
"""
    end = """
The precision scenarios in metrics.json reuse the standard deviation of paired interaction savings on the previously measured long single-batch tasks for Qwen3.8-27B. They vary the assumed correlation among four seeds within a group. They do not estimate a repeated-order effect or certify power. The planner timing scenario uses the historical twelve-completion pace on a maximum-length visit count with no cache sharing. New prompts, verification, startup and queue time require independent measurement. A natural-exposure campaign remains unqualified.
"""
    (out/"report.md").write_text(intro+"\n".join(rows)+"\n"+end)
    (out/"SHA256SUMS").write_text("".join(
        sha256((out/name).read_bytes()).hexdigest()+"  "+name+"\n"
        for name in ("metrics.json","report.md")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    publish(size(args.source.resolve()), args.out)
