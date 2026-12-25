"""Pure public-input policy plus evaluator-side paired simulator. No model loading."""
import hashlib, json, math, re
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType
from dep_env import EnvState
from frozen import BUDGETS, TASK, topdown_chain_candidates, visible_order, round_grid

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'design.json').read_text())
calibration = (ROOT/'dscl_calib_v1.json').read_bytes()
if hashlib.sha256(calibration).hexdigest() != CFG['calibration_sha256']:
    raise ValueError('calibration mismatch')
TAU = {c: json.loads(calibration)['models'][CFG['model']][c][CFG['cutoff']] for c in ('aware','blind')}
if TAU != {'aware': 1.578125, 'blind': 0.53125} or BUDGETS != {int(k):v for k,v in CFG['budget_by_depth'].items()}:
    raise ValueError('unexpected thresholds or budget')

@dataclass(frozen=True, slots=True)
class Inputs:
    inputs: tuple

@dataclass(frozen=True, slots=True)
class Public:
    recipes: str
    goal_item: str
    initial_inv: tuple

    def recipe_map(self):
        graph = {}
        for line in self.recipes.splitlines()[1:]:
            out, lft, rgt = re.fullmatch(r'- craft ([a-z ]+): requires 1 ([a-z ]+) and 1 ([a-z ]+)',line).groups()
            graph[out] = Inputs((lft,rgt))
        return graph

def project(spec):
    return Public(spec.recipe_book_text(), spec.goal_item, tuple(spec.initial_inv))

def order(public, history, arm):
    native = topdown_chain_candidates(public, tuple(history))
    if not native or len(native) != len(set(native)):
        raise ValueError('empty or duplicate proposal')
    if arm == 'N':
        return native
    if arm != 'P':
        raise ValueError('unknown order')
    # Bind K in a fresh globals mapping. The shared frozen module is never mutated.
    ranker = FunctionType(visible_order.__code__, dict(visible_order.__globals__, K=len(native)))
    row = dict(history=public.recipes, tasks={'goal':TASK+public.goal_item+'.'},actions=native)
    return [native[i] for i in ranker(row,'goal')[0]]

def choose(state, actions, cond, score_group, cache):
    if cond == 'none' or len(actions) == 1:
        return 0, 'unverified' if cond == 'none' else 'singleton', [], []
    tau = TAU[cond]
    messages = [state.messages_for(a,cond) for a in actions]
    keys = [json.dumps(m, sort_keys=True, separators=(',',':')) for m in messages]
    new = [i for i,k in enumerate(keys) if k not in cache]
    if new:
        # Exactly the upstream score_group interface. No feasibility or mock oracle data.
        scores = score_group([messages[i] for i in new])
        for i,s in zip(new,scores,strict=True):
            value = float(s.get('L_raw',s.get('L')))
            if not math.isfinite(value):
                raise ValueError('nonfinite score')
            cache[keys[i]] = round_grid(value)
    values = [cache[k] for k in keys]
    passed = [v > tau for v in values]
    return (passed.index(True) if any(passed) else 0,
            'accepted' if any(passed) else 'fallback', values, passed)

def execute(spec, arm, cond, score_group=None, cache=None):
    if cache is None:
        cache = {}
    state = EnvState(spec, list(spec.initial_inv))
    public = project(spec)
    trace = []
    cap = BUDGETS[spec.depth]
    while not state.done and state.step_idx < cap:
        actions = order(public, state.history, arm)
        index, route, scores, passed = choose(state, actions, cond, score_group, cache)
        selected = actions[index]
        # Evaluator starts here. Labels never flow back into selection.
        before = state.cost_to_go()
        useful = []
        for a in actions:
            clone = state.copy()
            ok,_ = clone.step(a)
            useful.append(ok and clone.cost_to_go() == before-1)
        ok,obs = state.step(selected)
        if arm == 'P' and not useful[0]:
            raise AssertionError('public first action fails to make optimal progress')
        trace.append(dict(actions=actions, selected=selected, route=route, ok=ok, obs=obs,
                          useful=useful, scores=scores, passed=passed, remaining=state.cost_to_go()))
    return dict(J=state.step_idx if state.won else cap, success=int(state.won), trace=trace)

def paired(spec, score_group=None):
    # CPU diagnostics use only no-verifier episodes. Planted tests supply a scorer.
    cache = {}
    conds = ['none'] if score_group is None else ['none','blind','aware']
    arms = {o+'_'+c:execute(spec,o,c,score_group,cache) for c in conds for o in ('N','P')}
    return dict(id=spec.game_id, mode=spec.obs_mode, depth=spec.depth, arms=arms,
                optimum=EnvState(spec,list(spec.initial_inv)).cost_to_go(), unique_queries=len(cache))
