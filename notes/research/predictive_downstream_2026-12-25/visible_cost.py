"""Post-audit sensitivity: compute exact CED costs from the planner's text."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

import numpy as np
import forecast
from wf.research.ds_pa.dep_env import EnvState, EpisodeSpec, Recipe

RECIPE = re.compile(r'- craft (.+): requires 1 (.+) and 1 (.+)')
TASK = re.compile(r'Your task is to: craft a (.+)\.')


def observation_costs(row):
    """Use only public recipe text, inventory, action history and planner goal."""
    lines = row['history'].splitlines()
    recipes = [Recipe(m[1],(m[2],m[3]),'',0) for line in lines
               if (m:=RECIPE.fullmatch(line))]
    def items(prefix, default=None):
        value = next((s.removeprefix(prefix).removesuffix('.') for s in lines if s.startswith(prefix)),default)
        if value is None:
            return None
        return [] if value=='empty' else value.split(', ')
    bins = items('Available supply bins: ')
    initial = items('Starting inventory: ')
    reported = items('Current inventory: ')
    goal = TASK.fullmatch(row['tasks']['aware'])
    forecast.require(len(recipes)>0 and goal and bins is not None and initial is not None,'bad rendered state')
    spec = EpisodeSpec('', '', len(recipes)//2, 'explicit' if reported is not None else 'history_only',
                       recipes,bins,initial,'',goal[1],'')
    s = EnvState(spec,list(initial))
    for i,line in enumerate(lines):
        if line.startswith('> '):
            _, obs = s.step(line[2:])
            forecast.require(obs==lines[i+1], 'visible history reconstruction failed')
    forecast.require(reported is None or Counter(reported)==Counter(s.inv),'inventory reconstruction failed')
    before = s.cost_to_go()
    costs = []
    for action in row['actions']:
        next_state = s.copy()
        next_state.step(action)
        costs.append(1+next_state.cost_to_go()-before)
    return costs


def run(repo, panels):
    pins = forecast.git_json(repo,'input_pins.json')['pins']
    fit = forecast.read_panel(panels,'fit',pins)
    learner = [r for r in fit['rows'] if r['game'] in fit['roster']['learner']]
    fit_cost = np.asarray([observation_costs(r) for r in learner])
    forecast.require(np.array_equal(fit_cost,[r['outcome']['regret'] for r in learner]),'learner oracle drift')
    fit_weights = forecast.game_weights([r['game'] for r in learner])
    forecasts = {}
    labels, ids = None, None
    for ref in ('blind','neutral'):
        reference = forecast.read_panel(panels,ref,pins)['rows']
        roster = [r['id'] for r in reference]
        ids = roster if ids is None else ids
        forecast.require(ids==roster and len(set(ids))==len(ids),'unaligned reference panels')
        costs = np.asarray([observation_costs(r) for r in reference])
        lock = forecast.git_json(repo,'locks/'+ref+'.json')
        for model, prior in lock['models'].items():
            tau = prior['tau']
            b = forecast.score_arrays(learner,model,ref)
            e = forecast.score_arrays(reference,model,ref)
            r0 = forecast.select(b,tau[ref])
            j0 = forecast.select(e,tau[ref])
            old_cost = fit_cost[np.arange(len(r0)),r0]
            eval_cost = costs[np.arange(len(j0)),j0]
            # The binary reference cost already fixes the direction of each nonzero change.
            # Estimate its signed expected magnitude with an empirical training mean per cost.
            for target,ref_name in forecast.COMPARISONS:
                if ref_name!=ref:
                    continue
                for common in (False,True):
                    cut = tau[ref if common else target]
                    y = fit_cost[np.arange(len(r0)),
                                 forecast.select(forecast.score_arrays(learner,model,target),cut)]-old_cost
                    means = [np.average(y[old_cost==j],weights=fit_weights[old_cost==j]) for j in (0,1)]
                    geom,structure,_,_ = forecast.features(forecast.arrays(learner),target,b,tau[ref])
                    eg,es,_,_ = forecast.features(forecast.arrays(reference),target,e,tau[ref])
                    fit_x = np.column_stack((geom,structure,old_cost,fit_cost))
                    eval_x = np.column_stack((eg,es,eval_cost,costs))
                    direct = forecast.ridge(fit_x,y,fit_weights,eval_x)
                    p = forecast.build(learner,reference,model,target,ref,tau,common)
                    p['direct'].update(reference_cost_mean=np.asarray(means)[eval_cost],
                                       exact_cost_direct_ridge=direct)
                    forecasts[model,target,ref,common] = p,cut,costs
        labels = costs if labels is None else labels
        forecast.require(np.array_equal(labels,costs), 'reference history rendered differently')
    outcome = forecast.read_panel(panels,'outcomes',pins)['rows']
    observed = np.asarray([r['outcome']['regret'] for r in outcome])
    forecast.require(np.array_equal(labels,observed),'visible-cost reconstruction did not replicate oracle')
    current = forecast.read_panel(panels,'current',pins)['rows']
    forecast.require(ids==[r['id'] for r in current]==[r['id'] for r in outcome],'wrong roster')
    results = {}
    for (model,target,ref,common),(p,cut,costs) in forecasts.items():
        actual = forecast.select(forecast.score_arrays(current,model,target),cut)
        out = forecast.score_forecast(p,actual,costs,[r['game'] for r in current])
        results.setdefault(model,{}).setdefault(target+'-'+ref,{})['common' if common else 'native'] = {
            k:out['signed'][k] for k in ('reference_cost_mean','exact_cost_direct_ridge',
                                          'intact_donor_oracle_cost','independent_donor_oracle_cost')}
    return dict(eval_menus=len(observed),learner_menus=len(learner),eval_actions=observed.size,
                learner_actions=fit_cost.size,models=results)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('repo',type=Path)
    p.add_argument('panels',type=Path)
    p.add_argument('out',type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a.repo,a.panels),indent=2,allow_nan=False)+'\n')
