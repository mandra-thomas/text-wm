"""Summarize transfer results from transfer.py without access to any reserved data."""
import json
from pathlib import Path
import numpy as np
from transfer import ci,perunit,HERE
def report(out):
    data={p.stem:json.loads(p.read_text()) for p in sorted(out.glob('*.json')) if p.name!='source_hashes.json'}
    lines=['# Results of frozen transfer and state composition','',
        'All panels are exploratory reuses. The quantities below are squared probability errors against the exact reference, equally weighted over supported cells. Unless specified, the comparison uses open histories and nonrandom reliability. Lower is better. Probability intervals are 95% paired t intervals conditional on the transferred fits, indexed by item or CSA mirror pair. The same checkpoints recur across panels. No multiplicity adjustment or independent confirmation is claimed.','']
    def table(header):
        lines.extend(['| '+' | '.join(header)+' |','|'+'---|'*len(header)])
    def row(*vals):
        lines.append('| '+' | '.join(f'{x:.5f}' if isinstance(x,float) else str(x) for x in vals)+' |')
    def vals(z,keys=('ordinary','projected','rule')):
        return [z['metrics'][k]['mse'] for k in keys]
    def interval(z):
        return ' [%.5f, %.5f]'%tuple(z['paired']['projected-minus-ordinary']['interval'][1:])
    lines.extend(['## Graded Bayesian house','',
        'The action succeeds only eight times in ten when the object is present. The state question offers the valid transfer target for a log likelihood update. A model neutral phrase at random reliability supplies a separate baseline for each channel and public prior. The reference for each named condition uses its actual prior and source rule. Only Gemma passed the original graded-evidence requirement. The remaining rows are descriptive, and no model passed every prerequirement for a coherence-residual interpretation.',''])
    table(['Model','Goal ordinary','Goal projected','Goal rule','Change interval','Poster ordinary','Poster projected','Poster rule'])
    for m,r in data.items():
        x=r['BG']['state'];row(m,*vals(x['goal_nonzero']),interval(x['goal_nonzero']),*vals(x['poster_nonzero']))
    lines.extend(['','Both signs must be checked against ordinary. Mistral and Qwen3.5 show lower pooled error but higher error on positively reliable goals. Both failed the original graded-evidence qualification.',''])
    table(['Model','Positive ordinary','Positive projected','Positive rule','Negative ordinary','Negative projected','Negative rule'])
    for m,r in data.items():
        x=r['BG']['state'];row(m,*vals(x['goal_positive']),*vals(x['goal_negative']))
    lines.extend(['','Transfer to other public priors and evidence strengths. Each triple gives ordinary, projected and rule errors for the named goal. The weaker pair uses reliabilities of three and seven in ten, absent from LS. The two nonuniform priors have only the stronger pair.',''])
    table(['Model','Prior 0.2','Prior 0.5','Prior 0.8','Weaker pair','Stronger pair'])
    for m,r in data.items():
        x=r['BG']['state'];row(m,*[' / '.join('%.4f'%v for v in vals(x['goal_'+key])) for key in ('prior2','prior5','prior8','strength2','strength4')])
    lines.extend(['','The next comparison fixes an even prior and the two extreme source reliabilities. Conditional transitions are measured outcome probabilities after stating the state, retaining the named task or using the neutral phrase at random reliability. Ordinary and projected belief use the frozen LS slopes. Conditional probabilities use raw paired log odds. Exact belief is an oracle control. Exact dynamics multiply estimated belief by 0.8. This is a controlled analogue of FACT, with different wording and a stochastic transition.',''])
    table(['Model','Visible ordinary','Visible projected','Neutral ordinary','Neutral projected','Neutral exact belief','Exact dynamics ordinary','Exact dynamics projected','Exact dynamics rule'])
    for m,r in data.items():
        x=r['BG']['kernel']['goal_nonzero'];row(m,*vals(x,('visible_ordinary','visible_projected','neutral_ordinary','neutral_projected','neutral_exact','exact_ordinary','exact_projected','exact_rule')))
    lines.extend(['','## Competing sources','',
        'The objective changes while the companion notice, order and family stay fixed. Both code assignments are averaged in log odds. The neutral exploration prompt keeps the notice but removes the objective generator and independence rule. Only Gemma passed the original gates. Both Qwens failed the deterministic notice check. Qwen3.5 also failed the goal-free reliability check. Relative to LS, this changes the readout, histories, names, wording and companion structure.',''])
    table(['Model','Ordinary','Projected','Rule','Change interval','Projected objective first','Projected notice first','Projected random notice','Projected reliable notice','Projected reversed notice'])
    for m,r in data.items():
        if 'CSA' not in r:continue
        x=r['CSA']['coded_goal'];z=x['nonzero'];row(m,*vals(z),interval(z),*[x[k+'_nonzero']['metrics']['projected']['mse'] for k in ('order0','order1','companion5','companion9','companion1')])
    lines.extend(['','The sign split below refers to the objective reliability, holding each notice fixed before averaging.',''])
    table(['Model','Positive ordinary','Positive projected','Positive rule','Negative ordinary','Negative projected','Negative rule'])
    for m,r in data.items():
        if 'CSA' not in r:continue
        x=r['CSA']['coded_goal'];row(m,*vals(x['positive']),*vals(x['negative']))
    lines.extend(['','No matched withheld notice or neutral natural-language continuation exists. For both sources the following means compare the original naming half-contrast for the reversed rule with the corresponding odd component, in nats. The companion is random, both orders are included, and the two formats use exactly the same 32 families, grouped into 16 mirror pairs. The exact reversed value is about −2.197. The odd component is computed before calibration. Equal and opposite directions after projection are algebraic.',''])
    table(['Model','Source','Code original','Code odd','Natural original','Natural odd'])
    for m,r in data.items():
        if 'CSA' not in r:continue
        z=r['CSA']['direction']
        for source in ('goal','notice'):
            row(m,source,*[z[f'matched_{fmt}_{source}_orderboth_companion5_q-4'][key][0] for fmt in ('code','NL') for key in ('raw_half_logit','odd_logit')])
    lines.extend(['','## LS carrier transfer','',
        'Each cell contains ordinary, projected and rule errors with the goal fit from the other 48 items. Card and conditional goal panels have the stronger pair only. The desire variants lack the noisy observation. The full LS numerical carrier includes both strengths. The same LS items and wording families recur, so this is within-benchmark transfer. Qwen3-8B and OLMo failed the original label-slope check.',''])
    table(['Model','Label','Wall card','Wanted','Unwanted'])
    for m,r in data.items():
        row(m,*[' / '.join('%.4f'%v for v in vals(r['carriers'][k]['frozen']['open_nonzero'])) for k in ('label','card','desired','undesired')])
    lines.extend(['','The verbal assignment is independently phrased as random. Ordinary movement is the absolute difference from the calibrated exploration-task baseline. The subtraction subtracts the score of the numerical random task with the same name, using the frozen ordinary slope. This reduction is not a forced projection zero. The intervention could still be worse than simply ignoring a publicly random cue.',''])
    table(['Model','Ordinary movement','Subtracted movement','Ordinary error','Subtracted error','Neutral error'])
    for m,r in data.items():
        x=r['carriers']['goal']['frozen']['verbal_open']['metrics']
        row(m,*[x[k]['movement'] for k in ('ordinary','subtract_numerical_random')],*[x[k]['mse'] for k in ('ordinary','subtract_numerical_random','blind')])
    lines.extend(['','## Action-free belief and explicit evidence','',
        'EXP1b shares the 96 LS evaluation families. Frozen fits exclude the corresponding item half. A within-panel refit uses only numerical conditions and opposite halves. The state readout without a stated posterior matches the FACT belief prompt. Applying exact LS dynamics simply returns this belief. The explicit posterior already gives the answer and is an oracle input. Qwen3.5 failed the stated-number uptake check for the random state comparison. Qwen3.5 settled-failure action readout failed its settledness gate. The frozen EXP1b results and original limits remain controlling.',''])
    table(['Model','Readout','Frozen ordinary','Frozen projected','Frozen rule','Refit ordinary','Refit projected','Refit rule'])
    for m,r in data.items():
        for k,x in r.get('EXP1b',{}).items():
            row(m,{'ST0':'State','YN0':'Action','STP':'State with exact posterior','YNP':'Action with exact posterior'}[k],*vals(x['frozen']['open_nonzero']),*vals(x['refit']['open_nonzero']))
    lines.extend(['','The per-model JSON files include sign splits, baseline and legitimate-update errors, regret, both name shifts against the stated reference, conditional intervals, and source-order diagnostics. The compressed NumPy files retain the underlying cells, family identities and predictions. In BG state arrays, conditional columns outside the conditional mask and bare references outside the even prior are placeholders excluded from all metrics. Direct projection on a stochastic outcome is only a stress test because the state likelihood ratio does not add to the outcome log odds. No model transition result is inferred from a programmed transition.'])
    (out/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report(HERE/'transfer_outputs')
