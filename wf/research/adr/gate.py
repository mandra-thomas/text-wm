"""ADR dev gates and admission for the scorer (design section 5): a thin wrapper around the frozen analysis.

The gate statistics, thresholds and the admission rule are computed by `wf.research.adr.analysis.gates` (the single
source of truth: the port of the design-time analysis, v4); this module holds no threshold or statistic of its own,
so the gates file the scorer writes before any goal prompt is identical to what the frozen analysis recomputes from
the same dev files (tests/test_adr_score.py checks both). What this wrapper adds are the scorer-side input refusals:
the families must be the dev families, one prompt set each, and every prompt set must hold exactly the prompts of the
33 goal-free gate cells (the neutral line of the goal arm, the base-rate arm and the anchors), so a goal key can
never reach a gate.
"""
from __future__ import annotations

from wf.research.adr import analysis as AN
from wf.research.adr import items as A


def assert_goal_free(prompts_list):
    """Refuse any prompt key outside the 33 gate cells (no goal key can reach a gate)."""
    gate = {A.prompt_key(c, j) for c in A.gate_cells() for j in A.MAPPINGS}
    for prompts in prompts_list:
        bad = set(prompts) - gate
        if bad:
            raise SystemExit(f'gates read only the goal-free gate cells; got {sorted(bad)[:3]}')
        if set(prompts) != gate:
            raise SystemExit(f'a dev family lacks gate prompts: {sorted(gate - set(prompts))[:3]}')


def gates(dev_fams, dev_prompts, gtok_pass=True):
    """dev_fams: the 32 dev families; dev_prompts: per family {prompt_key: {'scores': {code: lp}, 'mass': m}}.
    Returns `analysis.gates` on these inputs, after the refusals above."""
    if len(dev_fams) != len(dev_prompts):
        raise SystemExit('one prompt set per dev family')
    if any(f['partition'] != 'dev' for f in dev_fams):
        raise SystemExit('gates are computed on the dev families only')
    assert_goal_free(dev_prompts)
    return AN.gates(dev_fams, [{'prompts': p} for p in dev_prompts], gtok_pass)
