"""Recalculate prospective examples, explicitly conditional on assumed variances/effects."""
import argparse
import json
from math import ceil, log
from statistics import NormalDist

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('path')
a = p.parse_args()
d = json.load(open(a.path))
z = NormalDist()
q = d['query_counts_per_model']
assert list(q.values()) == [300*4*2*2, 300*2*4*2, 600*2*4*2*3,
                            600*2*4*2*3 + 600*2*4, 200*2*2*2*3*2,
                            600*2*4*2*4, 600*2*4*2*4+600*2*4,
                            800*2*4*2*4, 800*2*4*2*4+800*2*4]
s = d['stratified_zero_event']
assert abs(s['simultaneous_upper_bound_each'] - (1-(.05/4)**(1/75))) < 1e-14
assert s['n_each_for_upper_bound_at_most_01'] == ceil(log(.05/4)/log(.99))
t = d['gross_turnover_precision']
assert t['normal_95_n_at_prevalence_05'] == ceil(z.inv_cdf(.975)**2*.05*.95/.02**2)
assert t['normal_95_n_at_prevalence_50'] == ceil(z.inv_cdf(.975)**2*.25/.02**2)
s = d['selectivity_planning']
factor = (z.inv_cdf(1-.05/3)+z.inv_cdf(1-.1/3))**2
assert s['normal_n_ni'] == ceil(factor*(.05/.01)**2)
assert s['normal_n_nuisance'] == ceil(factor*(1/.25)**2)
assert not s['downstream_decision_endpoint_included']
b = d['paper_b_within_length']
assert b['normal_paired_seeds'] == ceil(((z.inv_cdf(1-.05/4)+z.inv_cdf(.9))*.1/.05)**2)
assert abs(b['simultaneous_halfwidth_at_assumed_sd'] - z.inv_cdf(1-.05/4)*.1/(b['normal_paired_seeds']**.5)) < 1e-14
assert b['new_panel_queries_existing_12_seeds'] == 2*12*4*900*3
assert b['new_panel_queries_50_seeds'] == 2*50*4*900*3
assert b['new_training_runs_50_seeds_if_retrained'] == 2*50*4
print('All planning scenarios reproduce; no empirical power claim.')
