"""Reproduce the prospective normal-approximation sensitivity grid; no empirical inputs."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    normal = NormalDist()
    rows = []
    for comparisons in (1, 4, 8):
        for power in (.8, .9):
            for effect_sd in (.15, .25, .4):
                n = math.ceil(((normal.inv_cdf(1 - .05 / (2 * comparisons))
                                + normal.inv_cdf(power)) / effect_sd) ** 2)
                rows.append(dict(family_size=comparisons, power=power,
                                 paired_standardized_effect=effect_sd,
                                 independent_units_normal_approx=n))
    result = dict(status='prospective analytic sensitivity, not empirical power',
                  assumptions='Independent paired units; normal approximation; Bonferroni two-sided familywise alpha .05; variance known for planning; no attrition or cluster design effect included. Validate by simulation before freeze.',
                  rows=rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
