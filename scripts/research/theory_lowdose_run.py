"""Launcher for the low-dose privileged-share test (theory note section 7, test LD; GPU, NOT submitted).

Run with a clean checkout of B2's frozen code (tag research-B2-design-frozen-2026-12-11) on PYTHONPATH:

    PYTHONPATH=$B2_CODE python THEORY_CHECKOUT/scripts/research/theory_lowdose_run.py <wf.research.b2.run arguments> \
        --arm M05

It adds two arms to B's frozen arm table, M05 and M10: the seed's own S and P datasets mixed trajectory by trajectory
with 5% and 10% from P, by B's own mixing code (wf.research.house.data.episodes_for_seed, policy "mix"; the picking
stream [seed, 4, generator] is B's, so M05 is a subset-swap of M10 and of B's M25). Nothing else in B2's trainer, scorer
or probe set changes; the run is then wf.research.b2.run.main with the given arguments.
"""
from __future__ import annotations

import sys

LOW_DOSE = {"M05": 0.05, "M10": 0.10}


def register(D, R) -> None:
    """Add the low-dose arms to B's data module (D) and to B2's arm list (R), leaving every existing arm unchanged."""
    for arm, lam in LOW_DOSE.items():
        key = f"mix{int(round(lam * 100)):02d}"
        D.ARMS[arm] = ("mix", 0.2, key)
        D.MIX_LAMBDA[key] = lam
    if not set(LOW_DOSE) <= set(R.ARMS):
        R.ARMS = tuple(R.ARMS) + tuple(a for a in LOW_DOSE if a not in R.ARMS)


def main(argv=None) -> None:
    from wf.research.b2 import arms as R
    from wf.research.b2 import run as B2R
    from wf.research.house import data as D
    register(D, R)
    B2R.R.ARMS = R.ARMS            # the run module validates --arm against this tuple at parse time
    B2R.main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    main()
