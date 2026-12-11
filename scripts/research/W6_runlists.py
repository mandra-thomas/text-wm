"""Write W6's run lists (W6 design, sections 3 and 6).

    python scripts/research/W6_runlists.py pace/research

Lines are ordered seed by seed, so a job that runs out of time leaves complete seed pairs. Stage names: pre (goal-free
pretraining), ft (training from that start), scr (training from random weights).
  W6_pre_s1.txt  screen: one pretraining run per seed, symbolic rendering, reference configuration
  W6_s1.txt      screen: training on P, PR, S and rand at LR1 and LR9 from the pretrained start (final weights kept
                 for P and PR); P and PR from random weights
  W6_pre_s2.txt  expansion: pretraining for the small configuration and for the factored rendering
  W6_s2.txt      expansion, LR1: data volume 5,000 and 80,000, more exploration (P5), small configuration, factored
                 rendering
"""
import sys
from pathlib import Path

SEEDS = range(60)
N = 20000
NPRE = 80000


def main(out: Path):
    pre1, s1, pre2, s2 = [], [], [], []
    for s in SEEDS:
        pre1.append(f"pre LR1 hist {s} sym ref {NPRE}")
        for gen in ("LR1", "LR9"):
            for arm in ("P", "PR"):
                s1.append(f"ft {gen} {arm} {s} sym ref {N} save")
        for gen in ("LR1", "LR9"):
            for arm in ("P", "PR"):
                s1.append(f"scr {gen} {arm} {s} sym ref {N}")
        for gen in ("LR1", "LR9"):
            for arm in ("S", "rand"):
                s1.append(f"ft {gen} {arm} {s} sym ref {N}")
        pre2.append(f"pre LR1 hist {s} sym s {NPRE}")
        pre2.append(f"pre LR1 hist {s} fac ref {NPRE}")
        for n in (5000, 80000):
            for arm in ("P", "PR"):
                s2.append(f"ft LR1 {arm} {s} sym ref {n}")
        s2.append(f"ft LR1 P5 {s} sym ref {N}")
        for arm in ("P", "PR"):
            s2.append(f"ft LR1 {arm} {s} sym s {N}")
        for arm in ("P", "PR"):
            s2.append(f"ft LR1 {arm} {s} fac ref {N}")
    for name, lines in (("W6_pre_s1.txt", pre1), ("W6_s1.txt", s1), ("W6_pre_s2.txt", pre2), ("W6_s2.txt", s2)):
        (out / name).write_text("# STAGE GEN ARM SEED RENDERING CONFIG N_TRAIN [save]\n" + "\n".join(lines) + "\n")
        print(name, len(lines), "runs")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
