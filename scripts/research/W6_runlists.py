"""Write W6's run lists (W6 design, sections 6.1-6.2).

    python scripts/research/W6_runlists.py pace/research

Lines are ordered seed by seed, so a job that runs out of time leaves complete seed pairs.
  W6_s1.txt    the screen: P, PR, S, rand x LR1, LR9 x seeds 0-39, symbolic reference, 20,000 trajectories
               (final weights saved for P and PR)
  W6_s2a.txt   expansion, LR1: data volume 5,000 and 80,000 (P, PR); capacity xs and s (P, PR); P5
  W6_s2b.txt   expansion, LR1: capacity l (P, PR); word rendering (P, PR)
"""
import sys
from pathlib import Path

SEEDS = range(40)


def main(out: Path):
    s1, a, b = [], [], []
    for s in SEEDS:
        for gen in ("LR1", "LR9"):
            for arm in ("P", "PR", "S", "rand"):
                save = " save" if arm in ("P", "PR") else ""
                s1.append(f"s1 {gen} {arm} {s} sym ref 20000{save}")
        for n in (5000, 80000):
            for arm in ("P", "PR"):
                a.append(f"s2 LR1 {arm} {s} sym ref {n}")
        for cfg in ("xs", "s"):
            for arm in ("P", "PR"):
                a.append(f"s2 LR1 {arm} {s} sym {cfg} 20000")
        a.append(f"s2 LR1 P5 {s} sym ref 20000")
        for arm in ("P", "PR"):
            b.append(f"s2 LR1 {arm} {s} word ref 20000")
        for arm in ("P", "PR"):
            b.append(f"s2 LR1 {arm} {s} sym l 20000")
    for name, lines in (("W6_s1.txt", s1), ("W6_s2a.txt", a), ("W6_s2b.txt", b)):
        (out / name).write_text("# STAGE GEN ARM SEED RENDERING CONFIG N_TRAIN [save]\n" + "\n".join(lines) + "\n")
        print(name, len(lines), "runs")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
