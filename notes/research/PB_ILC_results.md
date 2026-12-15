# Does the count-based learner's error grow over rounds, and why did two predictions of the reduced theory fail?

## 1. Follow-up F1, read by its frozen rules

**Order of events.** This section was written and committed before anything in the later sections was designed. F1 is
the post hoc follow-up fixed in `W9v2_design.md`, section 13, at tag `research-W9v2-followup-2026-12-15-F1` (43d0c2c).
Job 7754375 finished on 2026-12-14 (160 runs, 61 s on 24 cores) and its output had not been read. The files in
`PB_ILC_analysis/F1/` are byte copies of the job's analysis folder; its `SHA256SUMS` verifies. The tables below are
printed by `scripts/research/PB_ILC/f1_tables.py` from those files only (`PB_ILC_analysis/F1_tables.txt`).

### 1.1 What F1 ran

The loop: an agent that sees only what it has observed plans with a learned success predictor, collects 1,000 episodes
in the six-box house, and the predictor is refitted by counting how often each take succeeded. Histories with the same
summary (boxes looked into, where objects were seen, failed takes, checks, carried objects) are counted together. Ten
rounds. The error is the mean log-odds error at 40 fixed situations in which the goal object has been seen in a box and
has not been tried there.

- **Part a** repeats the four families with the soft planner (it spreads its choices over the takes in proportion to
  how promising they look) with eight seeds each: exploration 0 or 0.2, trained on the latest round only or on all
  rounds, started from the exact predictor or from one shifted 3 nats pessimistic. Seeds 0 and 1 repeat the frozen
  grid's runs, so part a extends the grid and is not independent of it.
- **Part b** repeats the fixed-prior block with the prior weakened from 20 to 5 pseudo-counts, at 1,000 and 5,000
  episodes per round.

### 1.2 Part a: labels

A row is settled if its eight-seed label is not "mixed". All eight rows are settled by this rule.

| Exploration, data, start | Grid label (2 seeds) | F1 label (8 seeds) | Seeds behind the label |
|---|---|---|---|
| none, latest round, −3 | mixed | correction | 6 correction, 2 preservation |
| none, latest round, exact | accurate | accurate | 7 accurate, 1 preservation |
| none, all rounds, −3 | preservation | preservation | 7 preservation, 1 correction |
| none, all rounds, exact | mixed | drift | seeds end far apart |
| 0.2, latest round, −3 | mixed | preservation | 6 preservation, 2 correction |
| 0.2, latest round, exact | mixed | accurate | 7 accurate, 1 preservation |
| 0.2, all rounds, −3 | correction | drift | seeds end far apart |
| 0.2, all rounds, exact | preservation | drift | seeds end far apart |

No row and no single run is labelled amplification on this measure. "Drift" here means that replicate runs, which
differ only in their random draws, end further apart than the noise of a frozen policy explains.

### 1.3 Part a: the growth reading

For each seed the quantity is the size of the mean error over the last four rounds minus its size after one round. The
frozen reading is taken for the exact-start rows: growth if the two-sided 90% t interval over eight seeds lies above 0.

| Exploration, data | Mean change, nats | 90% interval | Seeds that grew | Frozen reading |
|---|---|---|---|---|
| none, latest round | +0.48 | +0.08 to +0.89 | 6 of 8 | growth |
| none, all rounds | +0.31 | −0.02 to +0.63 | 5 of 8 | not determined |
| 0.2, latest round | +0.15 | −0.22 to +0.52 | 4 of 8 | not determined |
| 0.2, all rounds | +0.26 | +0.07 to +0.44 | 6 of 8 | growth |

So growth is read in two of the four families and is not determined in the other two. The additional requirement for
"amplification" (the change exceeds the classifier's threshold, 1.42 to 1.84 nats here, in most seeds) is met by 0 of 8
seeds in every family. What F1 supports is therefore: a small average increase of the error's size in two families,
far below what the classifier calls amplification. The four intervals are separate 90% intervals with no correction for
reading four of them, and seeds 0 and 1 had already been seen to grow in three of the four families before F1 was designed.

For the pessimistic starts the script prints the same interval (the frozen reading covers only the exact starts):
the error shrinks in three families (−0.93, −0.43 and −0.51 nats, intervals below 0) and the interval touches 0 in the
fourth (0.2, all rounds: −0.45, −0.94 to +0.03).

### 1.4 Part b: the weaker prior

The frozen rule says the prior dominates a planner, retention and size if every run from the two upper starts (0 and
+1.5) ends within 0.5 nats of the prior's −3.

| Planner, data | Late error at 1,000 episodes | Late error at 5,000 episodes |
|---|---|---|
| soft, latest round | −2.95 to −2.93, dominated | −2.81 to −2.71, dominated |
| soft, all rounds | −2.70 to −2.58, dominated | −2.34 to −2.14, not dominated |
| threshold, latest round | −3.00 to −2.99, dominated | −2.94 to −2.93, dominated |
| threshold, all rounds | −2.93 to −2.91, dominated | −2.89 to −2.88, dominated |

The bistability prediction concerns the threshold planner trained on the latest round. Its prior dominates at both
sizes, so by the frozen rule bistability is **not testable** here, as in the original block. No configuration is
labelled bistable. In the one family that is not dominated (soft planner, all rounds, 5,000 episodes) the rule's wording
"the upper basin is reached" applies only in the formal sense that the error left the 0.5-nat band: the late errors are
still about −2.2 nats, every start ends in the same group, and no bistability was predicted or found there. Predictions
per start matched in 26 of 32 rows of part b and 3 of 8 rows of part a.

### 1.5 What F1 leaves open

Whether the error's average size grows in general (two families of four undetermined), what makes it grow, and whether
two basins exist anywhere in the house. F1 contains no arm that separates causes of growth.
