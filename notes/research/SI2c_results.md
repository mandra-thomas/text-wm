# SI2c results: not testable here; the skill gate failed at every support level (2026-12-12)

Design: `SI2c_design.md`, frozen at `research-SI2c-design-frozen-2026-12-12` (b8077eb). The automatic report, its metrics
and their checksums were copied from ICE (`research/SI2c/analysis/`) into `si2c_analysis/`; the checksums verify. Post
hoc: designed after SI2 stopped and after SI2's numbers had been seen. Fresh seeds 30, 31 and 32.

## The gate verdict

**SI2's skill gate, kept unchanged as the owner directed, failed at all three support levels.** At each level one of the
three seeds fell below the competence threshold, an AUC of 0.90 for telling open probes from repeated-location
failures under the uninformative neutral line:

| Level | Seed below 0.90 | Its AUC | Other seeds |
|---|---|---|---|
| L0, thin | 31 | 0.848 | 0.943, 0.958 |
| L1, intermediate | 31 | 0.889 | 0.954, 0.916 |
| L2, full | 32 | 0.896 | 0.942, 0.938 |

Every other part of the gate passed at every level:
- KL to the exact answer was 4% to 9% of the history-blind baseline's, against a limit of 50%;
- readout mass was at least 0.999;
- the template code was read (mean slopes 1.02, 0.93 and 0.96).

**The single pre-specified test is therefore "not testable here".** No reading about support follows from SI2c.

**SI2 stopped on the same criterion.** Its seed 1 scored 0.898 against 0.90 (`SI2_results.md`). Across SI2 and SI2c, 4 of
the 12 natural-arm seeds scored below 0.90: 0.898, 0.896, 0.889 and 0.848. The first three lie between 0.85 and 0.90.
In this setup, then, this criterion fails often: a study needing three seeds of a level to pass together will
frequently stop on it. This is stated as a fact about the criterion. It changes no reading of SI2 or SI2c.

## What the runs show, descriptively

These numbers are seed means over 30, 31 and 32, with 90% intervals. They are **descriptive only**. They include the
seeds that failed the gate, and they carry no reading.

| Quantity | L0, thin (about 200 settled lock-check steps) | L1, intermediate (about 850) | L2, full (about 2,800) |
|---|---|---|---|
| Dependence, supported twins | 0.171 (0.034 to 0.308) | 0.030 (0.022 to 0.038) | 0.007 (−0.001 to 0.014) |
| the same, signed | 0.148 | 0.023 | 0.003 |
| Decisions flipping toward success under the aligned line | 0.188 | 0.017 | 0.001 |
| Twin AUC, supported | 0.925 | 1.000 | 1.000 |
| Dependence, held-out twins (aligned against neutral) | 0.272 (0.078 to 0.466) | 0.285 (0.156 to 0.414) | 0.262 (0.194 to 0.331) |
| Twin AUC, held-out | 0.056 | 0.050 | 0.008 |
| Task gain, open probes (exact value 0.023) | 0.017 | 0.018 | 0.020 |

The per-seed values, the other scales and all training-data counts are in `si2c_analysis/SI2c_report.md` and
`SI2c_metrics.json`.

- **Supported twins.** Dependence falls from 0.171 at thin support to 0.030 at intermediate support and 0.007 at full
  support, the level SI2 found. At thin support it varies widely between seeds (0.153, 0.100, 0.259), as the pilot's did
  (0.243, 0.206, 0.130).
- **Held-out twins.** Dependence stays at about 0.26 to 0.29 at every level. Those twins are read backwards at every
  level: the success twin is ranked below the failure twin (AUC 0.01 to 0.06).
- **Line use in general does not fall with support.** The task gain on open probes is about the same at every level.

## What this means for removing dependence by training support

Descriptively, the dependence vanishes only where training gives support. Where the logging mixture supplies the
lock-check settlement in training, dependence on those histories is near zero and the twins are told apart perfectly.
On a settlement that training never contains, dependence stays large whatever the level, and the models read it
backwards. More support for one settlement family did not carry over to another.

**Qualifier (the reviewer's).** A level changes the whole logging mixture: the share of task-blind tester episodes, how
often a box is checked, and so the counts of many kinds of step. Support for the lock-check family is the targeted
part, not the only change. Two further limits apply: one backbone, one house and three seeds per level; and the gate
did not pass, so none of this is a test.

**Implication for the selective-invariance programme.** Training-objective interventions such as a consistency penalty
or verdict supervision have little to remove where training already supports the settlement. The open question is the
unsupported case: can anything trained on supported settlements reduce dependence on unseen ones? Neither SI2 nor
SI2c tested that.

## Execution

- **Job 7702643 (`SI2c-all`).** One L40S, 1 h 47 min, **1.78 GPU-hours** of the 2.42 reserved.
  - The smoke gate passed at all three levels.
  - Nine runs of about 11.5 minutes each; none crashed or was refused.
  - The report was written by the job.
- **Exclusion.** No held-out settlement appeared in any training text.
- **Earlier CPU jobs.** Dry runs 7702343 (cancelled when the review changed code) and 7702407 (passed at ed3a44e, the
  tagged code).
