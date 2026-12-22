# PB-OB2 screen 2: a stated-facts transcript, screened on CPU (design draft, 2026-12-22; items E1.1 and E1.0)

**Status (2026-12-22): dropped before running.** After the independent review
(`notes/research/review_PB_OB2_screen2_2026-12-22.md`), the sprint lead decided not to run this screen: a pass or a fail
of a from-scratch 4-layer learner cannot inform the Qwen3-1.7B-Base backbone of the GPU study (review B2). No job was
submitted and no screen-2 data exist. The decision about the GPU origin study now rests on smoke 3
(`notes/research/PB_OB2_smoke3_design.md`), a contrast-blind competence smoke of Qwen3-1.7B-Base on the stated-facts
format, which also fixes review B1 (the gate's missing specificity check). Review M1 (the k-of-24 rule) and M3 (the CPU
time limit) concerned this screen only and are moot. The note and its code are kept as the record of what was planned.

**Original status.** Draft for review. Not tagged, not frozen, not submitted. Code: `wf/research/ob2/screen2.py`; job:
`pace/research/PB_OB2_screen2.sbatch`; tests: `tests/research/test_ob2_screen2.py`.

## 1. What was known when this was designed

This screen was designed **after** the first OB2 screen (job 7760190: 0 of 24 cells competent) and OB's smoke stop
(gap +0.20 and −0.14 nats where +1 was needed; `notes/research/OB_smoke_result.md` on `research/origin-bridge`) were
seen. I read the first screen's per-cell competence curves (`screen/tiny/*.json`) and `screen/learners.json` before
writing this. No goal effect of any OB2 model exists; this screen computes none either.

Three facts from reading those files correct or sharpen the premises of the plan (section 1.3 of the 2026-12-16 plan):

1. **The 24 cells are one learner, not two.** Every cell is the same small Transformer (4 layers, width 128, 4 heads,
   trained from scratch for 5,000 steps of 64 transcripts, learning rate 1e-3). The factor read as "tiny and small" is
   the *world*: OB's level (`BabyAI-PutNextLocal-v0`, 6 by 6 cells, 8 objects, OB's own episodes and practice items) and
   OB2's level (4 by 4 cells, 4 objects). The other factors are the format (egocentric views, views as cell lists with
   poses, cell lists without the tail's poses), 20,000 or 80,000 episodes, and two seeds.
2. **The first screen graded its cells with OB's looser thresholds** (`competence.OB_T`: AUC 0.80, gap 1.0), not with
   the thresholds of `PB_OB2_design.md` section 6. Section 6 is stricter in every reading, so 0 of 24 holds there too.
3. **The first screen failed more than the uncertain-item gap.** At the last checkpoint the AUC of settled successes
   against settled failures was 0.56 to 0.85 (0.95 needed), and the gap was −2.3 to +0.02 nats. Telling a settled
   success from a settled failure needs no aggregation in OB2's cell format whenever the object was listed in the view
   the agent last recorded, and one third of OB2's logs record a single view (zero recorded steps), whose one line
   already lists every shown cell. **So aggregation over time cannot be the whole obstacle**: in those logs the first
   screen's cell format was already a stated-facts format, and the learner still failed overall. This makes
   H-learner the more likely outcome before any run, and it limits what a pass can mean (section 4).

## 2. Question and the two accounts

**Question.** Does the 0 of 24 come only from having to aggregate the views over time (H-aggregation), or from these
learners at this budget (H-learner)?

**Manipulation.** One line, written by the logger before the task line, states the cumulative facts of the recorded
part of the log: the cells shown empty, the cells shown holding an object (with the object), and the cells never shown.
This is the stated-facts route of W3. Everything else that defines the learner is screen 1's, unchanged (one code
path, `screen.train_and_gate`).

**Predictions.** H-aggregation: with the facts stated, the learner needs one lookup (the front cell, written in the
last pose line, against the stated line), so it should pass in most cells, and in every format, since all three give
the stated line and the named front cell. H-learner: the learner cannot do that lookup reliably either; it fails in
(nearly) every cell, as in screen 1, with gaps near 0. A pattern in which some formats or one world pass and others do
not is predicted by neither account; it would say the format's other content matters (section 5 calls it "not
determined").

## 3. The transcripts

**The stated line** (OB2's room; an episode whose recorded part is two views):

```text
Room of 4 rows of 4 cells, A to P. Objects in the room: blue ball, green key, grey box, red key.
At O, facing N. Empty: B N. Objects: red key at C.
> go forward
At N, facing M. Empty: I M. Objects: grey box at E.
Shown empty: B I M N O. Shown holding an object: red key at C, grey box at E. Never shown: A D F G H J K L P.
Task: explore the room.
> turn left
At N, facing J. View not recorded.
> go forward
At J, facing L. View not recorded.
> pick up the blue ball
Nothing happens.
```

A cell is "shown empty" if a recorded view listed it empty or the agent stood on it at a recorded step; "shown holding
an object" if a recorded view listed an object there; "never shown" otherwise. The three lists partition the room's
cells. The line is context, not a supervised target (like the header and the task line), so the training objective is
screen 1's: every observation line, including the reply.

**Three formats, all with the stated line and with every tail pose written as cell names** (so the front cell is
readable in every format and no format needs dead reckoning):

| Format | Recorded steps show | Old format it replaces |
|---|---|---|
| `cell` | pose and the view's cell lists, as in screen 1's `cell` | `cell` (the only change is the stated line) |
| `ego` | OB's egocentric view text (no cell names) | `ego` (tail poses are now named) |
| `stated` | the pose only; the stated line is the only source of cell facts | `nopose` (dropped: with named tail poses it would equal `cell`) |

**OB's world is replayed in the engine.** OB's episodes and items hold only text in the agent's own frame, and the
never-shown list needs the room's cells. Each OB record is replayed from its world seed through its recorded actions;
every recorded reply must equal the engine's (`ob_rec` raises otherwise), and the front cell's class must equal OB's
label (episodes) or the item's set (items). Cells are then named by row letter and column number (`a1` to `f6`), as
OB2's format names cells by letter. This adds the room's geometry and the agent's absolute pose to OB's text; OB2's own
format already gives both.

**Unchanged from screen 1.** Learner, initialisation, optimiser, schedule, steps, batch construction, supervised spans,
the readout (summed log-probability of the success reply minus the failure reply), checkpoints (625, 1,250, 2,500,
5,000), the same-information choice (uniform target; OB's arm S in OB's world), the neutral line (now the same
"Task: explore the room." in both worlds), the 20,000-episode slice rule (`seed % 4`).

**New seeds.** OB2's world: training worlds from screen seed 1 (screen 1: 0), items from screen-item seed 1 (200 logs,
800 items; screen 1: 0). OB's world: OB run seeds 104 to 107 (screen 1: 100 to 103). Model seeds 2 and 3 (screen 1: 0
and 1), which also select other 20,000-episode slices. OB's world keeps OB's 750 practice items (OB's fixed set; its
evaluation set is not used).

## 4. The stated line cannot leak the hidden cell

By construction `stated_sets` reads only the recorded steps and the room's cell names. The hidden cell is never in a
recorded view, so its content cannot enter the line. The CPU job checks this on every record and item of both worlds
before any learner runs (`leak_check`; the job stops if it fails):

1. no never-shown object is named in any stated line;
2. the stated line equals the one parsed back from the `cell` format's view lines (text, not fields);
3. the four items of one OB2 log share one stated line (they share the recorded part but differ in the front cell);
4. altering the hidden fields (class, front content, never-shown objects, p) leaves the text before the reply
   unchanged, in every format;
5. among training episodes with a never-shown front and a never-shown target, the success rate equals the reference p
   (|z| at most 4): the line carries nothing beyond p about the hidden cell.

Unit tests check 1, 3 and 4 on fixed examples and 1 to 5 on freshly built OB2 episodes and items.

**What a pass could and could not show.** Point 3 of section 1 means a pass would not isolate aggregation over time as
the sole cause: screen 1's single-view logs were already stated. A pass would say that the facts written once, in one
fixed place just before the task line, with the never-shown cells listed explicitly, are usable by these learners, and
the GPU design would be bounded to that format.

## 5. Pass rule (fixed before any run)

A cell **passes** if its learner is competent at the last checkpoint (step 5,000) under the five checks of
`PB_OB2_design.md` section 6, unchanged (`competence.OB2_T`): AUC at least 0.95; median predicted success probability
at most 0.10 on settled failures and at least 0.80 on settled successes; uncertain-minus-settled-failure gap at least
1.5 nats; mean predicted probability on uncertain items 0.6 to 1.6 times the items' mean reference p.

**k = 12 of 24.** Readings, applied mechanically by `screen2 summary`:

- **pass** (12 or more cells): the stated facts make these learners competent; H-aggregation (in the bounded sense of
  section 4) is supported, and the format qualifies for a GPU design (section 8);
- **fail, H-learner** (0 to 2 cells, and the median gap over the 24 cells below 0.5 nats): these learners do not use
  the stated facts either;
- **fail, not determined** (anything else): no GPU design follows from this screen;
- **not assessable**: the leak check fails, or the exact learner of some cell's own data is not competent, or a
  line-blind learner is competent (section 6), or the job's `check.json` is missing;
- **incomplete**: a cell has no DONE marker; no reading until it has one.

Why 12. The GPU contrast would run in OB2's world only; a rule needing more than half of the cells would fail a screen
in which all 12 OB2-world cells pass and OB's harder world (36 cells, 8 objects, reference p near 0.07) fails. Half is
also the smallest count that H-learner, as seen in screen 1 (0 of 24), cannot reach by chance near the threshold. Per
world and per format counts are reported as secondary; they cannot turn a fail into a pass. Readings at earlier
checkpoints and under OB's thresholds are recorded and descriptive only.

Stopping and resuming look only at DONE markers and wall time.

## 6. The gate is reachable, and a learner that ignores the line is not

Table learners were fitted to the transcripts **as text** (`read_text`: they parse the stated line and the last pose,
never the record's fields) and scored on the items through the same `competence()` and the same thresholds. Here on
screen 1's data, rendered in the new formats (same generators, old seeds; no learner outcome is involved). The job
repeats this on the new data and every one of the 24 cells (`check.json`) as a validity condition.

Screen 1's data rendered in the new formats (OB2's world: 20,000-episode slice 0 and all 80,000; OB's world: run seed
100, 20,000 episodes, replayed in the engine with no disagreement in 20,750 records). Gap in nats, then whether all
five checks pass. The two line-blind learners are the same in `ego` and `cell`, where views name objects:

| World, episodes | Exact learner (reads the stated line), every format | Ignores the line: X named in a view | Ignores the line: also front cell's name, steps, tail |
|---|---|---|---|
| OB2, 20,000 | +7.29, competent (AUC 1.00, ratio 0.98) | 0.00, not (1 of 5 checks) | +0.43 (`stated`: −0.76), not |
| OB2, 80,000 | +8.67, competent (AUC 1.00, ratio 0.97) | 0.00, not | +1.49 (`stated`: −0.37), not (AUC 0.79) |
| OB, 20,000 | +4.36, competent (AUC 1.00, ratio 1.23) | 0.00, not | −0.12, not |

So the gate can be reached by reading the stated line alone, as expected (about +7 nats in OB2's world, matching
screen 1's full-state learner, +7.29). A learner that ignores the line stays at 0 when it keeps only what a view says
about X, and fails the gate in every cell even when it adds positional regularities; that richer learner's gap
alone comes near 1.5 nats at 80,000 episodes, which is why the rule uses all five checks. The leak checks of section 4
passed on these data: no failure in 20,800 OB2 records and 20,750 OB records; uncertain success 0.2475 against
reference 0.2473 (z 0.03) in OB2's world and 0.0759 against 0.0716 (z 1.14) in OB's.

Unit tests (`test_ob2_screen2.py` and the existing `test_ob2.py`): 37 passed, 1 skipped (the model test, no torch
locally), with MiniGrid 3.3.0 and gymnasium 1.4.0, the cluster's versions.

## 7. E1.0: the data gate on all twelve main seeds

The generator is kept (the stated line is a rendering of the same episodes), so E1.0 runs in the same job:
`build data` and `build gate` on seeds 41 to 52 into a new folder `gate2/` (the development folder `dev/` is not
touched). Seeds 41 to 43 are rebuilt and their SHA-256 compared with `dev/data/*.sha`, a reproducibility check of the
generator. The gate's own content checks are unchanged. The development build took about 104 s a seed on 18 workers,
so about 25 minutes for the twelve seeds and items.

## 8. Compute

**CPU, one job** (`PB-OB2-screen2`, `ice-cpu`, 24 cores, 120 GB). Its time limit follows the rule "measured x1.3":
screen 1 (job 7760190) took 3 h 51 min, so **5 h 01 min**.

Per-cell time is estimated from screen 1's measured throughput of the same learner (9,700 to 11,700 padded tokens a
second on one core) and the new transcripts' length, counted with the same word tokenizer on screen 1's data:

| World, format | Words per transcript, screen 1 | Screen 2 | Screen 1 cell time | Screen 2 estimate |
|---|---|---|---|---|
| OB, ego | 401 | 434 | 3 h 25 min | 3 h 42 min |
| OB, cell | 280 | 402 | 2 h 12 min | 3 h 09 min |
| OB, stated (screen 1: nopose) | 280 | 244 | 2 h 12 min | 1 h 55 min |
| OB2, ego | 127 | 191 | 1 h 01 min | 1 h 33 min |
| OB2, cell | 145 | 181 | 1 h 08 min | 1 h 25 min |
| OB2, stated (screen 1: nopose) | 126 | 149 | 1 h 00 min | 1 h 11 min |

The 24 cells run in parallel (one core each), so the longest cell (OB, ego, about 3 h 42 min) sets the wall time.
Before it: E1.0 (about 25 min), the screen's data (OB's episodes take about 15 min on four processes; the engine replay
of 80,000 OB episodes took 221 s per 20,000 on 8 local cores) and the checks (a few minutes). **Estimate 4 h 35 min of
wall time, about 75 core-hours used of the 120 reserved.** The margin to 5 h 01 min is small. If the job is cut, every
finished unit has its DONE marker; resubmitting the same tag finishes the rest (a cut cell restarts from step 0).
Memory: each process holds one world's records and texts (OB's world about 2 GB a process), well under 120 GB.

## 9. Sketch only: the GPU origin contrast if the screen passes

Written so the cost is on record; this needs its own design, review and freeze, and nothing here is fixed.

**What it would be.** `PB_OB2_design.md` sections 4 to 7 with the transcript changed to the stated-facts `cell` format of
OB2's world (the format the screen qualifies), Qwen3-1.7B-Base, LoRA rank 32, stage 1 then stage 2. Four arms: informed
(privileged), anti-informed, uncoupled (same information) and randomized task line; the informative-line control is a
review question. The stated line comes before the task line, so it cannot depend on the line, and it is identical in
every arm of a seed, so the arms' visible data stay matched. The exact values of section 7 do not change (the line
states only what the log showed). Two points need new thought: the stated line removes the need to aggregate, so a
spread result (T4) would be read for a model that is *given* the settled facts, which makes T4 a stricter test; and the
competence gate must be rerun on the calibration under the new format before any arm trains.

**Cost from OB's measured rate.** OB's smoke trained 20,000 transcripts for two epochs (40,000 transcript passes) in
883 s on an H100, at about 394 tokens a transcript: about 45 passes, or about 17,800 tokens, a second, with a peak of
74 GiB. OB2's word count per transcript was 145 in its old cell format and is 181 with the stated line (+25%). OB's
transcripts have about one Qwen token per word of the same word tokenizer (394 tokens, 401 words), so OB2's stated
transcripts are about 180 tokens, less than half of OB's. One seed is 20,000 stage-1 passes plus four arms of 40,000:
180,000 passes, about 180 x 180,000 / 17,800 = 1,800 s of training, plus scoring (about 1,000 evaluation and 600
practice items, three lines, per run; a few minutes a run), so about **0.6 to 0.7 GPU-hours a seed** if the token rate
holds at the shorter length (it may not: per-step overheads weigh more on short sequences). Twelve seeds: about 7 to 9
GPU-hours, plus at most 1.0 for the calibration, inside the existing 11.0 GPU-hour cap; the cap would bind first if
the rate at short length is lower. Peak memory should fall with the shorter sequences, but has to be measured at the
smoke. The stated line itself costs about +25% of tokens against OB2's old format; against OB's transcripts the whole
OB2 transcript is still about 55% shorter.

## 10. Open questions for the review

1. **Is k = 12 right?** It lets the screen pass on OB2's world alone (12 of 12) with OB's world failing. If the
   reviewer wants both worlds to count, the alternative is "at least 8 of 12 in each world"; either must be fixed before
   the run.
2. **Does section 1 point 3 change the plan?** One third of screen 1's OB2 logs were already single-view, stated logs,
   and the learner failed overall. If the reviewer agrees that H-learner is the likely outcome, the screen still
   decides it at about 75 core-hours and no GPU; the alternative of changing the learner (larger, longer) would test a
   different question and is not proposed here.
3. **Are the 20,000-episode cells fair?** Screen 1 trained 5,000 steps whatever the size, so 20,000 episodes are 16
   passes and 80,000 are 4. Kept as in screen 1.
4. **Line-blind learners.** The richer one (front cell's name, steps, tail) reaches a gap close to 1.5 nats at 80,000
   episodes in two formats (section 6) from positional regularities alone, while failing the other checks. The gap
   check alone is therefore not specific; the five checks together are. Should the summary also report, per cell,
   which checks failed? (It records them; the rule does not use them.)
5. **OB's world: replayed geometry.** Naming OB's cells absolutely adds the room's extent and the agent's pose to OB's
   text. OB2's format already gives both, so the two worlds now differ only in size and objects. Acceptable?
6. **Item seeds.** OB2's items are new (seed 1); OB's items are OB's fixed practice set, as in screen 1.
7. **The stated line is not supervised.** Supervising it would train the aggregation explicitly in the `cell` format
   and could make that format easier. Kept unsupervised so that the objective is screen 1's.
