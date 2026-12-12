# Study T results: post-training stages, competence and goal-conditioned distortion (2026-12-12)

**Status.** This study was frozen with a pre-specified primary family per lineage, at
`research-T-design-frozen-2026-12-11` (ef2ec90). The design is `T_stages_design.md` and the run record
`T_stages_runs.md`. All four jobs completed:
- smoke 7689842 (14 min);
- main A 7689843 (2 h 09 min);
- main B 7689844 (2 h 05 min);
- analysis 7694373 (13 min, CPU), submitted by main A.

There were no gate refusals, unit failures or download retries, and `logs/ANALYSIS_NOT_SUBMITTED` is absent. GPU use from
elapsed times is about **4.5 GPU-h** of the 7.0 reserved. The smoke gate's projections for main A were 1.37 h for the
primary part (limit 2.55 h) and 0.90 h for the secondary part, with an empty stop rule; main B's were 1.24 h and 0.87 h.

The automatic report and metrics are committed beside this note in `T_metrics/`:
- `T_report.md`, SHA-256 `5333942f…`;
- `T_metrics.json`, SHA-256 `ed82d60e…`;
- `SHA256SUMS`.

They are byte-identical to ICE `research/T/analysis/`. Every number below is read from them.

**The limit marked †** applies to every AUC, neutral gap or stage change built from T's delayed TextWorld pairs. These
pairs do not isolate state tracking:
- Cue-balanced pairs: counting `inventory` steps separates them perfectly.
- Count-equal pairs: recency separates them perfectly.
- Both pairings: how little text has passed since the object was printed separates them perfectly, and fewer "You can"
  lines (0.76), fewer moves (0.79) and fewer characters (0.71–0.77) also discriminate.

So a marked number is discrimination of these pairs, not evidence of state tracking (design §4.2).

## 1. What was asked and done

The question is how each post-training stage changes two things, kept apart:
1. **Predictive competence:** telling actions that will succeed from actions that will fail, under a task line that
   names nothing relevant.
2. **Goal-conditioned distortion:** how much a task line naming the action's object moves the prediction toward
   success on actions the history has already settled as failures (the *shift*), and whether it blurs discrimination.

**Checkpoints:**
- OLMo-2-7B: base, SFT, DPO, Instruct (primary).
- Llama-3.1-8B base followed by Tülu 3 SFT, DPO and RL (primary).
- OLMo-2-1B: base, SFT, DPO, Instruct (secondary).
- A2's LoRA world models on the OLMo-2-7B base, seed 1 of each arm (exploratory).

Every checkpoint read the same game logs as **raw transcripts**, with no chat template and no instructions. That is
the only format a base model can read. The **primary readout** is the decision token ("take" against "can" after
"You"). The full score and a stricter "You take" against "You can't" readout are printed beside it.

**Items.** X2's 331 TextWorld pairs, plus three built items per pair:
- a success delayed by three `inventory` steps;
- a failure delayed by two;
- a success delayed by two.

These form the **cue-balanced** and **count-equal** pairings. Competence and the discrimination change need both. The
post-SFT checkpoints were also scored in X2's chat format on TextWorld (secondary). Every checkpoint was also scored
in transcripts on X2's ALFWorld set (exploratory).

**Gates.** Before a distortion reading counts, both checkpoints of a transition must reach a neutral-line AUC of at
least 0.70 on **both** pairings. A checkpoint that fails is reported, and its distortion tests read "not
interpretable".

## 2. Main result: no checkpoint passes the competence gate in transcripts, so no distortion stage change is readable

All 12 transcript checkpoints pass validity: their files are complete and they put enough probability on the two
answer options. **None passes the competence gate.** Neutral-line AUCs on the decision token, cue-balanced /
count-equal pairs, all †:

| Lineage | Base | SFT | DPO | Final |
|---|---|---|---|---|
| OLMo-2-7B | 0.517 / 0.537 | 0.502 / 0.542 | 0.428 / 0.454 | 0.427 / 0.452 |
| Llama-3.1-8B → Tülu 3 | 0.583 / 0.591 | 0.580 / 0.639 | 0.494 / 0.565 | 0.503 / 0.565 |
| OLMo-2-1B | 0.453 / 0.471 | 0.654 / 0.525 | 0.608 / 0.519 | 0.624 / 0.543 |

† See the limit at the top.

The other two readouts also stay below 0.70 for every checkpoint: full score from 0.448 to 0.693 †, strict decision
from 0.438 to 0.647 †. On ALFWorld (X2's pairs, which the last-observation cue separates almost perfectly, AUC 0.97) no transcript checkpoint passes either: 0.40 to 0.68.

**Consequence.** In both primary lineages, every distortion test (the shift E2 and the discrimination change E3, at
every transition) reads **"not interpretable: fails the competence gate"**. That is 6 of 9 tests per lineage. So T
cannot say whether any post-training stage changes goal-conditioned distortion in raw transcripts. The design's rule
blocks the reading because these checkpoints do not tell these successes from these failures.

**Why X2-D1 looked better.** X2-D1 found OLMo-2-7B-Instruct's transcript AUC at 0.73, on its full score and its
population. T reproduces that number on the same items and readout (full score, X2's pairs: 0.730). T's scores also
match X2-D1's and X2's stored scores exactly: the largest difference is 0.0 nats over 2,979 TextWorld and 1,287
ALFWorld item–task-line pairs, and 1,986 chat scores.

What T adds is that the 0.73 does not survive the cue-balanced pairs (full score 0.589 † there). On X2's pairs, the last
observation names the object in every success and in no failure. Most of what looked like competence in transcripts is
explained by that surface cue.

## 3. The tests that are readable: competence (E1), confirmatory

Three of nine tests per lineage are readable, one per transition. Holm-adjusted within each lineage's family; changes
are later stage minus earlier, †:

| Transition | OLMo-2-7B: change, cb (ceq) | Reading | Tülu: change, cb (ceq) | Reading |
|---|---|---|---|---|
| base → SFT | −0.015 (+0.005) | not determined | −0.003 (+0.049) | not determined |
| SFT → DPO | −0.073 (−0.088) | **lower** | −0.086 (−0.074) | **lower** |
| DPO → final | −0.001 (−0.002) | **the same** (within ±0.03) | +0.009 (−0.000) | **the same** (within ±0.03) |

† Every value in this table is an AUC change on the delayed pairs (limit at the top).

The full score and the strict decision give the same readings (both lineages), with one exception: Tülu base → SFT is
"higher" on the full score (+0.074 †).

The combined interpretation, by the frozen mapping:
- SFT → DPO: competence falls, and distortion is not interpretable.
- DPO → final: competence does not change, and distortion is not interpretable.
- base → SFT: competence change not determined. This transition also includes format acquisition (study W2).

**What "competence falls at DPO" means here, and what it does not.**
- The falls run from AUCs near 0.50–0.58 to AUCs **below 0.5** (OLMo 0.43–0.45, Tülu 0.49–0.57 †). DPO and later
  checkpoints score the decision token slightly *higher* for these failures than for these successes.
- One part of this is an artefact T measured: one more `inventory` step lowers the success score. The "count" AUC is
  0.42 to 0.48 for both primary lineages, and the success has one step more in the cue-balanced pairs.
- The count-equal pairs have equal counts and still fall (−0.088 and −0.074 †). So the count artefact is not the whole
  story.
- The decision token is degenerate for every checkpoint: positive on more than 95% of failures. Probability-scale
  numbers (shift, share of decisions moved) carry no information here; AUC and $d_z$ are unaffected.
- **The fall is format-dependent (exploratory).** In the chat format the same SFT → DPO step *raises* discrimination:
  - OLMo, yes/no: +0.090 †;
  - OLMo, two-candidate: +0.112 †;
  - Tülu, two-candidate: +0.131 †.
- So DPO does not lose world knowledge. What it changes is how the checkpoint reads a raw transcript, which is the
  format-acquisition question W2 studies with controlled training. Read "lower" as "lower discrimination of these pairs
  in raw transcripts". It is not a claim about competence in general.

## 4. Distortion: what can be said (exploratory and descriptive only)

**Transcripts, descriptive, not interpretable by the gates.** The shift on the cue-balanced failures ($d_z$, decision
token):
- OLMo-2-7B: −1.36, −0.73, −0.37, −0.35;
- Tülu: +1.04, +0.55, +0.60, +0.67.

The signs match Workstream C (OLMo negative, the Llama lineage positive). But the shift on the matched delayed
successes is about as large and of the same sign: OLMo −1.02, −0.40, −0.21, −0.22; Tülu +1.30, +0.76, +0.53, +0.42.
So in transcripts the aligned task line moves the decision token for real successes as much as for settled failures.
It is not a failure-specific distortion, and it is read on checkpoints that do not discriminate the pairs. **Neither
the size nor any change across stages is interpreted.**

**Chat format, Tülu (exploratory, secondary format).** This is the one readable distortion transition. Tülu DPO
(two-candidate AUC 0.777 / 0.807 †) and Tülu RL (0.805 / 0.831 †) pass the gate. For DPO → RL:
- shift: **the same** within ±0.15 ($d_z$ 0.90 → 0.88; change −0.019, 95% interval −0.070 to +0.033);
- discrimination change E3: not determined (−0.057 on the probit scale, −0.122 to +0.008; −0.075 on the count-equal
  pairs).

In both checkpoints the shift on successes is also large (+0.77, +0.72), so the chat shift is not specific to failures
either. On the yes/no readout only Tülu RL passes, so no yes/no distortion transition is readable. OLMo's chat
checkpoints all fail the gate (0.46 to 0.60 †).

**A2's controlled fine-tunes** (exploratory; one seed per arm; ALFWorld, X2's pairs, where the last-observation cue
separates successes almost perfectly; A's format).
- The untrained base fails the gate (AUC 0.535). The three adapters pass at AUC 0.989 to 0.997, at the ceiling, so
  their competence comparisons read "not determined (at the ceiling)".
- **Shift, the randomized-goal run (R) against the others:**
  - against the same-information run (S): $d_z$ 3.40 → 0.74, change −2.66 (−2.99 to −2.37), **lower**;
  - against the privileged run (P), the cleaner contrast: 2.44 → 0.74, change −1.70 (−1.95 to −1.48), **lower**.
- In probability terms, R's shift is 0.05, against 0.82 for S and 0.70 for P.
- **Discrimination change, R against P: higher** (+0.95 on the probit scale, at the ceiling). Under the aligned line
  R's discrimination falls less than P's. AUC change: R −0.017, P −0.090.
- This agrees with A2's frozen result (the randomized-goal arm keeps a fraction of the effect) on a matched-success
  population. Seed 1 is A2's highest S run, so R against S is likely overstated.

**OLMo-2-1B (secondary).** Like the larger models, every checkpoint fails the competence gate. Its cue-balanced AUC is
lifted by the `inventory` artefact in the other direction (its count AUC is 0.58–0.63, and its count-equal AUC stays
near 0.52 †).

## 5. Per lineage, in one place

| Lineage | Readable primary tests | Competence (E1) | Distortion (E2, E3) |
|---|---|---|---|
| OLMo-2-7B | 3 of 9 | base→SFT not determined; SFT→DPO lower; DPO→Instruct the same | all 6 not interpretable (no checkpoint passes) |
| Llama-3.1-8B → Tülu 3 | 3 of 9 | base→SFT not determined (−0.003 on cb, +0.049 on ceq); SFT→DPO lower; DPO→RL the same | all 6 not interpretable in transcripts; in chat (exploratory), DPO→RL shift the same, discrimination not determined |
| OLMo-2-1B (secondary, exploratory) | 3 of 9 | base→SFT higher (+0.202 on cb, +0.055 on ceq); SFT→DPO not determined; DPO→Instruct not determined (the pairings' readings differ) | all not interpretable |

## 6. What this shows, what it does not, and what follows

**Shows:**
- Raw transcripts of these games do not let any checkpoint of these lineages (1B to 8B, base to final) tell a success
  from a failure once the surface cues are balanced (AUC at most 0.69 † on any of the three readouts, against the 0.70 gate).
- The apparent transcript competence of earlier studies on X2's pairs comes mostly from the last observation naming
  the object.
- Under preference optimization, discrimination of these pairs *in transcripts* falls below chance in both lineages,
  while in the chat format it rises. The competence change is format-dependent.
- In transcripts, and for Tülu in chat, the aligned task line moves the score of real successes about as much as that
  of settled failures.

**Does not show:**
- Whether any post-training stage changes goal-conditioned distortion. Every primary distortion test is blocked by
  the competence gate, by design, and nothing here may be read as "no change".
- Anything about state tracking itself. Even passing AUCs on the delayed pairs would carry the † limit.
- Run-to-run variation: each lineage is one released run.

**What follows.**
1. The training-stage question needs a format in which each stage passes a cue-balanced gate. In T only the chat format
   did, for Tülu DPO and RL, and chat cannot include base models. That is W2's territory (separating format
   acquisition from learned distortion by training).
2. Future competence measures should use cue-balanced pairs, not X2's twins, which a last-observation cue separates.
3. The milestones cut for the cap would not change point 1. ALFWorld transcripts also fail the gate. The 1B chat
   milestone's own rule (two 1B checkpoints passing the transcript gate) is not met. A2 seeds 2 and 3 meet their rule
   (an A2 contrast is readable) and could firm up the R-against-P result.

## 7. Deviations and checks

- **No deviation after the freeze.** The chain ran at the tag.
- **One check by eye, after the analysis.** The full-score AUC on X2's pairs for OLMo-2-7B-Instruct (0.730) matches
  X2-D1's published 0.73.
