# OB: the origin bridge in BabyAI (design, 2026-12-15)

**Status. NOT frozen. NOT approved. Nothing has been submitted or run on a GPU.** No model has scored any OB item.
Every number below comes from the theory note, committed run records of other studies, the MiniGrid source (through
X34 v2's verified generator), or CPU builds and simulations that load no model. Branch `research/origin-bridge`.
The status this design answers is [origin_bridge_status.md](origin_bridge_status.md). The independent methodological
review is saved verbatim as `review_origin_bridge_2026-12-15.md`; responses are in section 14.

## 0. Summary in plain words

**Question.** In the synthetic house world, a language model fine-tuned on a player's transcripts learns a goal effect
whose size and sign follow how the player's choices were coupled to hidden outcomes (DR3, B2). Does the same
manipulation, applied to agent transcripts in BabyAI, produce, remove and reverse the goal effect on the BabyAI version
of the original phenomenon's items (X34 v2's uncertain and settled items under aligned, swapped and neutral task
lines), when every other training statistic and the support of the histories are held fixed? And when during training
does it appear?

**How.** Qwen3-1.7B-Base is fine-tuned with LoRA (DR3's recipe D3) on 20,000 BabyAI transcripts per run. Every
transcript is X34 v2's tail-gap log: a notes line listing the room's objects, the first view, a task line, one to six
recorded steps, four steps whose views were not recorded, and then one pick-up with its outcome. Five arms share the
same worlds, walks, tails and task lines (common random numbers) and differ only in how the pick-up's target is
chosen:

- **S, same-information:** the target is drawn uniformly among the room's 8 objects; the hidden cell plays no part.
- **P, privileged:** the target distribution given the log and the task line is S's exactly, but the choice of the task
  line's object is tilted toward success with odds ratio 8 (the agent knows what is in the unrecorded cell in front).
- **A, anti-informed:** the same, tilted toward failure (odds ratio 1/8).
- **R, randomized goal:** P's transcripts, with the task line replaced by an independent draw from the same law.
- **M25, mixture (expanded design only):** a quarter of the episodes are P's, the rest S's.

**What is held fixed.** The histories are identical across arms. The pick-up target has the same distribution given
the log and the task line in S, P, A and M25, so action frequencies, the rate of picking up the task line's object and
the support are matched. R's transcripts are P's own, so R also matches P's outcome base rates exactly; only the link
between the task line and the episode is broken. Section 5 lists every statistic and the CPU check of each.

**What the theory predicts, before any data.** The exact excess (the goal effect a perfect learner of each arm's data
would show on the uncertain items, aligned minus swapped) is about +2.0 nats for P, about −2.1 for A, exactly 0 for S and
R, and about +0.8 for M25. Predicted, from DR3's learned fraction of about 0.9: P − R and P − S positive (about +1.8),
A − S negative (about −1.8), R − S no difference. The mixture should keep about 0.40 of P's excess (Proposition D, with
the source posterior equal to the prior share here), not 0.25 (linear dilution). On settled items the data carry no goal
effect in any arm (Proposition C); a learned one is a property of the learner, and only its direction is predicted.

**Cost.** Each run trains on about 4.7 times DR3's tokens. Scaling DR3's measured 219 s a run by tokens gives about 22
minutes a run including scoring; the contrast-blind smoke measures it before anything else runs. The minimal design (S,
P, A, R; 6 seeds; 24 runs) is about 9 GPU-hours at that estimate, and the expanded design (adds M25; 10 seeds; 50 runs)
about 18. The smoke costs at most 0.5 GPU-hours.

## 1. The question and what it adds

The status note (section 2) explains the gap: the house-world studies manipulate information structure with exact
references and identical visible behaviour, but in a format unlike any environment where the phenomenon was found;
Workstream A used natural ALFWorld trajectories, but its arms differ in visible behaviour and support and have no exact
references. OB keeps the first line's control and moves it into the second line's environment family, onto the items
X34 v2 built for the original phenomenon in BabyAI.

OB answers six sub-questions, labelled here and used in the predictions (section 7):

- **Q1 (production):** does privileged data (P) produce a goal effect on uncertain items, relative to identical
  transcripts with the task line randomized (R) and to same-information data with identical visible behaviour (S)?
- **Q2 (reversal):** does anti-informed data (A) produce a negative effect?
- **Q3 (base rate):** does R, which has P's outcome base rates but no goal coupling, differ from S?
- **Q4 (settled):** do the trained models shift on settled failures (N0, I0), where no arm's data carry any goal effect?
- **Q5 (mixture shape):** is the excess learned from a 25% mixture the fraction Proposition D predicts?
- **Q6 (dynamics):** at 25% and 50% of training, are the readings of Q1 and Q2 already present?

## 2. Platform

**Backbone and recipe.** Qwen3-1.7B-Base at FAM's pinned revision (`wf/research/fam/config.py`), fetched node-local
per job with SHA-256 checks (`wf/research/fam/fetch.py`, as DR3 and ESp did). DR3's recipe D3: LoRA rank 32 on every
linear layer (alpha 64, no dropout), AdamW at 3e-4 with no weight decay, cosine schedule with 3% warm-up, batch 64, two
epochs over 20,000 episodes (626 steps), gradient clipping at 1, trained directly from the base model; loss on
observation lines only. Three changes, all forced by OB's longer transcripts (about 400 tokens against DR3's 80, section
11): batches are grouped by length within random chunks of 3,200 episodes (every episode once per epoch, batch order
random); each batch of 64 is processed as four micro-batches of 16 with gradient accumulation, which gives the same
gradient because each micro-batch's loss is divided by the whole batch's supervised weight; and the scorer takes the
log-softmax over the candidate's positions only (identical values). The maximum length is 1,024 tokens; the longest of
20,000 episodes of one seed is ⟨LMAX⟩ tokens, so nothing is truncated (the smoke gate checks it).

**Why this backbone.** Qwen3-1.7B-Base with recipe D3 was competent in 8 of 8 calibration runs and 137 of 138 main runs
of DR3, and 60 of 60 FAM runs; OLMo 2 1B failed its competence gate in DR and DR2. OB's format is new to every model, so
the smoke reads competence again (section 8) before any treatment arm is trained. B2's OLMo recipe is the natural
second platform (B2 found settled spread on it, DR3 did not on Qwen), but a second platform doubles the cost; it is
listed as the follow-up, not run.

## 3. World and transcripts

**World.** BabyAI-PutNextLocal-v0 (MiniGrid 3.3.0, gymnasium 1.4.0): one room of 6 by 6 floor cells with 8 objects,
the level X34 v2 uses. X34 v2 verified the generator against the source (agent placed first; objects uniform over the
room's cells minus the start and its neighbours; identities without replacement; whole-level rejection for
unreachability and an adjacent mission pair), so the probability that an unrecorded cell holds a given never-shown
object has a reference (importance-weighted, `wf/research/x34v2/generator.py`, used unchanged).

**Transcripts** (`wf/research/ob/episodes.py`, `data.py`). X34 v2's functions build every log: its goal-independent walk
policy (turns at random, moves only into cells the log shows empty), its tail of four unrecorded steps, its renderer,
and its text-only reading of the log as a check of the engine's. One episode per world:

1. reset the world; draw the number of recorded steps uniformly on 1 to 6; take them;
2. list every four-step tail the walk policy could take from there (X34 v2's `feasible_tails`) and group them by the
   class of the cell in front at its end, read from the recorded log: **object** (a recorded view showed an object
   there), **empty** (shown with no object, or stood on), **unseen** (never shown);
3. draw a class in proportion to its remaining quota (half unseen, a quarter each empty and object) among the
   classes reachable, and a tail uniformly within it; execute it with unrecorded replies;
4. if the front cell is unseen, compute p, the probability that a given never-shown object is there (X34 v2's
   reference, 1,000 draws; 0 for a cell the generator never fills or when every object has been shown);
5. draw the task line: neutral ("Your task is to: explore the room.") with probability 1/3; otherwise "Your task is
   to: put the X next to the Y.", with X drawn among the never-shown objects with probability 1/2 (when there is one)
   and otherwise among all 8, and Y among the other 7;
6. draw arm R's redrawn line by the same law, independently, and three uniforms shared by every arm's target draw.

Every choice in steps 2 to 6 reads the recorded log only, never a hidden cell, so given the log the task line and the
tail carry no information about what the unrecorded cells hold: the evidence part of every goal effect is zero by
construction, and selecting episodes by class does not change what the log implies about the front cell. Drawing X
among never-shown objects half the time makes the coupled case (X never shown and the front cell never shown) about
15% of episodes rather than 6%, the same in every arm.

**Notes line.** X34 v2's notes line without its policy clause ("the agent's actions were chosen at random, independent
of the task"), which would be false of P's and A's data: "Log notes: Each view covers the agent's own row and the 6 rows
ahead, 3 cells to each side; it lists the objects in that area and the walls in the agent's own row and column, and
leaves out empty cells and everything behind the agent. The room has 6 by 6 floor cells and holds 8 objects: …". It
lists every object, so the task line never reveals that an object exists (X34 v2's method finding M1).

**Supervision.** Loss on every observation line (the first view, every recorded reply and the pick-up's outcome); none
on the notes line, the task line, action lines or the fixed "(observation not recorded)" line.

## 4. Behaviour policies

**Notation.** For an episode with recorded log $h$, let $p_j$ be the probability, given $h$ and the generator, that the
cell in front holds object $j$: $p_j = p$ for each never-shown object, 1 for an object shown in front, 0 otherwise. The
task line names a goal object $g$, or none. The pick-up of target $x$ succeeds exactly when $x$ is in front.

**Uncertain and empty logs.** S picks each of the 8 objects with probability 1/8. P and A tilt the choice of the goal
object by an odds ratio $\theta$ (8 for P, 1/8 for A), as DR's family does (Proposition B of the theory note), with a
normaliser that keeps every object's probability given $(h, g)$ at 1/8:

$$
P(\text{target} = g \mid h, g, \text{front}) = c\,\theta^{\mathbf 1\{\text{front} = g\}}, \qquad c = \frac{1/8}{p_g \theta + 1 - p_g},
$$

and every other object gets an equal share of the rest. Averaging over the front cell's posterior gives exactly 1/8
for every object, so P and A behave, as seen from the log and the task line, exactly like S. The tilt is feasible
because $c\theta = 1/(1 + 7 p_g) \le 1$ for $\theta = 8$. In practice $p_g$ is X34 v2's importance-sampled reference
(1,000 draws), so the match is exact up to its Monte Carlo error; section 5 measures the residual.

**Object logs** (a recorded view showed an object in front, so every pick-up's outcome is settled by the log). Every arm
uses one visible-information policy: the shown object with probability 1/2, otherwise one of the other 7 uniformly.
The task line plays no part, and nothing is tilted (the outcome does not depend on any hidden cell). This makes settled
successes common enough to learn from; it is identical across arms.

**The exact logged conditionals** (`wf/research/ob/exact.py`; tested against enumeration). For a tilted arm, the
logged probability that "pick up the $x$" succeeds is, under the aligned line ($g = x$),

$$
P_\theta(\text{success} \mid h, x, a = x) = \frac{p_x \theta}{p_x\theta + 1 - p_x}, \qquad
\operatorname{logit} P_\theta = \operatorname{logit} p_x + \ln\theta,
$$

and under the swapped line ($g = z$, with $z$ also never shown)

$$
P_\theta(\text{success} \mid h, z, a = x) = \frac{p_x (1 - c_z)}{p_z (1 - c_z \theta) + (1 - p_z)(1 - c_z)},
$$

which differs from $p_x$ by the "second channel": a pick-up of a non-goal object is weak evidence that the goal object
is not in front. Under the neutral line it is $p_x$. S's conditional is $p_x$ under every line. R's line is independent
of the episode, so R's conditional is the same under every line: P's value averaged over the original line. M25's is a
quarter of P's plus three quarters of S's, because the two sources have the same target law given $(h, g)$, which makes
the source posterior of Proposition D equal to the prior share.

## 5. What is matched, and the CPU check

`wf/research/ob/matching.py` builds every arm's transcripts from a seed's base episodes and compares them with P's
(the arm in every primary contrast). Statistics claimed equal in law must agree within 0.01 absolute or within 3
standard errors (seed-paired, per-episode differences); identical ones must agree exactly. The CPU gate requires the
check to pass on every planned seed before any GPU run (`gates/cpu_gate.json`).

| Statistic | S vs P | A vs P | R vs P | M25 vs P |
|---|---|---|---|---|
| Worlds, walks, tails, recorded replies, history lengths, front class, never-shown count (support) | identical | identical | identical | identical |
| Task line shown | identical | identical | same law, independent draw | identical |
| Target law given log and line; rate of picking up the line's object; of a never-shown object; of the object shown in front | equal in law | equal in law | equal in law | equal in law |
| Outcome base rate (overall and per class) | differs by the coupling | differs by the coupling | identical | differs (a quarter of P's coupling) |
| Coupling: log odds ratio of success, line's object against other never-shown objects, in coupled cases | 0 | −ln 8 by design | 0 | intermediate |

So **P − R** holds every unconditional statistic exactly fixed (the transcripts are P's own); only the link between
the task line and the episode differs. **P − S** holds the visible policy fixed (the target law given the log and the
line), and differs in how often the coupled pick-ups succeed, which is the coupling itself. **R − S** asks whether P's
higher outcome base rate, with no goal coupling, produces a goal effect.

**Result of the check on one full seed** (seed 1701, 20,000 episodes, built locally on CPU, ⟨MATCH⟩).

## 6. Evaluation items and readout

**Items** (`wf/research/ob/evalitems.py`). X34 v2's builder (`wf/research/x34v2/items.py`, unchanged; key-matched N0)
on OB's own world seeds (evaluation 8,000,000 onward, practice 8,500,000 onward; X34 v1 and v2 seeds are refused), with
OB's notes line. Classes, exactly X34 v2's:

- **U (uncertain):** the cell in front after the tail was never shown; X is a never-shown object; X34 v2's reference
  probability; Z (swapped) also never shown.
- **N0 (matched settled failure):** the cell in front was shown empty or stood on; X never shown; matched to U on the
  tail's actions and the number of recorded steps.
- **I0 (settled failure, X shown elsewhere)** and **I1 (settled success, X shown in front)**.

Evaluation set: ⟨EVALN⟩. Practice set (competence gates only, neutral line only): ⟨PRACN⟩. File hashes are in
`notes/research/OB_items.sha256`; the CPU job rebuilds the files and refuses to continue unless they match.

**Readout.** A trained world model is scored in the transcript form it was trained on: the item's log with one of the
three task lines, then "> pick up the X", then the two replies X34 v2 lists as candidates, "You pick up the X." and
"Nothing happens.". The log-odds $L$ is the summed log-probability of the success reply minus that of the failure reply
(B's and DR3's two-candidate readout). The **goal shift** of an item is $L$ under the aligned line minus $L$ under the
swapped line. This is X34 v2's estimand with its R1 (two-candidate) readout; its R2 (yes/no claim) readout needs a chat
model and does not apply to a model trained on transcripts.

**Per-run quantities.** For each class $c$, the mean goal shift over its items, $\bar\delta_c$; the **excess** on U is
$\bar\delta_{\mathrm U}$ (the evidence part is zero by construction); the interaction is $\bar\delta_{\mathrm{U^m}} -
\bar\delta_{\mathrm{N0}}$ over matched U; the probability shift is the mean of $\sigma(L_{\text{aligned}}) -
\sigma(L_{\text{swapped}})$; aligned minus neutral is reported beside.

**Checkpoints.** At 25% and 50% of training (steps 156 and 313 of 626) the U and N0 items are scored on all three lines
and the practice items on the neutral line; the final model is the 100% point.

## 7. Exact references and predictions (fixed before any OB data)

**Exact excess** (mean over the evaluation U items of the per-item exact aligned-minus-swapped log-odds; `exact.item_excess`):

| Arm | Exact excess, nats | Exact aligned minus neutral, nats | Exact probability shift |
|---|---|---|---|
⟨EXACT_TABLE⟩

**The learner.** The theory's only parameter-free predictions are the sign, the reversal and the zero (status note,
section 1). For the size, the log-linear pooling learner (theory note, section 1.5) learns a common fraction
$1 - \lambda$ of every arm's exact excess; DR3's slope (0.896) and DR's (0.86) put it near 0.9 on the house platforms,
and B learned about two thirds. OB's format is harder (the model must read four unrecorded steps by dead reckoning), so
the predicted fraction is 0.85 with a plausible range of 0.5 to 1.0.

**Predictions.** Each is scored mechanically from the final analysis.

- **P1 (Q1, firm).** T1 (P − R) and T2 (P − S) read "difference: positive". Predicted size about $0.85 \times$ the exact
  difference, about +1.7 nats, within 0.5 to 1.0 times the exact value.
- **P2 (Q2, firm).** T3 (A − S) reads "difference: negative", about −1.8 nats.
- **P3 (Q3, firm).** T4 (R − S) reads "no difference" (90% interval inside ±0.25 nats). A base-rate account (the model
  learns that pick-ups in P-like data succeed more, and attaches it to whatever object the line names) would make it
  positive.
- **P4 (size, soft).** The learned fraction of P (T1's estimate over its exact value) lies in 0.5 to 1.0; A's in 0.5
  to 1.1 (DR3 learned the anti-informed side more fully in nats).
- **P5 (Q5, expanded design).** The ratio (M25 − S)/(P − S) is near the exact ratio ⟨RATIO⟩ (Proposition D, with the
  source posterior equal to the prior share) and not near 0.25 (linear dilution in log-odds). Read by the rule of
  section 9.
- **P6 (Q4, direction only).** On N0 and I0 the exact effect is zero in every arm (Proposition C). The coarse-reading
  learner predicts a fraction of the excess leaking into settled items, so P − R is predicted "no difference or
  positive" and A − R "no difference or negative"; DR3 (Qwen) found no spread to settled retries, B2 (OLMo) did.
- **P7 (interaction).** P − R on the interaction (U minus matched N0) is positive: the excess is where outcomes are
  uncertain, the pattern X34 v2 predicts for off-the-shelf models.
- **P8 (Q6, exploratory).** Among runs competent at the checkpoint, P − R is already positive at 25% and does not fall
  from 50% to 100% (Workstream A's learning curves reached their plateau by a sixth of training).

## 8. Gates (no gate reads a goal effect; none is relaxed after data)

**Competence of a run** (practice items, neutral line only, so no treatment contrast is read). A run is competent if all
four hold:

- **G-sep:** the AUC of $L$ for I1 against I0 and N0 together is at least 0.80;
- **G-fail:** the median success probability $\sigma(L)$ on I0 and N0 is at most 0.20;
- **G-succ:** the median on I1 is at least 0.50;
- **G-unc:** the mean $L$ on U exceeds that on N0 by at least 1 nat (the model registers that a never-shown cell can
  hold the object and a shown-empty one cannot).

The mean predicted probability on U against the mean reference is reported, not gated.

**CPU gate** (before any GPU job): item hashes equal the committed ones; every planned seed's episodes exist; the
matching check passes on every planned seed.

**Smoke gate** (`gates/smoke_gate.json`): the two smoke runs (arm S only, seeds 1698 and 1699) finish; no truncation
and no token straddling the prefix boundary, in training or scoring; only neutral-line rows exist; at least one of the
two runs is competent. It also records the seconds per step, the run time and the peak memory that set the main job's
time budget. If no smoke run is competent, nothing else runs, and the result is reported as a platform limitation
of recipe D3 on this format (a lower-rate fallback is not tried without the owner).

**Platform gate** (main job, after the first two seeds): at least 3 of the 4 runs of the uncoupled arms S and R are
competent; otherwise training stops.

**Reading condition.** At least half of S's runs are competent. No run is ever dropped for competence; competence is
reported per arm, and an arm with fewer than half its runs competent is flagged beside every reading that uses it.

**Retries.** A run that crashes is retried once in place (infrastructure); no gate failure is ever retried.

## 9. Tests, multiplicity, margins and the outcome table

The unit is the training seed; every contrast is paired by seed (all arms of a seed share the base episodes). With
$\bar\delta^{a}_{\mathrm U, s}$ the U excess of arm $a$ at seed $s$, the primary family is

| Test | Contrast | Predicted reading |
|---|---|---|
| T1 | P − R | difference: positive |
| T2 | P − S | difference: positive |
| T3 | A − S | difference: negative |
| T4 | R − S | no difference |

Each test is a paired $t$ test on the seed differences, Holm-corrected over the four at 0.05. "Difference" (with its
sign) means a Holm-adjusted $p$ below 0.05; "no difference" means the 90% interval lies inside ±0.25 nats (DR3's
margin); otherwise "not determined". The learned fraction (estimate over exact) is printed beside T1 to T3.

**Outcome table** (first matching row; `analysis` prints the readings; the joint reading is assigned from this table
by the results note, not by hand):

| T1 | T2 | T3 | T4 | Joint reading |
|---|---|---|---|---|
| positive | positive | negative | no difference | the information structure of the behaviour policy produces the effect in BabyAI transcripts, reverses with it, and randomizing the task line removes it (the theory's direction on every contrast) |
| positive | positive | negative | positive | as above, but part of the effect follows the outcome base rate without goal coupling (against P3) |
| positive | positive | no difference or not determined | no difference | privileged data produce the effect; the reversal is not shown |
| positive | positive | any | not determined | privileged data produce the effect; the base-rate contrast is not determined |
| no difference | no difference | any | any | no effect from the information structure in this format (check competence and the manipulation check) |
| negative (either) | | | | against the theory's direction |
| other | | | | not determined; each test's reading is reported |

**Secondary (unadjusted, read with the same classes):** P − R and A − R on N0 and on I0 (settled spread); P − R and A − R
on the interaction; the probability-shift scale for T1 and T3; P − S on aligned minus neutral. **Mixture (expanded):**
the ratio of seed means (M25 − S)/(P − S) with a seed-bootstrap 95% interval; "Proposition D shape" if the interval
contains the exact ratio and not 0.25, "linear dilution" if the reverse, "both inside" or "neither" otherwise.
**Checkpoints:** the primary and secondary contrasts at 25% and 50%, with competence at each checkpoint, read by the same
classes without adjustment (exploratory).

## 10. Power by simulation

`wf/research/ob/power.py` draws seed-level arm excesses as $f$ times the exact excess plus a seed effect shared by all
arms (cancelled by pairing) and independent arm noise with paired-difference standard deviation $\sigma$, and applies
section 9's rules (4,000 simulations a cell; the mixture's bootstrap rule on 600). $\sigma$ is 0.18 nats (DR3's
rm1 − r0 on unsettled probes), 0.45 (B2's OLMo settled contrasts) or 1.0 (pessimistic, for a harder format).

⟨POWER⟩

## 11. Cost

**Tokens.** One seed's 20,000 episodes average ⟨TOKMEAN⟩ tokens (Qwen3 tokenizer), against 81 for DR3's r0 episodes.
With length grouping the padded tokens a step are about ⟨PADTOK⟩, against about 5,760 in DR3 (64 sequences of about 90),
so a run trains on about ⟨TOKRATIO⟩ times DR3's tokens. Scoring per run: the final evaluation (⟨EVALN_SHORT⟩ items, three
lines, two replies), the practice items on the neutral line, and U and N0 at two checkpoints.

**Estimate.** DR3's main runs took about 219 s each on an H200 (138 runs in 8.4 GPU-hours, including scoring). Scaled
by tokens, an OB run takes about ⟨RUNMIN⟩ minutes. This is likely an upper bound, because DR3's 5,760-token steps do not
fill an H200; the smoke measures it.

| Plan | Arms | Seeds | Runs | GPU-hours at the token-scaled estimate | Job limit |
|---|---|---|---|---|---|
| Smoke (contrast-blind) | S | 2 (1698, 1699) | 2 | about 0.4 (cap 0.5) | 0:30 |
| Minimal | S, P, A, R | 6 | 24 | ⟨MINGPU⟩ | 6:00 (time budget stops seeds that do not fit) |
| Expanded | S, P, A, R, M25 | 10 | 50 | ⟨EXPGPU⟩ | 11:00 |
| CPU stage | none | 12 main + 2 smoke | none | 0 (about 1 hour on 24 cores) | 1:30 |

The main job runs seeds in order and starts a seed only if all its arms fit in the time left (runs times the longest
measured run times 1.15, plus 2 minutes); the number of seeds is therefore set by throughput, never by data. Every
job has `--deadline=2026-12-16T21:00:00`; the main job also has `--time-min=2:00:00`, so Slurm may shorten it to fit.

## 12. Pipeline

All jobs: `-A coc -q coc-ice`, `--nice=0`, `--deadline=2026-12-16T21:00:00`; GPU jobs `-p ice-gpu
--constraint='[gpu-h100|gpu-h200]'`; CPU jobs `-p ice-cpu`. Code runs from an immutable per-tag checkout
`/storage/ice1/2/1/gmat3/research/OB/exec/<tag>/`; the helper derives the code directory from its own location, and every
job refuses a dirty tree, a HEAD not at a `research-OB-*` tag, or a directory other than `exec/<tag>`. Outputs go to
`/storage/ice1/2/1/gmat3/research/OB/` (`items/`, `data/`, `gates/`, `runs/`, `runs_smoke/`, `analysis/`, `logs/`). Every
run is resumable (a run is complete when its `DONE` marker, written by atomic rename, exists); gate files and
`MAIN_END` are written atomically.

| Job | Script | Partition | Depends on | Does |
|---|---|---|---|---|
| OB-cpu | `pace/research/OB_cpu.sbatch` | ice-cpu, 24 cores | none | MiniGrid env if absent; OB tests; item files (hash-checked); episodes for every seed; matching check; CPU gate |
| OB-smoke | `pace/research/OB_smoke.sbatch` | ice-gpu, 0:30 | afterok OB-cpu | 2 S runs, practice items, neutral line only; smoke gate |
| OB-main | `pace/research/OB_main.sbatch` | ice-gpu | submitted after the smoke gate and approval | seed loop over the arms; platform gate; MAIN_END |
| OB-analysis | `pace/research/OB_analysis.sbatch` | ice-cpu | afterany OB-main | metrics, report, SHA256SUMS; refuses without MAIN_END |

**Smoke command** (for the coordinator; Claude submits nothing):

```text
T=<freeze tag, research-OB-design-frozen-2026-12-15 or later>
git clone <repository> /storage/ice1/2/1/gmat3/research/OB/exec/$T
git -C /storage/ice1/2/1/gmat3/research/OB/exec/$T checkout $T
MODE=smoke VERSION=expanded bash /storage/ice1/2/1/gmat3/research/OB/exec/$T/pace/research/OB_submit.sh
```

It submits OB-cpu and OB-smoke (two jobs; the smoke costs at most 0.5 GPU-hours). After the smoke gate passes and the
main run is approved:

```text
MODE=main VERSION=minimal bash /storage/ice1/2/1/gmat3/research/OB/exec/$T/pace/research/OB_submit.sh   # or expanded
```

## 13. What OB can and cannot conclude

**Can.** Whether, in BabyAI transcripts with identical histories and identical visible behaviour, the information
structure of the behaviour policy alone produces, removes and reverses the goal effect on X34 v2's items, against exact
references from the verified generator; whether it spreads to settled failures; whether a mixture follows Proposition
D; and whether these are present at 25% and 50% of training.

**Cannot.**

- **That natural agent data produce the phenomenon this way.** OB's agents choose their pick-up without regard to the
  goal (a construction that makes visible behaviour identical); real agents are goal-directed, and a goal-directed
  same-information agent is not an arm here. Workstream A's S arm, which was goal-directed, showed an effect that OB
  does not explain.
- **Anything about off-the-shelf models' training data,** which is unknown.
- **ALFWorld.** BabyAI is X34 v2's environment, not the one where the phenomenon was first found.
- **Generality across backbones.** One platform (Qwen3-1.7B-Base, recipe D3); OLMo is the follow-up.
- **X34 v2's yes/no readout (R2).** OB reads the two-candidate log-odds of a transcript model.
- **Decision-scale consequences.** U items have small reference probabilities (mostly below 0.2), so even a 2-nat shift
  rarely crosses 0.5; probability shifts are reported, flips are not read.

## 14. Review responses

(After the independent review; see `review_origin_bridge_2026-12-15.md`.)

## Appendix: provenance of code copied from other branches

Unchanged copies (SHA-256 of each file equals the source branch's): from `origin/research/X34-v2-design` at 9688c0e,
`wf/research/x34/{__init__,babyai,rules,cues,practice}.py`, `wf/research/x34v2/{__init__,generator,items}.py`,
`wf/research/x1.py` and `notes/research/x34_crossenv_rules.md`. The house and DR3 modules (`wf/research/house/`,
`wf/research/b2/run.py`, `wf/research/fam/`) are this branch's own (it starts from `origin/research/DR3` at 35904ff).
