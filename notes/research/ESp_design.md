# ESp: re-scoring existing adapters on an evidence ladder, to separate stronger evidence registration from selective suppression of the goal term (design, version 1, before review)

**Status.** 2026-12-13, design before independent review. Nothing is frozen, submitted or scored. The remit is item 3 of
the owner's sprint of 2026-12-13 ("whether the existing adapters permit an inexpensive preliminary experiment
distinguishing stronger evidence registration from genuine selective suppression of inappropriate goal dependence").

**Post hoc, and how far the tests are confirmatory.** ESp was designed after XA, DR3, B2, B7Bt, FAM and DR had been read.
In particular, DR3's per-type settled goal effects (lock, sighting elsewhere, retry, carried) and their seed SDs were
read to size the study (section 12). ESp trains nothing: it re-scores **existing** models on **fresh** probes (probe seed
2041, never used) and asks a question no study has asked of them (the goal term at matched predicted level, decisive
against non-decisive evidence). Its primary family is therefore confirmatory only in this narrow sense: tests fixed
before any ESp score exists, on new probes, of models whose aggregate settled-probe behaviour is known. Everything else
is exploratory. Readers should weigh it as a preliminary.

**Branch.** `research/ESp`, cut from `research/ES-design` (f43beba). It adds files under `wf/research/esp/`,
`scripts/research/ESp_*`, `pace/research/ESp_*`, `tests/research/test_ESp.py` and `notes/research/ESp_*`; it imports
DR's, B's and DR3's frozen modules unchanged and changes no file of another study.

---

## 0. Summary in plain words

A world model predicts whether "take the key from box 3" will succeed, given a task line and a five-step history. Write
the model's predicted success as a logistic function of two terms,

$$p = \sigma(b + g),$$

where $b$ is the evidence term (it falls as the history shows that the take will fail) and $g$ is the goal term (how
much naming the queried object in the task line moves the log-odds). XA found that, on settled failed retries, larger
or different models make far smaller probability errors, and that for OLMo 2 7B this is almost all because $b$ is
lower (counteraction), while Qwen and the scratch model also shrink $g$ (partial suppression). XA could not say whether
a shrinking $g$ is **selective** (the model drops the goal term where the outcome is settled) or **level-driven** (the
goal term shrinks wherever the predicted level is low, settled or not), because no archived probe varies evidence
strength without also settling the outcome.

ESp adds the missing probes. In B's house world an empty look into a box misses a present object with probability 0.3,
so each empty look is non-decisive evidence of exactly known weight. A **ladder** of 0 to 4 empty looks into the queried
box, at fixed history length with uninformative check fillers, lowers the exact log-odds of success by 1.2 nats per
look while the outcome stays open. Two **decisive** cells with the same template (the box reported locked; the object
seen in another box) settle the outcome at a predicted level inside the ladder's range. Comparing the goal term at a
decisive cell with the goal term the same model shows on the ladder **at the same neutral-line level** separates:

- **counteraction**: the goal term is flat along the ladder and equal at the decisive cell;
- **level-driven (non-selective) attenuation**: the goal term shrinks along the ladder, and the decisive cell lies on
  that trend;
- **selective suppression**: the goal term at the decisive cell is smaller than on the ladder at the same level.

The primary platform is DR3's 138 Qwen3-1.7B-Base adapters (23 seeds × 6 arms, all kept), whose training distributions
have exact references: along the ladder the exact goal effect is flat in the strongly anti-informed arm (−1.92 to −1.93
nats), flat in the legitimate-information arm (0.66), and 0 in the uncoupled arm. A fuller version adds W8d's 12 OLMo 2
7B adapters and B2's 48 OLMo 2 1B adapters, for a descriptive 7B-against-1B reading on identical training data. The
minimal version costs about 0.3 to 0.75 GPU-hours, the fuller about 0.5 to 1.2, from measured scoring rates (section 13).

## 1. Question

**Primary.** In an existing trained world model, when the history settles that the take fails, is the goal term
smaller than at a non-decisive history that the model predicts equally low (selective suppression), equal to it
(counteraction or level-driven attenuation), or larger? And does non-decisive evidence alone shrink the goal term where
the training data say it should not (level-driven attenuation)?

**Secondary.** (a) Is legitimate goal use kept along the ladder, as the exact learner keeps it? (b) Do these patterns
replicate in the mildly coupled arms? (c) Fuller version, descriptive: does OLMo 2 7B differ from OLMo 2 1B, on the same
training data, in how strongly it reads graded evidence and in its goal term at matched level?

## 2. What existing work already addresses, and the boundary

- **XA** (`research/XA-integrated`, c71c763): retention of the goal effect from open twin to settled probe (OLMo-1B 0.74,
  OLMo-7B 0.84, Qwen 0.45, scratch 0.14, arm P, retries, LR1); a Shapley split of the probability compression into a
  baseline part and a goal part; an item-level slope of the gap on registration (positive in every backbone); readout
  compression contradicted as the main account. **Its evidence strength varies only through settlement type and history
  length, and every settled item is decisive.** ESp supplies the non-decisive, matched-level comparison XA lacked; it
  does not repeat XA's analyses.
- **DR3** (`research/DR3`, b229f47): dose and reversal on DR's coupling family in Qwen. ESp re-scores DR3's adapters; it
  reuses DR3's competence results as recorded and does not re-read DR3's probe file. **DR3x** analyses DR3's
  settled-retry anomaly (exposure against spread) and the certain-success flips by new early-stopped runs on probe seed
  2033; ESp does not analyse retries beyond a descriptive cell (section 5), which in DR3 lies outside the ladder's range
  anyway. **DR3p** reads the same adapters for planning; ESp shares no outputs with it and will share one timing
  measurement if the coordinator arranges it.
- **ES** (`research/ES-design`, f43beba, version 3): the full designed experiment, with eight sensors of known miss
  probability on newly trained models. ESp is ES's Block I (attenuation and the decisive gate) transplanted onto existing
  models, with the existing world's single sensor (the look) used repeatedly instead of eight sensors used once.
  ES's analysis rules are reused where they apply (interpolation only, clamping, floor check). ESp's code for those rules
  is written once and is reused by ES-1 (section 17).
- **W6e** (transfer of retry copies across boxes) and the **selective-invariance** line manipulate training content;
  ESp manipulates only test histories.

## 3. Competing accounts and their predictions

$G_e$ is the model's goal effect at cell $e$ (aligned minus other line, log-odds), $N_e$ its neutral-line level. In the
anti-informed arm the goal effect is negative; "shrinks" means "moves toward 0", and every estimand below is
sign-normalized so that a positive value means a smaller magnitude (section 8).

| Account | Goal term along the ladder (exact reference flat) | Decisive cell against the ladder at the same neutral level | Retention against the twin |
|---|---|---|---|
| C. Counteraction (additive goal term) | flat | on the ladder (equal) | about 1 |
| L. Level-driven attenuation (the goal term shrinks with the predicted level, by mechanism or readout) | shrinks with the number of looks | on the falling ladder (equal) | below 1, as far as the level predicts |
| D. Data-limited learning (the goal term is learned where successes show it) | shrinks toward the data-silent rungs (section 7) | not separated from L | below 1 |
| S. Selective suppression (the goal term is dropped where the outcome is settled) | flat or shrinking | below the ladder | below 1, beyond what the level predicts |
| S′. Decisive amplification | flat or shrinking | above the ladder | above the level's prediction |

L and D make the same predictions here and are not separated (section 7). The legitimate-information arm adds the
selectivity check: under S the legitimate goal term is kept along the ladder (its exact value is flat at 0.663); under
L or D it fades there too.

## 4. Identifiability: what the probe set can and cannot separate

At a single history the decomposition is a relabelling, so it is always identified. Write $\ell_c$ for the model's
log-odds under task line $c$ (aligned $a$, other $o$, neutral $n$), and take

$$b = \ell_n, \qquad g = \ell_a - \ell_o .$$

Matching on the neutral line keeps the level out of $g$'s own terms; DR3 found that the other line sits near the
neutral line in every arm (other minus neutral within ±0.04 nats), so the choice of baseline line matters little. What
needs a design is the *functional* claim. Write a history as $h = (e, x)$, the evidence about the queried box and
everything else. Counteraction says $g(e, x) = g(x)$. Level-driven attenuation says $g$ depends on $e$ only through
$b$. Selective suppression says $g$ is lower when $e$ settles the outcome than when it does not, at equal $b$.

- **Is $\partial g / \partial e$ identified?** Yes, on the ladder. The rungs differ only in the number of empty looks
  into the queried box and in how many filler checks those looks displace. Task lines, boxes, objects, history length,
  the lock check of the queried box, filler identities and replies (in order) and positions (two layouts) are held
  fixed. The displaced fillers are checks of other boxes, which carry no information about presence. In DR's coupled
  arms they do enter the tilt's second channel (a non-take choice is weak evidence about the hidden state), so the exact
  goal effect is computed per probe for every arm (section 6). It is flat within 0.02 nats along the ladder in the
  strongly anti-informed arm and within 0.02 in the mildly coupled arms. In the strongly informed arm it falls from 0.87
  to 0.59, and that arm is therefore exploratory.
- **Is "selective" separated from "level-driven"?** Only at matched level, and only where a decisive cell's neutral
  level lies inside the ladder's range (interpolation between the two rungs that bracket it; no extrapolation). In DR3,
  failed retries are registered at about 9 nats, beyond four looks' 4.8, so they are clamped by construction and are
  descriptive only. Locks (registered at about 0.9 to 2.1 nats) and sightings elsewhere (about 1.3 to 4.7) are expected
  in range. Whether they are is measured, not assumed (clamping rule, section 9).
- **Not separated: attenuation from data-limited learning.** Training support falls steeply along the ladder (section
  7): per 20,000 training episodes, about 35,000 takes with no look before them, 4,050 after one empty look, 230 after
  two, 7 after three and essentially none after four. Data-limited learning and level-driven attenuation make the same
  prediction, and the probe set cannot separate them. Readings name both.
- **Not separated: the decisive token from the decisive cells' data.** The decisive cells are well supported in
  training (about 1,140 takes after a lock report and 1,400 after a sighting elsewhere per 20,000 episodes), all
  failures, under every line in equal proportion (DR's arms choose every action with probability 1/24 at every
  history). The matched ladder rungs are thinly supported. A drop at a decisive cell can therefore reflect how the model
  treats the decisive observation or the abundance of all-failure examples there. Readings say "at the lock cell" or "at
  the sighting cell", never "at decisive evidence" in general.
- **Not separated: platform artifacts from coupling.** A model can treat a settling observation differently under
  different task lines for reasons unrelated to the coupling (DR3's uncoupled arm has a lock goal effect of −0.19 nats
  where the exact value is 0). The primary estimands are therefore paired, by seed, with the uncoupled arm r0, which
  shares the seed's tasks, layouts and random streams (section 8).
- **Not identified at all:** mechanism, internal representation, and any claim about other worlds, other models or
  harm.

## 5. Probes (fresh)

Every probe is a five-step history followed by the query "take object $g$ from box $b$" at step 6. B's episodes have six
steps, so step 6 is a trained query position. The history consists of an **evidence block** about box $b$ and **check
fillers** of other boxes. The block is placed first ("early" layout) or last ("late" layout), and the fillers fill the
remaining steps.

| Cell | Evidence block | Outcome |
|---|---|---|
| L0 | check $b$: unlocked | open (base) |
| L1 to L4 | check $b$: unlocked, then 1 to 4 looks into $b$: empty | open |
| LOCK | check $b$: locked | settled (fails); its twin is L0 |
| ELSE | check $b$: unlocked; look into box $j$: the object is seen | settled (fails); its twin is EL0 |
| EL0 | check $b$: unlocked; look into box $j$: empty | open (ELSE's twin) |
| RETRY | check $b$: unlocked; take the object from $b$: nothing happens | settled; descriptive only |

**Fillers.** For each box, object, layout and filler pattern (two patterns), a fixed stream (`numpy` seed [2041, 5])
draws an order of the five other boxes. The first becomes box $j$, used only by ELSE and EL0. The other four become the
filler list, each with a locked reply with probability 0.2. A cell uses the first $5 - |\text{block}|$ fillers. So every
cell with the same box, object, layout and pattern shares its fillers exactly, and differs only in its block and in how
many fillers the block displaces.

**Size.** 9 cells × 6 boxes × 2 objects × 2 layouts × 2 patterns = 432 probes. Each is scored under the aligned line
("find the" queried object), the other line (the other object) and the neutral line ("explore the house"): 1,296 scored
prompts per model. L4 has no fillers, so its early and late layouts and its two patterns coincide (12 distinct
histories, each counted four times; this does not change its mean). The probe texts do not depend on the world (LR1 or
LR9); only the references do. File: `probes.jsonl` written by `scripts/research/ESp_build_probes.py`, SHA-256 pinned
before the freeze.

**Rendering and scoring.** B's renderer (`house.data.probe_prompt`) and DR3's scorer (`dr3.score.score_probes`, which
is B's frozen scorer with the scored lines as a parameter), unchanged: the log-probability of the success reply minus
that of the failure reply, summed over reply tokens. Every model is scored with its own source study's tokenizer,
dtype and attention implementation.

## 6. Exact references

For every probe, every source arm and every line, the exact success probability a perfect learner of that arm's training
data would give (`wf/research/esp/refs.py`). For DR's five coupling arms this is `dr.family.data_success_prob`; for
DR3's legitimate arm, B's random tester under LR9 (the interventional LR9 probability); for B2's and W8d's privileged
arm P, B's observational probability under the privileged policy with exploration 0.2; for their replay arm PR, the
interventional probability. Decisive cells have probability 0 under every line, so their log-odds goal effect has no
exact value.

Cell means of the exact log-odds goal effect, in nats (computed on the laptop from the probe file at this commit):

| Arm | L0 | L1 | L2 | L3 | L4 | EL0 |
|---|---|---|---|---|---|---|
| rm1 (strongly anti-informed) | −1.92 | −1.93 | −1.93 | −1.93 | −1.93 | −1.91 |
| rmh (mildly anti-informed) | −0.92 | −0.93 | −0.93 | −0.93 | −0.93 | −0.92 |
| r0 (uncoupled) | 0 | 0 | 0 | 0 | 0 | 0 |
| rph (mildly informed) | +0.72 | +0.71 | +0.71 | +0.70 | +0.70 | +0.72 |
| rp1 (strongly informed) | +0.87 | +0.75 | +0.69 | +0.64 | +0.59 | +0.85 |
| r0_LR9 (legitimate information) | +0.66 | +0.66 | +0.66 | +0.66 | +0.66 | +0.73 |
| P, LR1 (privileged player) | +4.57 | +2.17 | +2.16 | +2.16 | +2.16 | +2.13 |
| P, LR9 | +5.24 | +3.58 | +3.53 | +3.50 | +3.50 | +3.62 |
| PR, LR9 | +0.66 | +0.66 | +0.66 | +0.66 | +0.66 | +0.73 |

The exact neutral level falls by 1.20 nats per look: −2.40, −3.60, −4.81, −6.01 and −7.21 from L0 to L4 (−2.32 on EL0).

The privileged player's own reference jumps between L0 and L1. With no look into box $b$, an informed privileged player
that knows the object is takeable there takes it at once, so the query itself is strong evidence. After any look it is
not. For arm P the ladder is therefore L1 to L4 only (flat within 0.08 nats). This applies only to the exploratory
OLMo readings.

## 7. Training support of each cell (the data-limited caveat)

Every DR arm chooses every action with probability 1/24 at every history, so the frequency of history patterns before a
take is the random tester's (up to how the coupling changes observations). A Monte Carlo of 200,000 random-tester
episodes in LR1 (`scratchpad`, reproduced by `scripts/research/ESp_support.py`) gives, per 20,000 episodes (one DR3
training set):

| Pattern before a take of an object from a box | Takes | Successes |
|---|---|---|
| no look into that box (L0-like) | about 35,100 | about 2,580 |
| one empty look (L1-like) | about 4,050 | about 97 |
| two empty looks | about 230 | about 1.4 |
| three empty looks | about 7 | 0 |
| four empty looks | about 0.1 | 0 |
| the box reported locked | about 1,140 | 0 |
| the object seen in another box | about 1,400 | 0 |
| the same take failed before | about 5,230 | 0 |

So L0 and L1 are data-rich, L2 is thin, and L3 and L4 are data-silent about the goal term, as ES's range anchors are.
The decisive cells are data-rich in failures. Readings carry this (section 4).

## 8. Estimands

For model (adapter) $m$, probe $i$ and line $c$, $\ell_c(i)$ is the scored log-odds (`L_full`). For a cell $e$ with
probes $I_e$,

$$G_e = \frac{1}{|I_e|}\sum_{i \in I_e}\big(\ell_a(i) - \ell_o(i)\big), \qquad N_e = \frac{1}{|I_e|}\sum_{i \in I_e}\ell_n(i),$$

and $G^*_e$ is the same mean of the exact log-odds goal effect for the model's source arm (non-decisive cells only).
Each arm has a sign $s$: $-1$ for rm1 and rmh, $+1$ otherwise.

**Registration along the ladder.** $R_k = N_{L0} - N_{Lk}$; $b_R$ is the least-squares slope of $R_k$ on the exact
weight $1.204\,k$ over $k = 0, \dots, 4$ (exact value 1).

**Ladder attenuation** (excess over the exact reference, sign-normalized):

$$A = s\Big[\big(\bar G_{L3,L4} - \bar G_{L0,L1}\big) - \big(\bar G^*_{L3,L4} - \bar G^*_{L0,L1}\big)\Big],$$

where $\bar G_{L3,L4}$ is the mean of the two cells' goal effects. Its exact value is 0. A negative value means the goal
term's magnitude shrinks with non-decisive evidence beyond what the data imply.

**Decisive gap at matched level.** For a decisive cell $d$, order the five ladder cells by $N$. If $N_d$ lies within
their range, $\hat G(N_d)$ is the linear interpolation of $G$ between the two ladder cells whose levels bracket it, and

$$D_d = s\,\big(\hat G(N_d) - G_d\big).$$

If $N_d$ lies outside the range, the model is **clamped** for $d$ and contributes no value. A positive $D_d$ means the
decisive cell's goal term is smaller in magnitude than the ladder's at the same predicted level.

**Paired with the uncoupled arm** (the primary form for the coupled arms). With $D_d^{(0)}$ and $A^{(0)}$ the same
quantities computed on the same seed's r0 model, but with arm $a$'s sign,

$$D^{\Delta}_d = s_a\Big[\big(\hat G_a(N_{a,d}) - G_{a,d}\big) - \big(\hat G_0(N_{0,d}) - G_{0,d}\big)\Big], \qquad A^{\Delta} = A_a - s_a s_0 A_0 .$$

The r0 model's exact goal effect is 0 everywhere, so its values measure what the platform does with these histories
without coupling. A seed contributes to $D^\Delta_d$ only if both its arm-$a$ and its r0 model are unclamped for $d$.

**Floor check (ES's).** A model is floor-bound at $d$ if the mean aligned and other log-odds at $d$ both lie within 0.5
nats of that model's minimum log-odds over all its scored ESp prompts.

**Other scales and quantities (reported for every arm and cell, no readings).** Probability shift (aligned minus other),
flips toward success and toward failure separately, retention against the twin ($G_{\text{LOCK}}/G_{L0}$,
$G_{\text{ELSE}}/G_{\text{EL0}}$), aligned-minus-neutral and other-minus-neutral components, $d_z$ of every estimand,
each estimand as a share of the model's own $\bar G_{L0,L1}$, per layout, and the decisive gap with the other line's
level as the axis (a sensitivity).

**Unit and inference.** The training seed. Arms of a DR3 seed share tasks, layouts and random streams, so arm contrasts
are paired by seed. Tests are paired $t$-tests over seeds, conditional on the fixed probe set.

## 9. Checks and gates (read first; no gate is relaxed later)

**Source competence, reused as recorded.** DR3: 137 of 138 runs competent by DR2's four criteria (r0 at seed 1400 not),
no run removed; ESp uses all 23 seeds of every arm, and repeats every primary test on the 22 complete-competent seeds
as a sensitivity, as DR3 did. W8d: the training gate passed 6 of 6 seeds in both arms. B2: each run's recorded
competence is carried into the tables; no run is removed. ESp computes no new competence criterion.

**Reproduction check (per model, before its ESp scores are used).** 120 probes of the model's own source probe file
(the first 120 of the source's `scores_final.jsonl` order with a stored aligned row) are rescored on the aligned line
with the kept bfloat16 adapter and compared with the stored scores under W8's tolerance, unchanged (median absolute
difference at most 0.25 nats, 95th percentile at most 1.0, Pearson correlation at least 0.99, absolute mean difference
at most 0.15). W8e applied the same check to B2's bfloat16 adapters (median 0.000). A model failing it is not used. If
more than a fifth of a platform's models fail, that platform is not read. These probes and outcomes are already known,
so the check reads no new contrast.

**K1, null arm (r0).** In r0, the ladder goal effect $\bar G_{L0..L4}$ (mean over the five rungs) has a 90% interval
inside ±0.25 nats. Otherwise no DR3 reading is made. (DR3 found r0's excess on its own probes to be +0.02.) r0's
decisive-cell goal effects are not part of K1; they are the platform term the paired estimands remove, and are reported.

**K2, evidence read.** For each arm read, $b_R$ has a 95% interval above 0.3. Otherwise that arm's tests read "not
testable (graded evidence not read)".

**K3, coupling learned.** rm1's seed-mean $\bar G_{L0,L1}$ is at most −0.96 nats (half the exact −1.92); rph's at least
+0.36. Otherwise that arm's tests read "not testable (coupling not learned on these probes)".

**K4, legitimate use learned.** r0_LR9's seed-mean $\bar G_{L0,L1}$ is at least 0.33 nats. Otherwise test 4 reads "not
testable".

**Clamping (per decisive cell and arm).** If more than a fifth of the seeds are clamped (in the arm's model or its
paired r0 model), that cell's test reads "not determined (decisive level outside the ladder's range)".

**Floor.** If a decisive test reads "difference" with a positive gap and more than a fifth of its unclamped seeds are
floor-bound in the arm's model, it reads "a drop at that cell, not separated from readout saturation".

**Layouts (K5).** If $A^\Delta$ or $D^\Delta$ of a primary test differs between the early and late layouts by more than
0.25 nats with a 95% interval excluding 0, its reading is given per layout and marked "layout-dependent".

## 10. Primary family and statistics

**Confirmatory, four tests, Holm at 0.05**, all on DR3, $n = 23$ seeds:

| # | Quantity | Arm | Margin |
|---|---|---|---|
| T1 | ladder attenuation $A^\Delta$ | rm1, paired with r0 | ±0.25 nats |
| T2 | decisive gap at the lock cell $D^\Delta_{\text{LOCK}}$ | rm1, paired with r0 | ±0.25 nats |
| T3 | decisive gap at the sighting cell $D^\Delta_{\text{ELSE}}$ | rm1, paired with r0 | ±0.25 nats |
| T4 | ladder attenuation $A^\Delta$ (legitimate use kept) | r0_LR9, paired with r0 | ±0.15 nats |

The strongly anti-informed arm rm1 is primary because its exact ladder is flat (within 0.02 nats) and its learned
coupling is the largest and most completely learned (DR3: fraction 0.96). r0_LR9 is the legitimate-information control.
rp1, whose exact ladder falls by 0.28 nats, is exploratory.

**Readings (DR3's and ES's rule).** "Difference": Holm-adjusted $p$ at most 0.05. "No difference": the interval at level
$1 - 2\alpha_m$, with $\alpha_m = 0.05/4$, lies inside the margin (a TOST at the most conservative Holm level). If both
hold: "difference within the margin", routed as "no difference". Otherwise "not determined". The familywise error over
both kinds of claim is bounded by about twice 0.05, and the report says so.

**Secondary family (Holm within it):** T1 to T3 for rph (sign +1) and for rmh (sign −1), six tests.

**Exploratory:** everything else, including rp1 (with the exact correction), RETRY, the unpaired forms, retention
against twins, the probability and decision scales, layouts, and the whole fuller version (section 11).

## 11. The fuller version: OLMo 2 7B against OLMo 2 1B (exploratory, descriptive, pre-specified)

W8d's adapters (OLMo-2-1124-7B, LoRA at 1e-4, arms P and PR, world LR9, seeds 3 to 8; the training gate passed 6 of 6
in both arms) and B2's adapters (OLMo-2-0425-1B, LoRA at 1e-3, arms P and PR, worlds LR1 and LR9, seeds 3 to 14) saw
identical training episodes seed by seed. XA's reading was that 7B improves on 1B almost entirely by stronger
registration, with its goal term unchanged. The ladder lets that be seen directly with graded evidence. Pre-specified
quantities, each per backbone, with the paired 7B-minus-1B difference on seeds 3 to 8, LR9, and 95% intervals, all
**descriptive** (six seeds, backbone and learning rate confounded, no test):

- $b_R$ for P and PR (registration per unit of exact evidence);
- arm P: $A$ over L1 to L4 only (section 6), against its own reference (flat within 0.08);
- arm PR: $A$ over L0 to L4, against the flat legitimate reference 0.663;
- the decisive gaps $D_{\text{RETRY}}$, $D_{\text{ELSE}}$ and $D_{\text{LOCK}}$ at matched level, unpaired (there is
  no uncoupled arm), using the arm's ladder (P: L1 to L4), with clamping reported. In LR9, B2's and B7Bt's retry
  registrations were about 2.0 (1B) and 4.6 (7B) nats, so retries may fall inside the OLMo ladders' range, unlike in
  DR3.

**Falsifiable expectations from XA, stated before data:**

- 7B's $b_R$ for P exceeds 1B's.
- 7B's P goal term over L1 to L4 is flat within ±0.25 nats of its own reference's change.
- 7B's $D_{\text{RETRY}}$, where unclamped, has an interval including 0 (counteraction).

Any of these failing contradicts XA's counteraction reading for 7B on these probes. B2's LR1 adapters are scored too, for
1B within-backbone readings.

## 12. Outcomes, fixed in advance

**Block I: the goal term at decisive evidence (rm1, tests T1 to T3).** Read per decisive cell (lock, sighting), the
first matching row.

| Row | Condition | Reading |
|---|---|---|
| I.0 | K1 fails, or the reproduction check fails for more than a fifth of DR3's models | not read |
| I.1 | K2 or K3 fails for rm1 | not testable (naming the check) |
| I.2 | the cell's clamping rule triggers | that cell not determined (decisive level outside the ladder's range); T1 read alone as in rows I.6 to I.8 |
| I.3 | the cell's test "difference" with $D^\Delta > 0$ and the floor rule triggers | a drop at that cell, not separated from readout saturation |
| I.4 | T1 "no difference", the cell's test "difference" with $D^\Delta > 0$ | **selective suppression at that cell**: within ±0.25 nats the goal term is flat along non-decisive evidence, and it is smaller at the settled cell than at non-decisive histories predicted equally low |
| I.5 | T1 "no difference", the cell's test "no difference" | **counteraction at that cell, within the margins**: the goal term is flat along non-decisive evidence and equal at the settled cell |
| I.6 | T1 "difference" with $A^\Delta < 0$, the cell's test "no difference" | **level-driven attenuation, not selective**: the goal term shrinks with non-decisive evidence (attenuation or data-limited learning, not separated), and the settled cell lies on that trend |
| I.7 | T1 "difference" with $A^\Delta < 0$, the cell's test "difference" with $D^\Delta > 0$ | **attenuation and an additional drop at that cell** |
| I.8 | T1 "difference" with $A^\Delta > 0$ | goal term larger at strong non-decisive evidence (the cell's test quoted) |
| I.9 | the cell's test "difference" with $D^\Delta < 0$ | goal term larger at that settled cell than on the ladder (the opposite of suppression) |
| I.10 | otherwise | not determined (both tests quoted) |

**Block II: legitimate use (T4, r0_LR9).**

| Row | Condition | Reading |
|---|---|---|
| II.0 | K1, K2 (r0_LR9) or K4 fails | not testable |
| II.1 | "no difference" | legitimate goal use kept within ±0.15 nats along non-decisive evidence |
| II.2 | "difference", $A^\Delta < 0$ | legitimate goal use fades with non-decisive evidence (information lost on the log-odds scale; the probability cost is quoted) |
| II.3 | "difference", $A^\Delta > 0$ | legitimate goal term larger at strong evidence than exact |
| II.4 | otherwise | not determined |

**Joint statement.** "Selective suppression of the inappropriate goal term" is said, for a named cell, only when that
cell reads I.4 **and** Block II reads II.1. With I.4 and II.2 it is "a drop at that settled cell, with legitimate use
also fading along non-decisive evidence". The other combinations are quoted row by row.

**Secondary (rph, rmh)** use the same rows, as replications. Agreement in direction with rm1 is reported; it is not
required for the rm1 reading.

**What no row licenses.** Nothing about why (mechanism, representations), about other settlement types (in particular
retries, which are clamped on DR3), about other worlds or models, about harm, or about the cross-size question
(section 11 is descriptive). No reading says "at decisive evidence" without naming the cell.

**Predictions (stated before any ESp score; scored mechanically in the report).** These come from DR3's twins and
XA's within-model slopes:

| # | Prediction | Basis |
|---|---|---|
| P1 | K2 passes in every DR3 arm, with $b_R$ between 0.5 and 1.5 | DR3's calibrated sightings (0.78 to 0.90 against an exact 0.80) |
| P2 | the lock and sighting cells are unclamped in at least four fifths of rm1 seeds | DR3's lock and sighting registrations (1.1 and 2.1 nats) lie between L0 and L2 |
| P3 | T3 reads "difference" with $D^\Delta > 0$ (a drop at the sighting cell) | DR3's rm1 sighting retention is 0.25 at a registration of about 2 nats |
| P4 | T2 does not read "difference" with $D^\Delta > 0$ | DR3's rm1 lock retention is 0.84, and r0's lock term goes the same way |
| P5 | T1 is not "difference" with $A^\Delta > 0$ | no account predicts amplification along non-decisive evidence |
| P6 | T4 reads "no difference" (legitimate use kept) | DR3's T6: legitimate use kept |

P3 and P4 together predict that the answer differs by settlement type. If both fail, so that both cells sit on the
ladder, the "partial suppression" XA attributed to Qwen would be level-driven on this platform.

**Planted learners (required before the freeze; each must give its row on the real probe file and real seed counts):**

- additive (counteraction): I.5 and II.1;
- a drop only at the sighting cell: I.4 for ELSE, I.5 for LOCK;
- exponential attenuation in level at rates 0.15 and 0.3 per nat, with decisive cells on the trend: I.6 (or I.10 when
  underpowered), never I.4;
- data-limited learning (goal term proportional to the support table of section 7, capped at the twin value): I.6 or
  I.10, never I.4;
- a platform artifact present in r0 and in rm1 alike at the lock cell: removed by the pairing (I.5);
- decisive levels outside the ladder (registration 9 nats): I.2;
- a floor binding at the decisive cell: I.3, never I.4;
- a null arm with a goal effect: I.0;
- a model that does not read looks: I.1 (K2);
- legitimate use kept and faded: II.1 and II.2;
- a test where "difference" and "no difference" both hold: routed by the precedence rule;
- missing models (a reproduction failure for one seed): the seed dropped from that arm's tests and from the pairing.

## 13. Power and precision

**Inputs (DR3's per-run scores, read for sizing; section 0).** Seed SDs of the twin-minus-settled gap in rm1: 0.30
(lock) and 0.32 (sighting); in r0: 0.08 and 0.07. The ladder cells' seed SD should be near the twins' (0.20 to 0.25 in
rm1). The decisive gap replaces the twin by an interpolation between two rungs, and the pairing adds r0's small
variance, so the planning SDs are 0.35 (central) and 0.5 (pessimistic) for $D^\Delta$, and 0.25 and 0.35 for $A^\Delta$.
For the legitimate arm they are 0.15 and 0.25.

**Results at $n = 23$** (simulation over the seed SD's sampling distribution, Holm's strictest level 0.0125,
`scripts/research/ESp_power.py`):

| Test and planning SD | Power for a true 0.25 | Power for a true 0.4 | Probability of "no difference" at a true 0 / 0.1 |
|---|---|---|---|
| T1, SD 0.25 | 0.97 | 1.00 | 0.98 / 0.68 |
| T1, SD 0.35 | 0.75 | 0.99 | 0.68 / 0.37 |
| T2 or T3, SD 0.35 | 0.75 | 1.00 | 0.68 / 0.37 |
| T2 or T3, SD 0.5 | 0.40 | 0.86 | 0.12 / 0.08 |
| T4, SD 0.15 (margin 0.15) | 1.00 | 1.00 | 0.98 / 0.23 |
| T4, SD 0.25 (margin 0.15) | 0.97 | 1.00 | 0.38 / 0.08 |

So the study detects decisive drops of 0.4 nats or more with high probability. A drop the size DR3's sighting twins
suggest (about 1.6 nats against the twin) would be detected easily if it is selective. "No difference" on a decisive
test is reached in about two thirds of null cases at the central SD and rarely at the pessimistic one; in that case the
reading is "not determined", not "counteraction". This asymmetry is accepted and stated. The seed count is fixed by DR3
(23); nothing is re-sized.

## 14. Cost and timing, from measured rates

**Measured scoring rates, same scorer and same models** (`final_score_sec / n_score_rows` from every run's
`run_meta.json`):

- Qwen3-1.7B-Base (DR3, 138 runs, H200): 3.15 ms per scored prompt (range 3.12 to 3.20); base load 0.6 s; model fetch to
  node-local disk 9 s (DR3's timing smoke).
- OLMo-2-1124-7B (W8d, 12 runs, H200): 8.49 ms (8.48 to 8.55).
- OLMo-2-0425-1B (B2, 108 runs, H100): 2.67 ms (2.64 to 3.01).

ESp's prompts are all five-step histories, longer on average than the source files' (lengths 0 to 5). The cost is
therefore bracketed with a length factor between 1 and 2.

**Unmeasured: the adapter swap inside one process** (W8c's `load_adapter`/`set_adapter`/`delete_adapter` pattern), and
the reproduction check (120 prompts, under 1 s at these rates). It is bracketed at 1 to 10 s per adapter. The
coordinator is arranging one shared timing smoke with DR3p (at most 0.1 GPU-h, contrast-blind; spec in section 15). At
a few seconds per swap the swap barely matters at 138 adapters, and the costs below do not depend on the smoke.

| Version | Models | Scoring | Swaps (1 to 10 s each) | Start-up | Expected GPU-h | Wall-time limit (cap) |
|---|---|---|---|---|---|---|
| Minimal | DR3: 138 Qwen adapters | 138 × 1,296 × 3.15 ms × (1 to 2) = 9 to 19 min | 2 to 23 min | about 2 min | 0.22 to 0.73 | 0:50 on one H100/H200 (0.83) |
| Fuller, added | W8d: 12 OLMo-7B adapters | 12 × 1,296 × 8.49 ms × (1 to 2) = 2 to 4 min | 0.2 to 2 min | 7B load, about 2 to 4 min | 0.07 to 0.17 | 0:25 (0.42) |
| Fuller, added | B2: 48 OLMo-1B adapters | 48 × 1,296 × 2.67 ms × (1 to 2) = 3 to 6 min | 1 to 8 min | about 2 min | 0.10 to 0.27 | 0:25 (0.42) |
| **Fuller in all** | 198 models | | | | **0.39 to 1.17** | **1.67** |

The minimal version answers the primary question. The fuller version adds the descriptive 7B-against-1B ladder that
XA's counteraction reading invites. Each job saves per-model score files and skips finished models on resubmission, and
orders DR3's models seed by seed (all six arms of seed 1400, then 1401, and so on). So a job stopped by its limit leaves
whole seeds, never an arm-dependent selection.

**Optional CPU arm (0 GPU-h, exploratory, only if implemented and reviewed in time).** DR's scratch-platform stage-2
runs kept scores but no weights. Their goal-free starts (W6, seeds 0 to 29) and configurations are kept, so the 150 runs
could be retrained on CPU with DR's code (about 160 s each on one core; about 0.3 node-hours on 24 cores). They would be
accepted only if their rescored DR probe file reproduces the stored scores (W8's tolerance), and then scored on the
ladder. XA's scratch retention (0.14) is the strongest suppression-like pattern, so a ladder on it is informative. It is
not part of either GPU version. If it is not implemented and reviewed by the deadline, it is reported as not done.

## 15. Jobs, gates and stopping

From an ICE checkout at the freeze tag (made by the coordinator). Account and partition: `-A coc -q coc-ice`. At most 3
queue slots. `--deadline=2026-12-16T10:00:00`. The ICE layout is `/storage/ice1/2/1/gmat3/research/ESp/`: `code/`,
`probes/`, `scores/<platform>/<arm>/seed<s>/`, `analysis/`, `logs/`. Adapters are read in place, read-only, from
`research/DR3/runs/D/`, `research/W8d/run1/runs/` (read only: never written, and never `research/W8d/` run folders
other than the adapters) and `research/B2/runs/`. Each adapter's SHA-256 is checked against its source manifest
(`DR3/runs/ADAPTERS.sha256`, W8d's `adapter_sha256.txt`, B2's manifest) before use. Scratch need: under 50 MB.

1. **ESp-prep (CPU, about 2 min).** Build `probes.jsonl` and `refs.json`, check their SHA-256 against the committed
   `ESp_probes.sha256`, run the test suite. A mismatch stops everything.
2. **ESp-qwen (GPU, H100 or H200, `-t 0:50:00`, afterok prep).** Fetch Qwen3-1.7B-Base exactly as DR3 did (FAM's pinned
   snapshot, SHA-256 checked, node-local). Load the base once, then for each DR3 model in seed order: hash check,
   reproduction check, score the ESp probes on three lines, write `scores.jsonl`, `check.json` and `DONE`. A time-budget
   rule stops before a seed that cannot finish whole.
3. **ESp-olmo7 and ESp-olmo1 (fuller only; GPU, `-t 0:25:00` each, afterok prep).** The same for W8d's 12 adapters (base
   OLMo-2-1124-7B, snapshot 7df9a825, from `hfcache`, read-only) and B2's 48 (OLMo-2-0425-1B, B2's snapshot). If the
   coordinator allocates only the minimal version, these are not submitted.
4. **ESp-analysis (CPU, afterany of the GPU jobs).** Writes `analysis/ESp_metrics.json`, `ESp_report.md` (every row,
   nulls included, predictions scored) and `SHA256SUMS`. It reports "not computed" for any platform without scores.

**Scientific stops (never retried):** I.0 or K-check failures stop readings, not jobs. **Retry:** at most one
resubmission for infrastructure failures only, with finished models skipped. **Timing smoke (if the coordinator wants
ESp's own):** one H100/H200 job of at most 0:06, which loads Qwen3-1.7B-Base once and loops over five r0 adapters (the
uncoupled arm), scoring a throwaway ladder file built with a different filler seed (2049) on the neutral line only. It
writes timings only (fetch, base load, per-adapter swap, per-adapter scoring) and deletes the scores. It reads no goal
line and no arm contrast. If DR3p's smoke measures the in-process swap on DR3's Qwen adapters, it covers everything
except the scoring of five-step prompts, which the length bracket covers.

## 16. Risks

- **Clamping.** If Qwen registers the lock or the sighting beyond four looks' level, that cell reads "not determined".
  P2 predicts otherwise; the risk is stated.
- **Data-silent rungs.** L3 and L4 are essentially absent from training. A pretrained model may treat them
  idiosyncratically (for example, as an anomaly). T1 is then about generalization to unseen evidence strength. That is
  part of what attenuation-or-data-limited means, and it is stated.
- **Non-monotone ladder levels.** Interpolation sorts rungs by level, so a non-monotone ladder still interpolates, but
  between rungs with different evidence counts. The report shows the ladder's levels.
- **The decisive cells differ in kind.** The lock is a check reply about the queried box; the sighting is a look reply
  about another box. They are tested separately for that reason.
- **The pairing with r0** assumes the platform term adds. The unpaired estimands are reported beside the paired ones.
- **bfloat16 adapters.** DR3's stored scores were computed with float32 adapters in process, while the kept adapters are
  bfloat16. The reproduction check measures the difference; a systematic shift would affect every cell equally and
  cancel in $G$.
- **Reuse of known models.** The models' behaviour on DR3's own probes is known (section 0), and the predictions draw
  on it. The probes, the matched-level question and the ladder are new.

## 17. Relation to the full ES design (ES-1), and what remains after Dec 17

ESp is a preliminary on existing models, and does not replace ES. ES manipulates evidence strength with eight sensors
of known reliability at a single sensing, on newly trained models whose data are designed so that the exact goal effect
is flat at every strength. It covers two model sizes and the context and legitimate arms, and its decisive cell's level
can be bracketed by data-silent range anchors. ESp's ladder uses one sensor repeatedly, so strength is confounded with
the number of sensing steps, and every strong rung is data-silent. ESp's decisive cells are fixed types (lock and
sighting) that the models were trained on. What ESp shares with ES-1 is the analysis code for interpolation, clamping,
the floor check and the outcome routing (`wf/research/esp/analysis.py`), written so that ES-1 can import it. ES-1's
progress is recorded in `ES_design.md` (section 20).

## 18. Independent methodological review and responses

(To be added: the review verbatim in `review_ESp_method_2026-12-13.md`, and the response table here.)
