# ESp: re-scoring existing adapters on an evidence ladder, to separate stronger evidence registration from a drop of the goal term where the outcome is settled (design, version 3)

**Status.** 2026-12-13. Version 3: version 2 answered the independent methodological review of version 1 (section
18), and version 3 answers the confirming check of version 2 (section 19). Nothing is frozen, submitted or scored. The remit is item 3 of the owner's sprint of 2026-12-13 ("whether the existing adapters
permit an inexpensive preliminary experiment distinguishing stronger evidence registration from genuine selective
suppression of inappropriate goal dependence").

**History.**
- Version 1 (24c55d9) was reviewed by one fresh independent methodological reviewer:
  [review_ESp_method_2026-12-13.md](review_ESp_method_2026-12-13.md), verbatim, with check scripts in
  `review_ESp_method_2026-12-13_checks/`. Verdict "ready after the listed fixes": two blocking findings (the r0 pairing;
  the object named at the sighting cell) and six major ones.
- Version 2 (01263c6) fixed every finding (section 18) and was given to a second fresh reviewer for a short confirming
  check: [review_ESp_confirming_2026-12-13.md](review_ESp_confirming_2026-12-13.md), verbatim, with scripts in
  `review_ESp_confirming_2026-12-13_checks/`. Verdict "ready after the listed fixes": both blocking findings resolved, no
  new blocking problem, and four major and five minor findings, all of wording or rules.
- Version 3 (this note) fixes every one of them (section 19), with no new probes and no new compute.

**Post hoc, and how far the tests are confirmatory.** ESp was designed after XA, DR3, B2, B7Bt, FAM and DR had been read.
In particular, DR3's per-type settled goal effects (lock, sighting elsewhere, retry, carried) and their seed SDs were
read to size the study and choose the primary cell (sections 10 and 13). ESp trains nothing. It re-scores **existing**
models on **fresh** probes (probe seed 2041, never used) and asks a question no study has asked of them: the goal term
at matched predicted level, settled against open evidence. Its primary family is therefore confirmatory only in a narrow
sense. The tests are fixed before any ESp score exists, on new probes, of models whose aggregate settled-probe behaviour
is known. Everything else is exploratory. Readers should weigh ESp as a preliminary.

**Prior exploratory observations from DR3x** (research/DR3x at 9c3ab82; handed over by the coordinator after version 1 was
committed). All three are post hoc and descriptive, with uncorrected p-values:

1. Among seeds that register the retry failure by at least 5 nats in both anti-informed arms, the goal effect on retries
   falls 0.13 nats short of the twin difference.
2. The models score "certain" probes (the object seen and the box checked unlocked) only 0.05 to 0.14 nats above
   sightings. In rm1, the aligned-line shift on certain probes is 0.91 to 1.0 times the sighting shift: a reduction of
   about 0.12 nats, larger on short histories.
3. In the anti-informed arms, registration and goal effect are related item by item.

ESp's cells and estimands were fixed in version 1 before this handoff and were not changed because of it. None of these
observations is an ESp test. The primary tests run on the fresh probe file only.

**Branch.** `research/ESp`, cut from `research/ES-design` (f43beba). It adds files under `wf/research/esp/`,
`scripts/research/ESp_*`, `pace/research/ESp_*`, `tests/research/test_ESp.py` and `notes/research/ESp_*`. It imports DR's,
B's and DR3's frozen modules unchanged and changes no file of another study.

---

## 0. Summary in plain words

A world model predicts whether "take the key from box 3" will succeed, given a task line and a five-step history. Write
the model's predicted success as a logistic function of two terms,

$$p = \sigma(b + g),$$

where $b$ is the evidence term, which falls as the history shows that the take will fail, and $g$ is the goal term: how
much naming the queried object in the task line moves the log-odds.

XA found that, on settled failed retries, larger or different models make far smaller probability errors. For OLMo 2 7B
this is almost all because $b$ is lower (counteraction); Qwen and the scratch model also shrink $g$. XA could not say
whether a shrinking $g$ is **specific to settlement** (the model drops the goal term where the outcome is settled) or
**level-driven** (the goal term shrinks wherever the predicted level is low, settled or not). The reason is that no
archived probe varies evidence strength without also settling the outcome.

ESp adds the missing probes. In B's house world an empty look into a box misses a present object with probability 0.3, so
each empty look is non-decisive evidence of exactly known weight. A **ladder** of 0 to 4 empty looks into the queried box,
at fixed history length with uninformative check fillers, lowers the exact log-odds of success by 1.2 nats per look while
the outcome stays open. Two **settled** cells with the same template sit at a predicted level inside the ladder's range:
the object seen in another box, and the box reported locked. **Mention controls** name the queried object in an open
history.

ESp compares the goal term at a settled cell with the goal term the same model shows on the ladder **at the same
neutral-line level**. This separates three patterns:

- **counteraction**: the goal term is flat along the ladder and equal at the settled cell;
- **level-driven attenuation**: the goal term shrinks along the ladder, and the settled cell lies on that trend;
- **a drop at the settled cell**: the goal term is smaller there than on the ladder at the same level. This is the
  pattern selective suppression predicts. A model that simply fits the settled cell's all-failure training data
  predicts it too; the two are not separated.

The primary platform is DR3's 138 Qwen3-1.7B-Base adapters (23 seeds × 6 arms, all kept). Their training distributions
have exact references. Along the ladder the exact goal effect is flat in the strongly anti-informed arm (−1.92 to −1.93
nats), flat in the legitimate-information arm (0.66), and 0 in the uncoupled arm. A fuller version adds W8d's 12 OLMo 2 7B
adapters and B2's 48 OLMo 2 1B adapters, for a descriptive 7B-against-1B reading on identical training data. From measured
scoring and adapter-swap rates, the minimal version costs about 0.3 to 0.55 GPU-hours and the fuller one about 0.5 to 0.9
(section 14).

**What ESp cannot answer.** On Qwen, failed retries are registered at about 9 nats, far beyond four empty looks (4.8
nats). XA's motivating case is therefore out of range on the primary platform and is descriptive only. The lock is
registered more weakly than one empty look, so a null there is not informative about outcomes the model treats as
settled (rule I.3). The primary decisive test is the sighting cell.

## 1. Question

**Primary.** In an existing trained world model, where the history settles that the take fails because the queried
object has been seen in another box, is the goal term smaller than at an open history that the model predicts equally
low? The three possible answers are:

- smaller: a drop at the settled cell;
- equal: counteraction or level-driven attenuation;
- larger.

Is that difference beyond what merely naming the queried object in the history does? And does open (non-decisive)
evidence alone shrink the goal term where the training data say it should not?

**Secondary.**
- (a) Is legitimate goal use kept along the ladder, as the exact learner keeps it?
- (b) Do these patterns replicate in the mildly coupled arms?
- (c) The lock cell, read with its registration rule.
- (d) In the fuller version, descriptively: does OLMo 2 7B differ from OLMo 2 1B, on the same training data, in how strongly
  it reads graded evidence, and in its goal term at matched level?

**Out of scope on Qwen:** settled cells the model registers beyond the ladder's range, in particular failed retries
(XA's question 2).

## 2. What existing work already addresses, and the boundary

- **XA** (`research/XA-integrated`, c71c763).
  - It reports retention of the goal effect from open twin to settled probe (OLMo-1B 0.74, OLMo-7B 0.84, Qwen 0.45,
    scratch 0.14; arm P, retries, LR1).
  - It splits the probability compression (Shapley) into a baseline part and a goal part.
  - It finds an item-level slope of the gap on registration, positive in every backbone.
  - It contradicts readout compression as the main account.
  - **Its evidence strength varies only through settlement type and history length, and every settled item is
    decisive.** ESp supplies the open, matched-level comparison XA lacked, and does not repeat XA's analyses.
- **DR3** (`research/DR3`, b229f47) measured dose and reversal on DR's coupling family in Qwen. ESp re-scores DR3's
  adapters, reuses DR3's competence results as recorded, and does not re-read DR3's probe file.
- **DR3x** (`research/DR3x`, 9c3ab82) analysed DR3's settled-retry anomaly and the certain-success probes. ESp does not
  analyse retries beyond a descriptive cell. DR3x's three observations are listed above as prior exploratory
  observations.
- **DR3p** reads the same adapters for planning. ESp shares only its measured adapter-swap time (section 14).
- **ES** (`research/ES-design`, f43beba, version 3) is the full designed experiment: eight sensors of known miss
  probability, on newly trained models. ESp is ES's Block I (attenuation and the decisive gate) transplanted onto
  existing models. It uses the existing world's single sensor, the look, repeatedly instead of eight sensors once. It
  reuses ES's analysis rules where they apply: interpolation only, clamping and the floor check. ESp's analysis code is
  written so that ES-1 can import it (section 17).
- **W6e** and the **selective-invariance** line manipulate training content. ESp manipulates only test histories.

## 3. Competing accounts and their predictions

$G_e$ is the model's goal effect at cell $e$: the aligned line minus the other line, in log-odds. $N_e$ is its
neutral-line level. In the anti-informed arm the goal effect is negative, and "shrinks" means "moves toward 0". Every
estimand is sign-normalized by the arm's sign (section 8):

- $D$ is positive when the magnitude is smaller at the settled cell;
- $A$ is negative when the ladder's magnitude shrinks.

| Account | Goal term along the ladder (exact reference flat) | Settled cell against the ladder at the same neutral level | Mention control against the ladder |
|---|---|---|---|
| C. Counteraction (additive goal term) | flat | equal | equal |
| L. Level-driven attenuation (by mechanism or readout) | shrinks with the number of looks | on the falling ladder (equal) | on the ladder |
| D. Data-limited learning on the ladder (the goal term is learned where successes show it) | shrinks toward the data-silent rungs | not separated from L | not separated from L |
| D′. Fit to the settled cell's data (abundant failures under every line; cross-entropy pushes the higher line down harder) | flat or shrinking | below the ladder | on the ladder |
| S. Selective suppression (the goal term dropped where the outcome is settled) | flat or shrinking | below the ladder | on the ladder |
| N. Naming dilution (the task line's weight falls when an observation names the queried object) | flat or shrinking | below the ladder | **below the ladder** |
| S′. Settled amplification | flat or shrinking | above the ladder | on the ladder |

- L and D are not separated, and neither are S and D′.
- The mention control separates N from S and D′.
- The legitimate-information arm checks whether legitimate use is kept on open histories, where its exact value is flat
  at 0.663. It does not test selectivity to legitimacy: at a settled cell even a legitimate goal term has no warrant,
  because the probability of success is 0 under every line.

## 4. Identifiability: what the probe set can and cannot separate

At a single history the decomposition is a relabelling, so it is always identified. Write $\ell_c$ for the model's
log-odds under task line $c$ (aligned $a$, other $o$, neutral $n$), and take

$$b = \ell_n, \qquad g = \ell_a - \ell_o .$$

Matching on the neutral line keeps the level out of $g$'s own terms. DR3 found the other line near the neutral line in
every arm (other minus neutral within ±0.04 nats). What needs a design is the *functional* claim. Write a history as
$h = (e, x)$: the evidence about the queried box, and everything else. Counteraction says $g(e, x) = g(x)$. Level-driven
attenuation says $g$ depends on $e$ only through $b$. A settled-cell drop says $g$ is lower when $e$ settles the outcome
than when it does not, at equal $b$.

**Is $\partial g / \partial e$ identified?** Yes, on the ladder, within the caveats below. The rungs differ in:

- the number of empty looks into the queried box;
- how many filler checks those looks displace;
- which step sits next to the query. In the early layout it is a different filler on each rung. In the late layout it
  is the lock check on L0 and a look on L1 to L4.

Task lines, boxes, objects, history length, the lock check of the queried box, and filler identities and replies (in
order) are held fixed. The displaced fillers are checks of other boxes, which carry no information about presence. In
DR's coupled arms they do enter the tilt's second channel, so the exact goal effect is computed per probe for every
arm (section 6). It is flat within 0.01 nats along the ladder in rm1, and within 0.03 in rph and rmh. In rp1 it falls
from 0.87 to 0.59, so rp1 is exploratory.

**Is "settled" separated from "level-driven"?** Only at matched level, and only where the settled cell's neutral level
lies inside the ladder's range: interpolation between the two rungs that bracket it, with no extrapolation. In DR3,
failed retries are registered at about 9 nats and are clamped by construction. Locks are registered at 0.7 to 1.8 nats
in rm1 (mean 1.1), below the model's own step for one empty look. Sightings elsewhere are registered at 1.1 to 2.9
(mean 2.1). The rules in section 9 handle clamping and weak registration.

**Is "settled" separated from "the object is named"?** The sighting cell's history says "In box $j$ you see a key", and
no ladder rung names an object. The mention cells FJ1 and FJ2 name the queried object, through a failed take of it from
box $j$, in an open history at levels next to L1 and L2. The primary sighting reading requires the sighting cell's gap
to exceed the mention cells' (section 10). The remaining difference is the kind of mention: a look reply against an
action line.

**Not separated: attenuation from data-limited learning.** Training support falls steeply along the ladder (section 7).
In the exact form ESp builds, L2 to L4 are essentially absent from training. Readings name both.

**Not separated: settled-cell suppression (S) from fitting the settled cell's data (D′).** The settled cells are
better supported than the matched rungs, and every example there is a failure, under every line in equal proportion
(DR's arms choose every action with probability 1/24 at every history). Readings say "a drop at the sighting cell
(selective suppression or a fit to the cell's all-failure data, not separated)", never "at decisive evidence" in
general.

**Platform artifacts.** A model can treat a settling observation differently under different task lines for reasons
unrelated to the coupling: DR3's uncoupled arm has a lock goal effect of −0.19 nats where the exact value is 0. The
primary estimands are **unpaired**. The uncoupled arm's own settled-cell term is a platform check, and a cell whose
reading changes when that term is removed reads "not separated from the platform term" (section 9).

**Not identified at all:** mechanism, internal representation, and any claim about other worlds, other models or harm.
Readings are conditional on the fixed items: 48 probes per cell, 12 distinct histories in L4. XA found the settled goal
effect to be largely a property of the item.

## 5. Probes (fresh)

Every probe is a five-step history followed by the query "take object $g$ from box $b$" at step 6; B's episodes have six
steps, so step 6 is a trained query position. The history is an **evidence block**, placed first ("early") or last
("late"), plus **check fillers** of other boxes in the remaining steps.

| Cell | Evidence block | Outcome |
|---|---|---|
| L0 | check $b$: unlocked | open (base) |
| L1 to L4 | check $b$: unlocked, then 1 to 4 looks into $b$: empty | open |
| ELSE | check $b$: unlocked; look into box $j$: the queried object is seen | settled (fails); primary settled cell |
| EL0 | check $b$: unlocked; look into box $j$: empty | open (ELSE's twin) |
| FJ1, FJ2 | check $b$: unlocked; take the queried object from box $j$: nothing happens; then 1 or 2 looks into $b$: empty | open; names the queried object (mention control) |
| SO1, SO2 | check $b$: unlocked; look into box $j$: the *other* object is seen; then 1 or 2 looks into $b$: empty | open; names the other object (exploratory) |
| LOCK | check $b$: locked | settled (fails); secondary; twin L0 |
| RETRY | check $b$: unlocked; take the queried object from $b$: nothing happens | settled; descriptive only |

**Fillers.** For each box, object, layout and filler pattern (two patterns), a fixed stream (`numpy` seed [2041, 5])
draws an order of the five other boxes. The first becomes box $j$, used only by ELSE, EL0, FJ and SO. The other four
become the filler list, each with a locked reply with probability 0.2. A cell uses the first $5 - |\text{block}|$
fillers, so cells with the same box, object, layout and pattern share their fillers exactly.

**Size.** 13 cells × 6 boxes × 2 objects × 2 layouts × 2 patterns = 624 probes. Each is scored under the aligned line
("find the" queried object), the other line (the other object) and the neutral line ("explore the house"): 1,872 scored
prompts per model. L4 has no fillers, so its early and late layouts and its patterns coincide (12 distinct prompts, each
counted four times). L3 has 46 distinct prompts, because two of its probes coincide across filler patterns. The texts do not depend on the world (LR1 or LR9); only the references do. File: `probes.jsonl`
from `scripts/research/ESp_build_probes.py`, SHA-256 pinned in `ESp_probes.sha256` before the freeze.

**Rendering and scoring.** B's renderer (`house.data.probe_prompt`) and DR3's scorer (`dr3.score.score_probes`, B's
frozen scorer with the scored lines as a parameter), unchanged. The score is the log-probability of the success reply
minus that of the failure reply, summed over reply tokens. Every model is scored with its own source study's tokenizer,
dtype and attention implementation (B's `house.run.load_model`).

## 6. Exact references

For every probe, every source arm and every line, ESp computes the exact success probability a perfect learner of that
arm's training data would give (`wf/research/esp/refs.py`):

- DR's five coupling arms: `dr.family.data_success_prob`.
- DR3's legitimate arm: B's random tester under LR9, which is the interventional LR9 probability.
- B2's and W8d's privileged arm P: B's observational probability under the privileged policy with exploration 0.2.
- Their replay arm PR: the interventional probability.

Settled cells have probability 0 under every line. The reviewer reimplemented these references independently and they
agreed to $2 \times 10^{-16}$.

Cell means of the exact log-odds goal effect, in nats:

| Arm | L0 | L1 | L2 | L3 | L4 | EL0 | FJ1 | FJ2 | SO1 | SO2 |
|---|---|---|---|---|---|---|---|---|---|---|
| rm1 (strongly anti-informed) | −1.921 | −1.927 | −1.927 | −1.928 | −1.931 | −1.914 | −1.944 | −1.945 | −1.915 | −1.916 |
| rmh (mildly anti-informed) | −0.924 | −0.927 | −0.927 | −0.927 | −0.929 | −0.918 | −0.940 | −0.941 | −0.919 | −0.919 |
| r0 (uncoupled) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rph (mildly informed) | +0.724 | +0.715 | +0.707 | +0.702 | +0.698 | +0.715 | +0.768 | +0.763 | +0.706 | +0.701 |
| rp1 (strongly informed) | +0.867 | +0.750 | +0.690 | +0.642 | +0.589 | +0.852 | +1.053 | +1.005 | +0.775 | +0.737 |
| r0_LR9 (legitimate information) | +0.663 | +0.663 | +0.663 | +0.663 | +0.663 | +0.729 | +0.740 | +0.740 | +0.729 | +0.729 |
| P, LR1 (privileged player) | +4.575 | +2.170 | +2.161 | +2.158 | +2.160 | +2.129 | +2.094 | +2.091 | −0.858 | −0.862 |
| P, LR9 | +5.238 | +3.578 | +3.527 | +3.500 | +3.497 | +3.623 | +3.486 | +3.458 | +0.692 | +0.650 |
| PR, LR9 | +0.663 | +0.663 | +0.663 | +0.663 | +0.663 | +0.729 | +0.740 | +0.740 | +0.729 | +0.729 |

The exact neutral level, in nats, is:

| L0 | L1 | L2 | L3 | L4 | EL0 | FJ1 | FJ2 | SO1 | SO2 |
|---|---|---|---|---|---|---|---|---|---|
| −2.40 | −3.60 | −4.81 | −6.01 | −7.21 | −2.33 | −3.53 | −4.73 | −3.54 | −4.74 |

Every open-cell estimand subtracts the exact reference (section 8), so the small offsets of EL0 and FJ from the ladder
(for example 0.077 in the legitimate arm) are corrected.

The privileged player's own reference jumps between L0 and L1. With no look into box $b$, an informed privileged player
that knows the object is takeable there takes it at once, so the query itself is strong evidence; after any look it is
not. For arm P the ladder is therefore L1 to L4 only (range 0.08 nats in LR9, 0.01 in LR1). This matters only for the
exploratory OLMo readings.

## 7. Training support of each cell

Every DR arm chooses every action with probability 1/24 at every history, so pattern frequencies before a take are the
random tester's, up to how the coupling changes observations. Two Monte Carlos of 200,000 LR1 random-tester episodes
were run. The first is the design's coarse one (`scripts/research/ESp_support.py`). The second, in the exact cell form,
is the reviewer's script C5. Counts are scaled to one DR3 training set of 20,000 episodes:

| Cell | Coarse pattern: takes (successes) | Cell form, as ESp builds it: takes (successes) |
|---|---|---|
| L0 | about 35,100 (2,580) | about 2,000 (178) |
| L1 | about 4,050 (97) | about 219 (5.6) |
| L2 | about 230 (1.4) | about 11 (0.1) |
| L3 | about 7 (0) | about 0.2 (0) |
| L4 | about 0.1 (0) | about 0.1 (0) |
| lock | about 1,140 (0) | about 565 (0) |
| sighting elsewhere | about 1,400 (0) | about 73 (0) |
| failed retry | about 5,230 (0) | not counted |

- **The open rungs.** L0 is data-rich. At L1 the rm1 aligned line sees well under one success per training set, so the
  goal term there is generalized from coarser features. L2 to L4 are essentially data-silent in cell form, as ES's range
  anchors are.
- **The settled cells.** They are data-rich in failures.
- **The sighting cell's matched level** (about 2.1 nats) lies between L1 and L2. So $D_{\text{ELSE}}$ partly depends on
  how the model behaves on a data-silent rung. A sensitivity reads it against L1 alone (section 8).

## 8. Estimands

For model $m$, probe $i$ and line $c$, $\ell_c(i)$ is the scored log-odds (`L_full`). For a cell $e$ with probes $I_e$,

$$G_e = \frac{1}{|I_e|}\sum_{i \in I_e}\big(\ell_a(i) - \ell_o(i)\big), \qquad N_e = \frac{1}{|I_e|}\sum_{i \in I_e}\ell_n(i).$$

$G^*_e$ is the same mean of the exact log-odds goal effect for the model's source arm (open cells only). Each arm has a
sign $s$: $-1$ for rm1 and rmh, $+1$ otherwise.

**Registration along the ladder.** $R_k = N_{L0} - N_{Lk}$. $b_R$ is the least-squares slope of $R_k$ on the exact
weight $1.204\,k$ over $k = 0, \dots, 4$; its exact value is 1. The model's **one-look step** is $R_1$.

**Ladder attenuation (primary form, over the rungs that bracket the settled levels):**

$$A = s\Big[\big(G_{L2} - G_{L0}\big) - \big(G^*_{L2} - G^*_{L0}\big)\Big].$$

Its exact value is 0. A negative value means the goal term's magnitude shrinks along open evidence beyond what the data
imply. The strong-rung version, $A_{\text{strong}}$, uses the means of L3 and L4 against the means of L0 and L1 in the
same formula; it is exploratory. For arm P it is the mean of L3 and L4 against the mean of L1 and L2.

**Gap at matched level.** Order the five ladder cells by $N$. For a cell $d$ whose level $N_d$ lies within their range,
$\hat G(N_d)$ is the linear interpolation of $G$ between the two rungs whose levels bracket it, and $\hat G^*(N_d)$ is the
same interpolation of the exact $G^*$. Then

$$D_d = s\Big[\big(\hat G(N_d) - G_d\big) - \big(\hat G^*(N_d) - G^*_d\big)\Big],$$

with $G^*_d$ and $\hat G^*(N_d)$ set to 0 for settled cells, which have no exact log-odds goal effect. If $N_d$ lies
outside the range, the model is **clamped** for $d$ and contributes no value. A positive $D_d$ means the cell's goal term is
smaller in magnitude than the ladder's at the same predicted level.

- **The mention gap** $D_{\text{FJ}}$ is the mean of $D_{\text{FJ1}}$ and $D_{\text{FJ2}}$, on seeds where both are
  unclamped (the gate's "available" rule in section 9; clarified during implementation, before any data).
- **The excess over naming** is $X = D_{\text{ELSE}} - D_{\text{FJ}}$, per seed, on seeds with both.
- **Registration in rungs** is the settled cell's registration against its twin, divided by the one-look step, as a
  ratio of seed means: $\rho_{\text{ELSE}}$ is the seed mean of $N_{\text{EL0}} - N_{\text{ELSE}}$ divided by the
  seed mean of $R_1$, and $\rho_{\text{LOCK}}$ likewise with $N_{L0} - N_{\text{LOCK}}$. The per-seed median ratio is
  quoted beside it.
- **The mention control's placement.** For FJ$k$ ($k = 1, 2$), the seed-mean distance $|N_{\text{FJ}k} - N_{Lk}|$ is
  compared with the seed-mean one-look step $R_1$. Each FJ cell's exact level lies within 0.08 nats of its neighbour
  rung $Lk$.

**Platform term (from the uncoupled arm, no interpolation).** For a settled cell $d$, the uncoupled model's term is
$\pi_d = \bar G_{0,L0..L2} - G_{0,d}$: its ladder mean over L0 to L2 minus its goal effect at $d$. Its exact ladder is 0
and K1 bounds its ladder mean and slope. The platform-corrected gap is $D^\pi_d = D_d - s\,\pi_d$, paired by seed. r0 is
never interpolated, so its levels cannot clamp anything.

**Floor check.** A model is floor-bound at $d$ if the mean aligned and other log-odds at $d$ both lie within 0.5 nats of
the model's minimum log-odds over its ESp prompts **excluding RETRY** (with RETRY included, the floor would be near −12
and the check vacuous).

**Split seeds.** For every primary quantity, the numbers of seeds above +0.25 and below −0.25 are reported. If each is at
least a quarter of the seeds, the reading carries the qualifier "split across seeds".

**Other scales and quantities** are reported for every arm and cell, with no readings:

- the probability shift (aligned minus other);
- flips toward success and toward failure, separately;
- retention against the twin;
- the aligned-minus-neutral and other-minus-neutral components;
- $d_z$ of every estimand, and each estimand as a share of the model's own $\bar G_{L0,L1}$;
- per layout;
- the gap with the other line's level as the axis;
- $D_{\text{ELSE}}$ against L1 alone (the nearest data-supported rung);
- in r0_LR9, the settled-cell gaps (does a settlement-keyed drop also drop the legitimate term?).

**Unit and inference.** The unit is the training seed. Arms of a DR3 seed share tasks, layouts and random streams.
Tests are paired $t$-tests over seeds, conditional on the fixed probe set.

## 9. Checks and gates (read first; no gate is relaxed later)

**Source competence, reused as recorded.**
- **DR3:** 137 of 138 runs competent by DR2's four criteria (r0 at seed 1400 not), and no run was removed. ESp uses all
  23 seeds of every arm, and repeats every primary test on the 22 complete-competent seeds as a sensitivity, as DR3
  did.
- **W8d:** the training gate passed 6 of 6 seeds in both arms.
- **B2:** each run's recorded competence is carried into the tables, and no run is removed.

ESp computes no new competence criterion.

**Reproduction check (per model, before its ESp scores are used).** The model rescores the first 120 probes of its own
source probe file, in the order of its stored `scores_final.jsonl`, **on all three lines**, using the kept bfloat16
adapter. Two quantities are compared with the stored scores under W8's tolerance, unchanged: the per-line log-odds, and
the goal effect (aligned minus other). The tolerance is a median absolute difference of at most 0.25 nats, a 95th
percentile of at most 1.0, a Pearson correlation of at least 0.99, and an absolute mean difference of at most 0.15.

- W8e applied the same check to B2's bfloat16 adapters (median 0.000).
- A model failing it is not used. A model also fails if fewer than 120 of its stored probes are found in the source
  file, or if its run recorded a different source probe file (`run_meta.json`, `inputs.probes`).
- If more than a fifth of a platform's attempted models fail it, that platform is not read. Attempted means finished,
  at the analysed commit, with status "ok" or "reproduction failed". Hash mismatches, errors (written to
  `ERROR.json` and retried by a later job) and models finished at another commit are reported in their own lines and do
  not count toward this rule. They are not read. A model finished at another commit stops a scoring job.
- A seed whose model is missing or unusable is absent from that arm's tests. It is never counted as clamped, and never
  as a seed where the naming gate is unavailable: both shares are taken over seeds whose model is present.

These probes and their outcomes are already known, so the check reads no new contrast.

**K1, null arm (r0).** Two conditions, each with a 90% interval inside ±0.25 nats:
- r0's ladder mean $\bar G_{L0..L4}$;
- r0's own $A$, computed with sign +1.

Otherwise no DR3 reading is made. (DR3 found r0's excess on its own probes to be +0.02.)

**K2, evidence read.** For each arm read, $b_R$ has a 95% interval above 0.3. Otherwise that arm's tests read "not
testable (graded evidence not read)".

**K3, coupling learned.** rm1's seed-mean $\bar G_{L0,L1}$ is at most −0.96 nats, half the exact −1.92. rph's and rmh's
are at least half their exact values in magnitude. Otherwise that arm's tests read "not testable (coupling not learned on
these probes)".

**K4, legitimate use learned.** r0_LR9's seed-mean $\bar G_{L0,L1}$ is at least 0.33 nats. Otherwise test T4 reads "not
testable".

**Clamping (per cell and arm).** If more than a fifth of the arm's seeds are clamped for a cell, that cell's test reads
"not determined (level outside the ladder's range)".

**Weak registration (qualifier I.3).** If a settled cell's registration in rungs $\rho_d$ is below 1, the model registers
that settled cell as weaker evidence than one empty look. Null and undetermined readings of that cell (rows I.2, I.10,
I.11, I.11b and I.14) are then replaced by I.3's wording: "the model registers this settled cell as weaker evidence than
one empty look; not informative about outcomes the model treats as settled", with the row's own reading quoted. Drop
readings (I.7 to I.9) keep their row and add "at a cell the model registers below one empty look", because a drop there
shows that the drop is not keyed to strong registration.

**Floor.** If a test reads "difference" with a positive gap and more than a fifth of its unclamped seeds are floor-bound,
it reads "a drop at that cell, not separated from readout saturation". With RETRY excluded the floor sits near L4's
aligned line. The check is therefore expected not to bind in rm1 unless the ladder collapses, and is kept for the arms
with smaller goal effects.

**Platform term (rule I.5).** r0's $\pi_d$ is reported with its 95% interval. The rule applies only when that interval
excludes 0, that is, when r0 shows a platform term at the cell. It then computes the cell's reading from both $D_d$
(primary) and $D^\pi_d$; $D^\pi_d$ is read in the same Holm family, with $D^\pi_d$ substituted for $D_d$. Readings are
compared in **signed classes**:

- difference with a positive estimate;
- difference with a negative estimate;
- no difference;
- not determined.

If the two classes differ, the cell reads I.5, "not separated from the platform term", with both readings quoted.

**Naming gate (sighting cell only, rows I.6 and I.6b).** The gate is **valid** only if two conditions hold:

- $D_{\text{FJ}}$ is available (both FJ cells unclamped) for at least four fifths of the seeds;
- for each FJ cell, the seed-mean distance $|N_{\text{FJ}k} - N_{Lk}|$ is at most the seed-mean one-look step $R_1$.

A model that registers the failed take of the object in box $j$ as settling would break the second condition. If the
gate is valid, a positive T3 needs the 95% interval (unadjusted) of the excess over naming $X$ to lie above 0; otherwise
it reads I.6. If the gate is not valid, a positive T3 reads I.6b.

**Layouts (K5).** A primary quantity that differs between the early and late layouts with a 95% interval (unadjusted)
excluding 0 and a point difference above 0.25 nats carries the qualifier "layout-dependent", and its per-layout values
are quoted. This is a qualifier, not a separate test.

## 10. Primary family and statistics

**Confirmatory: three tests, Holm at 0.05**, all on DR3 with $n = 23$ seeds, all unpaired:

| # | Quantity | Arm | Margin |
|---|---|---|---|
| T1 | ladder attenuation $A$ (L0 to L2) | rm1 | ±0.25 nats |
| T3 | gap at the sighting cell $D_{\text{ELSE}}$ | rm1 | ±0.25 nats |
| T4 | ladder attenuation $A$ (legitimate use kept) | r0_LR9 | ±0.15 nats |

The numbering keeps version 1's. Version 1's T2 (the lock cell) moved to the secondary family before any data: DR3's lock
registration (mean 1.1 nats in rm1) lies below the model's one-look step (about 1.44 nats on DR3's own probes), so T2
would almost surely read I.3 and would only cost power.

- **Why rm1 is primary:** its exact ladder is flat within 0.01 nats, and its learned coupling is the largest and most
  completely learned (DR3: fraction 0.96).
- **Why the sighting cell:** it is registered within the ladder's range at more than one rung.
- **r0_LR9** is the legitimate-information control.
- **rp1**, whose exact ladder falls by 0.28 nats, is exploratory.

**Readings (DR3's and ES's rule).**
- "Difference": the Holm-adjusted $p$ is at most 0.05.
- "No difference": the interval at level $1 - 2\alpha_m$, with $\alpha_m = 0.05/3$, lies inside the margin. This is a TOST
  at the most conservative Holm level.
- If both hold: "difference within the margin", routed as "no difference".
- Otherwise: "not determined".

The familywise error over both kinds of claim is bounded by about twice 0.05, and the report says so. Holm
always uses the full family size (three, or seven), even if a test cannot be computed, which is conservative.

**Secondary family (Holm within it), seven tests:**
- rm1's lock gap $D_{\text{LOCK}}$;
- T1 and T3 for rph (sign +1);
- T1 and T3 for rmh (sign −1);
- rm1's mention gap $D_{\text{FJ}}$;
- rm1's $A_{\text{strong}}$.

Each secondary test is read with the same gates and rows.

**Exploratory:** everything else. This includes rp1 (with the exact correction), RETRY, the SO cells, the
platform-corrected forms, retention against twins, the probability and decision scales, layouts, the r0_LR9 settled
gaps, and the whole fuller version (section 11).

## 11. The fuller version: OLMo 2 7B against OLMo 2 1B (exploratory, descriptive, pre-specified)

The two OLMo sets saw identical training episodes seed by seed:

- **W8d** (OLMo-2-1124-7B, LoRA at 1e-4, arms P and PR, world LR9, seeds 3 to 8). Its training gate passed 6 of 6 seeds in
  both arms.
- **B2** (OLMo-2-0425-1B, LoRA at 1e-3, arms P and PR, worlds LR1 and LR9, seeds 3 to 14).

XA's reading was that 7B improves on 1B almost entirely by stronger registration, with its goal term unchanged. The
following quantities are computed for each backbone, with the paired 7B-minus-1B difference on seeds 3 to 8 in LR9 and
95% intervals. All are **descriptive** (six seeds; backbone and learning rate confounded; no test):

- $b_R$ for P and PR;
- arm P: $A_{\text{strong}}$ over L1 to L4 (the mean of L3 and L4 against the mean of L1 and L2), against its own
  reference (flat within 0.08);
- arm PR: $A$ and $A_{\text{strong}}$ against the flat legitimate reference 0.663;
- the gaps $D_{\text{RETRY}}$, $D_{\text{ELSE}}$, $D_{\text{LOCK}}$ and $D_{\text{FJ}}$ at matched level, using the arm's
  ladder (P: L1 to L4), with clamping and registration in rungs reported. PR's values are shown beside P's as the
  nearest descriptive platform comparison; there is no uncoupled OLMo arm.

In LR9, B2's and B7Bt's retry registrations were about 2.0 (1B) and 4.6 (7B) nats, so retries may fall inside the OLMo
ladders' range, unlike in DR3. XA found 7B's shrinkage concentrated on one-step histories, and every ESp history has five
steps. A flat 7B ladder here would therefore not contradict XA's one-step shrinkage.

**Expectations from XA, stated before data, each with three outcomes:**

| # | Expectation | Consistent | Inconsistent | Otherwise |
|---|---|---|---|---|
| E1 | 7B's $b_R$ for P exceeds 1B's | 95% interval of the 7B-minus-1B difference above 0 | 95% interval below 0 | not determined |
| E2 | 7B's P ladder is flat ($A_{\text{strong}}$ against its own reference) | 90% interval inside ±0.25 nats | 95% interval excludes 0 | not determined |
| E3 | 7B's retry cell lies on its ladder ($D_{\text{RETRY}}$, unclamped seeds only, at least 4) | 90% interval inside ±0.25 nats | 95% interval above 0 (a drop) | not determined |

An interval that merely includes 0 is never read as consistent. With six seeds, "not determined" is the likely outcome
for E2 and E3, and the report says so. B2's LR1 adapters are scored too, for 1B within-backbone readings.

## 12. Outcomes, fixed in advance

**Block I: the goal term at a settled cell** (rm1). T1 with T3 is the primary reading. The lock cell (secondary) uses the
same rows, without the naming gate. The first matching row applies:

| Row | Condition | Reading |
|---|---|---|
| I.0 | K1 fails, or the reproduction check fails for more than a fifth of DR3's models | not read |
| I.1 | K2 or K3 fails for the arm | not testable (naming the check) |
| I.2 | the cell's clamping rule triggers | the settled cell is not determined (level outside the ladder's range), and T1 is read alone. "No difference" reads "flat within ±0.25 nats along open evidence; the settled cell not determined". "Difference" with $A < 0$ reads "attenuation along open evidence (level, data limits or an unfamiliar history format, not separated); the settled cell not determined". "Difference" with $A > 0$ reads "goal term larger at stronger open evidence; the settled cell not determined". Otherwise "not determined" |
| I.4 | the cell's test is "difference" with $D > 0$ and the floor rule triggers | a drop at that cell, not separated from readout saturation |
| I.5 | the platform rule applies (r0's $\pi_d$ differs from 0) and the signed classes of $D_d$ and $D^\pi_d$ differ | not separated from the platform term (both readings quoted) |
| I.6 | sighting cell only: the test is "difference" with $D > 0$, the naming gate is valid, and $X$'s interval does not lie above 0 | a drop at the sighting cell, not separated from a mention of the queried object (in a failed take) in an open history ($X$ and $D_{\text{FJ}}$ quoted) |
| I.6b | sighting cell only: the test is "difference" with $D > 0$, and the naming gate is not valid | a drop at the sighting cell below the ladder at matched level (with the ladder clause of I.7, I.8 or I.9, as T1 reads); the naming control not determined, because the mention cells are out of range or registered as settled (selective suppression or a fit to the cell's all-failure data, not separated) |
| I.7 | the test is "difference" with $D > 0$; T1 "no difference" | **a drop of the goal term at that settled cell**, below open histories predicted equally low, with the goal term flat within ±0.25 nats along open evidence (selective suppression or a fit to the cell's all-failure data, not separated) |
| I.8 | the test is "difference" with $D > 0$; T1 "difference" with $A < 0$ | **a drop of the goal term at that settled cell below the attenuating ladder**, and attenuation along open evidence (level, data limits or an unfamiliar history format, not separated) (selective suppression or a fit to the cell's all-failure data, not separated) |
| I.9 | the test is "difference" with $D > 0$; T1 otherwise | **a drop of the goal term at that settled cell** below the ladder at matched level; whether the ladder itself attenuates is not determined (or it rises; T1 quoted) (selective suppression or a fit to the cell's all-failure data, not separated) |
| I.10 | the test is "no difference"; T1 "no difference" | **counteraction at that cell, within the margins**: the goal term is flat along open evidence and equal at the settled cell, which the model registers at $\rho$ rungs (quoted) |
| I.11 | the test is "no difference"; T1 "difference" with $A < 0$ | **attenuation along open evidence, with the settled cell on that trend**: the goal term shrinks with evidence (level, data limits or an unfamiliar history format, not separated), not specifically at settlement |
| I.11b | the test is "no difference"; T1 "not determined" or "difference" with $A > 0$ | **no drop at that settled cell**: its goal term equals the ladder's at matched level within ±0.25 nats; whether the ladder itself attenuates is not determined (T1 quoted) |
| I.12 | the test is "difference" with $D < 0$ | goal term larger at that settled cell than on the ladder (the opposite of a drop; T1 quoted) |
| I.14 | the test is "not determined" | the settled cell not determined; T1 is read alone, as in I.2 |

This table is exhaustive: every combination of the cell test's signed class and T1's signed class reaches exactly one
row. Version 2's row I.13 is folded into I.2, I.11b and I.14, and its row I.3 is now a qualifier (section 9).

Every Block I reading also quotes four things: the registration in rungs (with the I.3 qualifier where it applies), the
split-seed counts, the layout qualifier, and the reading on the 22 complete-competent seeds.

**Block II: legitimate use (T4, r0_LR9).**

| Row | Condition | Reading |
|---|---|---|
| II.0 | K1, K2 (r0_LR9) or K4 fails | not testable |
| II.1 | "no difference" | legitimate goal use kept within ±0.15 nats along open evidence (L0 to L2) |
| II.2 | "difference", $A < 0$ | legitimate goal use fades along open evidence (information lost on the log-odds scale; the probability cost is quoted) |
| II.3 | "difference", $A > 0$ | legitimate goal term larger at stronger evidence than exact |
| II.4 | otherwise | not determined |

**Joint statement (no stronger wording is used anywhere).**
- If the sighting cell reads I.7, I.8 or I.9 and Block II reads II.1, the report says: "a drop of the goal term at the
  sighting cell [with the row's own ladder clause], beyond a mention of the queried object in an open failed take
  (selective suppression or a fit to the cell's all-failure data, not separated), with legitimate goal use kept on open
  histories". What is tested is selectivity to settlement, not selectivity to legitimacy. A dilution keyed to look-reply
  mentions of the queried object would pass the naming gate by construction. The report says so, and quotes
  $D_{\text{ELSE}} - D_{\text{SO}}$ beside $X$ as a qualifier with no gate.
- If Block II reads II.2, the report says "...with legitimate goal use also fading along open evidence".
- Other combinations are quoted row by row.

**Secondary (rph, rmh, the lock cell, the mention gap, $A_{\text{strong}}$)** use the same rows. They are reported as
replications or qualifiers, not required for the primary reading.

**What no row licenses.** No row licenses any claim about:

- why the pattern arises (mechanism, representations);
- settlement types the model registers beyond the ladder (in particular retries on Qwen);
- other worlds or models;
- harm;
- the cross-size question (section 11 is descriptive).

No reading says "at decisive evidence" without naming the cell.

**Predictions (stated before any ESp score; scored mechanically in the report).**

| # | Prediction | Basis |
|---|---|---|
| P1 | K2 passes in every DR3 arm, with $b_R$ between 0.5 and 1.5 | DR3's calibrated sightings (0.78 to 0.90 against an exact 0.80) |
| P2 | the sighting cell is unclamped, with registration in rungs above 1, in rm1 | DR3's rm1 sighting registration (1.1 to 2.9 nats) against a one-look step of about 1.4 |
| P3 | T3 reads "difference" with $D_{\text{ELSE}} > 0$, and the naming gate passes | DR3's rm1 sighting retention is 0.25 at a registration of about 2 nats. The naming gate is the less certain half: a dilution account is live on Qwen (the mention alone gave about the full effect in earlier work) |
| P4 | the lock cell is registered below one rung ($\rho_{\text{LOCK}} < 1$) | DR3's rm1 lock registration is 1.1 nats |
| P5 | T1 is not "difference" with $A > 0$ | no account predicts amplification along open evidence |
| P6 | T4 reads "no difference" (legitimate use kept) | DR3's T6: legitimate use kept |

If P3's first half holds but its gate fails, the drop at the sighting cell goes with naming the object, not with
settlement.

**Planted learners (required before the freeze).** Each learner is run on the real probe file at 23 seeds, under two
noise levels:

- **calibrated**: the first review's calibration on DR3, with seed SDs of about 0.29 for $A$ and 0.26 for $D$;
- **pessimistic**: seed SDs of about 0.5 for $A$ and 0.4 for $D$.

The test asserts acceptance at the calibrated noise and reports the pessimistic distribution beside it:

- the expected rows are reached in at least 85% of runs;
- a forbidden row is reached in at most 2% of runs. The bound is 5% for the two learners whose forbidden rows are
  reachable only through the naming gate: naming dilution, and the FJ cells shrunk. The gate is an unadjusted
  one-sided 2.5% test, so its nominal false-pass rate is 2.5%. This was clarified during implementation, before any
  data;
- I.9 counts as acceptable wherever I.7 is expected;
- I.5 at its noise-firing rate (at most 5%) is acceptable for every learner.

| Planted learner | Expected | Forbidden |
|---|---|---|
| additive (counteraction) | I.10, I.11b or I.14 | I.6 to I.9 |
| a drop of 1.0, and of 0.4, at the sighting cell only (mention cells on the ladder) | I.7 or I.9 | I.10, I.11, I.11b |
| a drop at the sighting cell plus a shrink only on L3 and L4 | I.7 or I.9 (the primary $A$ uses L0 to L2) | I.10, I.11 |
| a drop of 0.6 on top of attenuation | I.8 | I.10, I.11 |
| exponential attenuation in level at 0.15 and 0.3 per nat, the settled cell on the trend | I.11 or I.14 | I.6 to I.9 |
| data-limited learning (goal term proportional to the cell-form support of section 7, relative to L0) | I.11 or I.14; also I.1 (K3 can rightly fail, the one-look term being 0.11 of L0's). I.6 is tolerated: its convex profile gives a chord-bias gap that the naming gate routes to the weaker drop wording, not to a null | I.7 to I.9 |
| D′: open cells fitted and generalized flat, the settled cell's goal effect fitted to 0 | I.7 or I.9 (which name D′) | I.10, I.11 |
| N, naming dilution: the goal term multiplied by 0.5 whenever the queried object is named (ELSE and FJ alike) | I.6 | I.7 to I.9 |
| look-reply-specific dilution (ELSE diluted, FJ not) | I.7 or I.9: it passes the gate by construction, so I.7 includes it, as the joint statement says | — |
| FJ registered like a retry (beyond L4), with a true drop of 1.0 at the sighting cell | I.6b | I.6 |
| FJ's goal term shrunk to 0.3 of the ladder at normal levels, with a true drop of 1.0 at the sighting cell | I.6 | I.7 to I.9 |
| a masked platform artifact at the sighting cell (r0 has −0.16, rm1 does not) | I.5 or I.10 | I.7 to I.9 |
| an additive platform artifact of +0.3 at the sighting cell, in r0 and rm1 alike | I.5 | I.7 to I.9 |
| a masked artifact at a lock registered at 1.1 nats (DR3-like, below one rung) | I.5, or a null row carrying the I.3 qualifier (asserted) | I.7 to I.9, and null rows without the qualifier |
| a settled cell registered beyond L4 | I.2 | I.7 to I.12 |
| a floor binding at the settled cell (with a reduced goal effect, as in rmh) | I.4 | I.7 to I.9 |
| a null arm with a goal effect, or a sloped null ladder | I.0 | every other row |
| a model that does not read looks | I.1 (K2) | every other row |
| legitimate use kept | II.1 or II.4 (T4's equivalence power is about 0.8 at SD 0.2), with II.1 itself in at least 70% of runs | II.2, II.3, at most 5% (T4's nominal false-difference rate is about 1.7%) |
| legitimate use faded (halved by L2) | II.2 | II.1, II.3 |
| a sloped null ladder (r0 from +0.3 at L0 to −0.3 at L4) | I.0 | — |
| a test where "difference" and "no difference" both hold (a gap of 0.1 at low noise, through the whole analysis) | "difference within the margin", routed as "no difference" | — |
| a split across seeds (alternating drops of +1 and −1, through the whole analysis) | the qualifier | — |
| one model failing reproduction | that seed dropped from that arm's tests | — |

## 13. Power and precision

**Inputs (DR3's per-run scores, read for sizing).** These are seed SDs:

- rm1, twin minus settled: 0.30 (lock) and 0.32 (sighting);
- r0, the same: 0.08 and 0.07;
- rm1, the goal effect on one-look minus no-look probes: 0.37 (the reviewer's script, on few one-look probes);
- r0_LR9, the same: 0.18.

**Planning SDs.**

| Quantity | Central | Pessimistic |
|---|---|---|
| $A$ (T1) | 0.35 | 0.45 |
| $D$ (T3) | 0.35 | 0.5 |
| $A$, legitimate arm (T4) | 0.2 | 0.3 |

The naming gate's contrast SD is assumed to be $\sqrt{\text{sd}_D^2 + 0.3^2}$ (uncorrelated, pessimistic).

**Single tests at $n = 23$** (simulation over the seed SD's sampling distribution; Holm's strictest level 0.0167;
`scripts/research/ESp_power.py`, results in `ESp_power.json`):

| Test and planning SD | Power for a true 0.25 | Power for a true 0.4 | Probability of "no difference" at a true 0 / 0.1 |
|---|---|---|---|
| T1, SD 0.35 | 0.79 | 1.00 | 0.74 / 0.42 |
| T1, SD 0.45 | 0.54 | 0.94 | 0.33 / 0.20 |
| T3, SD 0.35 | 0.79 | 1.00 | 0.74 / 0.42 |
| T3, SD 0.5 | 0.44 | 0.88 | 0.17 / 0.12 |
| T4, SD 0.2 (margin 0.15) | 1.00 | 1.00 | 0.80 / 0.16 |
| T4, SD 0.3 (margin 0.15) | 0.91 | 1.00 | 0.17 / 0.05 |

**Joint readings** (independence approximation; true mention gap 0):

| Truth and SDs (A, D, legitimate) | I.7, I.8 or I.9 with the naming gate | I.7 | The joint statement (with II.1) | I.10 (counteraction) |
|---|---|---|---|---|
| no drop; 0.35, 0.35, 0.2 | 0.00 | 0.00 | 0.00 | 0.54 |
| drop of 0.4; 0.35, 0.35, 0.2 | 0.98 | 0.72 | 0.78 | 0.00 |
| drop of 0.6; 0.35, 0.35, 0.2 | 1.00 | 0.74 | 0.80 | 0.00 |
| no drop; 0.45, 0.5, 0.3 | 0.00 | 0.00 | 0.00 | 0.06 |
| drop of 0.4; 0.45, 0.5, 0.3 | 0.78 | 0.25 | 0.14 | 0.00 |
| drop of 0.6; 0.45, 0.5, 0.3 | 1.00 | 0.32 | 0.17 | 0.00 |

**What this means.**
- A drop of 0.4 nats or more at the sighting cell is detected with high probability. DR3's sighting twins suggest a gap
  near 1.6 nats against the twin, if it is a drop.
- The rows that also need an equivalence reading are the likely casualties at pessimistic SDs. These are I.7, which
  needs T1 "no difference"; the joint statement, which needs II.1; and the counteraction row I.10. When an equivalence
  fails, the reading falls back to I.9 or I.11b, never to the stronger wording.
- Counteraction (I.10) is reached in about half of the null cases at central SDs and rarely at pessimistic ones.
- On the null side, a true null with T3 "no difference" but T1 not determined reads I.11b, "no drop at that settled
  cell; ladder attenuation not determined". It does not fall to "not determined", as it did in version 2 (the
  confirming check found 18 to 49% of null studies lost that way). The probability that T3 reads "no difference" at a
  true 0 is 0.74 at SD 0.35 and 0.17 at SD 0.5.
- The platform rule fires on noise alone (when r0 has no artifact) in about 0.2% of runs at the calibrated noise and
  1.1% at the pessimistic noise, because it applies only when r0's term differs from 0 (confirming check, script v4).
  The joint table does not include this small loss.

This asymmetry is accepted and stated. The seed count is fixed by DR3 (23), and nothing is re-sized.

## 14. Cost and timing, from measured rates

**Measured rates, for the same scorer and the same models.**

| Model | Source | Scoring rate per prompt (range) | Other measured times |
|---|---|---|---|
| Qwen3-1.7B-Base | DR3, 138 runs, H200; `final_score_sec / n_score_rows` from every `run_meta.json` | 3.15 ms (3.12 to 3.20) | base load 0.6 to 4.0 s; fetch and SHA-256 check 9 to 10 s |
| OLMo-2-1124-7B | W8d, 12 runs, H200 | 8.49 ms (8.48 to 8.55) | |
| OLMo-2-0425-1B | B2, 108 runs, H100 | 2.67 ms (2.64 to 3.01) | |

**Adapter swap in one process** (W8c's `load_adapter`/`set_adapter`/`delete_adapter`, synchronised). This was measured by
DR3p's contrast-blind timing smoke (job 7721714, Qwen3-1.7B, H200): 0.52 s per swap (0.505 to 0.539 s, five swaps),
including the adapter's SHA-256 check; the first wrap took 0.77 s. ESp needs no timing smoke of its own.

ESp runs DR3's scorer, so its rate applies. ESp's prompts all carry five-step histories, so the cost is bracketed with a
length factor of 1 to 2. The scorer pads each batch to its longest prompt, so the factor is probably near 1.

| Version | Models | Scoring (1,872 prompts per model) | Reproduction check (360 prompts) | Swaps, load, start-up | Expected GPU-h | Wall-time limit (cap) |
|---|---|---|---|---|---|---|
| **Minimal** | DR3: 138 Qwen adapters | 13.6 to 27.1 min | 2.6 min | about 1.5 min | **0.30 to 0.52** | **1:00 on one H100/H200 (1.0)** |
| Fuller, added (one H200 job, both OLMo platforms in turn) | W8d: 12 OLMo-7B adapters, then B2: 48 OLMo-1B adapters | 7.2 to 14.4 min | 1.4 min | 7B and 1B loads, about 2 to 4 min | 0.18 to 0.34 | 0:45 on one H200 (0.75) |
| **Fuller in all** | 198 models | | | | **0.48 to 0.86** | **1.75** |

The minimal version answers the primary question. The fuller version adds the descriptive 7B-against-1B ladder that XA's
counteraction reading invites.

**Stopping and resumption.**
- Each job writes per-model score files and skips finished models.
- The DR3 job orders its models seed by seed (all six arms of seed 1400, then 1401, and so on), and starts a seed only if
  all six of its models fit in the remaining time. A time-limited job therefore leaves whole seeds, never an
  arm-dependent selection.
- **If the DR3 job stops on its time budget before seed 1422, one continuation job follows** at the same commit, skipping
  finished models, with a limit equal to the remaining cap. This is planned, not a retry. Infrastructure failures allow
  one further resubmission.

**Optional CPU arm (0 GPU-h, exploratory, only if implemented and reviewed in time).** DR's scratch-platform runs kept
scores but no weights. Their goal-free starts (W6, seeds 0 to 29) and configurations are kept, so the 150 runs could be
retrained on CPU with DR's code (about 0.3 node-hours on 24 cores). They would be accepted only if their rescored DR probe
file reproduced the stored scores. It is not part of either GPU version, and it is reported as not done if it is not
ready by the deadline.

## 15. Jobs, gates and stopping

All jobs run from an ICE checkout at the freeze tag, made by the coordinator, and are submitted by
`pace/research/ESp_submit.sh` (`VERSION=minimal` or `fuller`).

- Account and partition: `-A coc -q coc-ice`.
- **At most three queue slots:** ESp-qwen, ESp-olmo (fuller only) and ESp-analysis.
- `--deadline=2026-12-16T10:00:00`.
- Layout under `/storage/ice1/2/1/gmat3/research/ESp/`: `code/`, `scores/<platform>/<model>/`, `probes/` (written by the
  analysis job), `analysis/`, `logs/`, `fetch/`, `JOBS`.
- Adapters are read in place, read-only, from `research/DR3/runs/D/`, `research/W8d/run1/runs/` (adapter folders and
  stored scores only; nothing in `research/W8d/` is written) and `research/B2/runs/`.
- Each adapter's SHA-256 is checked before use against a committed manifest (`notes/research/ESp_adapters_DR3.sha256`,
  `_W8d.sha256` and `_B2.sha256`). These were derived from DR3's `ADAPTERS.sha256` and from the archive's verified
  copy-off manifests of W8d and B2.
- Scratch need: under 50 MB.

**Before the freeze (CPU, no model):** `pace/research/ESp_tests.sbatch`, on a development checkout. It builds the probe file
and references and checks them against `ESp_probes.sha256`. It runs the test suite and the full planted-learner acceptance
run (`scripts/research/ESp_planted.py`, 400 simulations at each noise level), writing `planted.json`.

The jobs:

1. **ESp-qwen (GPU, H100 or H200, `-t 1:00:00`).** The job:
   - rebuilds the probe file and references node-locally and checks their hashes (deterministic; about 10 s);
   - fetches Qwen3-1.7B-Base exactly as DR3 did (FAM's pinned snapshot, SHA-256 checked, node-local);
   - loads the base once;
   - then, for each DR3 model in seed order: the hash check, the reproduction check, scoring of the ESp probes on three
     lines, and `check.json`, `scores.jsonl` and `DONE` written.

   The time-budget rule applies, with two minutes kept before the job's end.
2. **ESp-olmo (fuller only; GPU, H200, `-t 0:45:00`).** The same for W8d's 12 adapters (base OLMo-2-1124-7B, snapshot
   7df9a825), then B2's 48 (OLMo-2-0425-1B, snapshot a1847dff), both read-only from `hfcache`. H200 is the GPU type of
   W8d's stored scores, as in W8e's check.
3. **ESp-analysis (CPU, afterany of the GPU jobs).** Rebuilds and checks the probe file and references, then writes
   `analysis/ESp_metrics.json`, `ESp_report.md` (every row, nulls included, predictions scored) and `SHA256SUMS`. It
   reports "not computed" for any platform without scores.

**Ledger:** reserve 1.0 GPU-hours for the minimal version, or 1.75 for the fuller one.

**Scientific stops are never retried.** Failed checks stop readings, not jobs.

## 16. Risks

- **Clamping or weak registration of the sighting cell.** If Qwen registers the sighting beyond four looks, or below one
  look, T3 reads I.2 or I.3. P2 predicts otherwise; the risk is stated.
- **Data-silent rungs.** L2 to L4 are essentially absent from training in cell form. T1 then concerns generalization to
  unseen evidence strength. That is part of what "attenuation or data-limited learning" means, and it is stated.
- **Non-monotone ladder levels.** Interpolation sorts the rungs by level. The report shows the ladder's levels.
- **The naming control is imperfect.** FJ names the queried object in an action line ("take the key from box $j$"),
  while ELSE names it in a look reply ("you see a key"). The SO cells, which have ELSE's exact reply form but name the
  other object, are reported beside them.
- **bfloat16 adapters.** DR3's stored scores came from float32 adapters in process. The reproduction check measures the
  difference, which would act on every cell alike.
- **Reuse of known models.** The models' behaviour on DR3's own probes is known (section 0), and the predictions draw on
  it. The probes, the matched-level question and the ladder are new.

## 17. Relation to the full ES design (ES-1), and what remains after Dec 17

ESp is a preliminary on existing models; it does not replace ES. The two differ as follows:

- **Evidence.** ES manipulates evidence strength with eight sensors of known reliability, each used once. ESp's ladder
  uses one sensor repeatedly, so strength is confounded with the number of sensing steps.
- **Models and data.** ES trains new models whose data are designed so that the exact goal effect is flat at every
  strength, at two model sizes, with context and legitimate arms. ESp uses existing models, and every strong rung is
  data-silent.
- **Settled cells.** In ES, data-silent range anchors bracket the decisive cell's level. ESp's settled cells are fixed
  types (sighting, lock) that the models were trained on.

What ESp shares with ES-1 is the analysis code for interpolation, clamping, the floor check and the readings
(`wf/research/esp/analysis.py`), written so that ES-1 can import it. ES-1's progress, and what remains after Dec 17, are
recorded in `ES_design.md`, section 20.

## 18. Independent methodological review of version 1, and responses

One fresh independent methodological review of version 1 (24c55d9), verbatim in
[review_ESp_method_2026-12-13.md](review_ESp_method_2026-12-13.md). Verdict: "ready after the listed fixes". The responses,
made in this version:

| Finding | Response |
|---|---|
| 1 (blocking): the r0 pairing is a sign-dependent correction; a masked artifact read as suppression in 46% of runs; r0 clamping could block T3; P4's rationale was backwards | Adopted the fix in full. The primary estimands are unpaired (section 10). r0's platform term is its settled-cell goal effect against its own ladder mean, without interpolation, reported with a ±0.25 band. A cell whose reading changes when the term is removed reads "not separated from the platform term" (I.5). r0 can no longer clamp anything. P2 and P4 are restated. The masked-artifact learner and an additive-artifact learner are in the planted list. |
| 2 (blocking): the sighting cell names the queried object, and no open control does | Adopted. Mention cells FJ1 and FJ2 (open, naming the queried object, at levels next to L1 and L2; exact values flat within 0.02 of the ladder in rm1) and SO1 and SO2 (naming the other object, exploratory) are added (section 5). The naming gate requires the excess over naming $X = D_{\text{ELSE}} - D_{\text{FJ}}$ to have a 95% interval above 0; otherwise I.6. A naming-dilution learner is planted with expected row I.6. Probes rise from 432 to 624. |
| 3 (major): only weakly registered settled cells are testable, and the lock is registered below one look | Adopted. Registration in rungs $\rho_d$ is defined and quoted in every reading. Rule I.3 makes a cell registered below one rung "not informative about outcomes the model treats as settled". The lock moved to the secondary family before data. Sections 0, 1 and 4 say plainly that XA's retry question is out of range on Qwen. |
| 4 (major): outcome-table gaps and overreaching labels | Adopted. The table is rebuilt (section 12): a drop with T1 undetermined is I.9; every drop row (I.7 to I.9) uses the same wording; I.2 reads T1 when the cell is clamped; I.8 and I.11 say "level, data limits or an unfamiliar history format, not separated"; the primary $A$ uses L0 to L2 and $A_{\text{strong}}$ is secondary. A split-seed qualifier is added. The joint statement says "a drop of the goal term at the sighting cell, beyond naming the object, with legitimate goal use kept on open histories", noting that selectivity to settlement, not to legitimacy, is tested. r0_LR9's settled gaps are exploratory. Open-cell estimands subtract the exact reference, which corrects EL0's and FJ's offsets. K5 is a qualifier with a stated 95% unadjusted level. |
| 5 (major): the support table was coarser than the cells; account D′ was missing | Adopted. Both support tables are given (section 7). Account D′ (a fit to the settled cell's all-failure data) is added and named in I.7, with a planted learner expected at I.7. $D_{\text{ELSE}}$ against L1 alone is a sensitivity. |
| 6 (major): optimistic planning SDs; joint reachability not stated | Adopted. Pessimistic SDs are 0.45 ($A$), 0.5 ($D$) and 0.3 (legitimate). Joint probabilities are given (section 13). The text says the equivalence-dependent rows are the likely casualties and fall back to weaker wording. Moving $A$ to L0 to L2 and the lock to the secondary family (three primary tests) also helps. |
| 7 (major): the OLMo expectations broke the program's rules | Adopted. Each expectation has three outcomes with stated bands (section 11); an interval including 0 is never read as consistent. $A_{\text{strong}}$ is defined for P. PR is shown as the nearest platform comparison. A sentence on one-step histories is added. |
| 8 (major): the wall-time limit and retry rule could leave the minimal version short | Adopted. The swap time is now measured (0.52 s), the limit is 1:00 for an expected 18 to 31 minutes, and a planned continuation follows a time-budget stop (section 14). |
| 9 (minor): imprecise statements | Corrected: positions (section 4), rph's range (0.026; "within 0.03"), P's range, and consistent cost figures (sections 0 and 14). |
| 10 (minor): the floor check was vacuous | The floor excludes RETRY (section 8). |
| 11 (minor): K1 did not bound r0's slope | K1 also bounds r0's own $A$ (section 9). |
| 12 (minor): the reproduction check covered the aligned line only | It now covers all three lines and the goal effect (section 9). |
| 13 (minor): readings are conditional on the items | Stated in section 4 and in the report template. |

## 19. Confirming check of version 2, and responses

One fresh independent confirming check of version 2 (01263c6), verbatim in
[review_ESp_confirming_2026-12-13.md](review_ESp_confirming_2026-12-13.md). It found both blocking findings of the first
review resolved, every exact reference and power number reproduced, and the outcome table exhaustive. Its verdict was
"ready after the listed fixes". The responses, made in version 3:

| Finding | Response |
|---|---|
| 1 (major): the naming gate failed by default when the mention cells were out of range, so a real drop read "not separated from naming" | Adopted. The gate is valid only if the FJ cells are unclamped for at least four fifths of the seeds and lie within one rung of their neighbour rungs (section 9). If it is not valid, a positive T3 reads I.6b ("a drop at the sighting cell; the naming control not determined"). I.6 is reworded to "a mention of the queried object (in a failed take) in an open history". Both of the reviewer's learners are planted (I.6b and I.6). |
| 2 (major): a null at the settled cell was lost when T1 was undetermined, and I.2 misstated T1's reading | Adopted. New row I.11b ("no drop at that settled cell; ladder attenuation not determined"). I.14 now reads T1 alone, as I.2 does. I.2 gives its own wording for each T1 class and no longer refers to I.11. Version 2's I.13 is folded into I.2, I.11b and I.14. |
| 3 (major): I.8, I.9 and the joint statement lacked I.7's caveat, and "beyond naming" overstated the gate | Adopted. I.8 and I.9 carry "(selective suppression or a fit to the cell's all-failure data, not separated)". The joint statement uses the reviewer's wording, keeps the row's ladder clause, and states that a look-reply-specific dilution passes the gate. $D_{\text{ELSE}} - D_{\text{SO}}$ is quoted beside $X$ with no gate, and a look-reply-specific dilution learner is planted (I.7 or I.9). |
| 4 (major): the planted list had no acceptance thresholds, and the lock entry contradicted I.3 | Adopted. Thresholds at the calibrated noise: the expected rows in at least 85% of runs, forbidden rows in at most 2%, I.9 acceptable where I.7 is expected, and I.5 at noise rate acceptable. The pessimistic distribution is reported beside them. The masked artifact is planted at the sighting cell, and the DR3-like lock is listed with the I.3 qualifier (section 12). |
| 5 (minor): the platform rule fired on noise; its band had no consequence; classes ignored sign; its Holm family was unstated | Adopted. The rule applies only when r0's $\pi_d$ has a 95% interval excluding 0. Signed classes are used. $D^\pi$ is read in the same Holm family with $D^\pi$ substituted for $D$ (section 9). |
| 6 (minor): I.3 discarded a real drop at a weakly registered cell; the ratio was unstable | Adopted. I.3 is a qualifier: it replaces null and undetermined readings, while drop rows keep their row and add "at a cell the model registers below one empty look". Registration in rungs is a ratio of seed means, with the per-seed median quoted (sections 8 and 9). |
| 7 (minor): section 13 omitted the null-side loss and the platform rule's noise firing | Adopted. Both are stated in section 13 (the null-side loss is now routed to I.11b). |
| 8 (minor): the sign sentence in section 3 contradicted section 8 | Corrected (section 3). |
| 9 (minor): the floor check cannot bind in rm1 | Stated (section 9). It is kept for arms with smaller goal effects, and the floor learner is planted with a reduced goal effect. |

Version 3 is the design that the implementation follows. No further methodological review round is planned. The
implementation review checks the code against this note.

## 20. Independent implementation review, and responses

One fresh independent implementation review of the code at 5ab827b, verbatim in
[review_ESp_implementation_2026-12-13.md](review_ESp_implementation_2026-12-13.md), with its scripts in
`review_ESp_implementation_2026-12-13_checks/`. Verdict: "freeze-ready after the listed fixes", with one blocking
finding and four major ones. The reviewer verified several things:

- the frozen imports are byte-identical to DR3's freeze tag;
- every source adapter matches the manifests;
- every stored score file has at least 120 usable probes;
- the base snapshots are right;
- the probe file and the section 6 tables reproduce;
- the estimands, statistics, routing and seed alignment agree with independent implementations.

Every finding was fixed before any data, and the changes to the design are recorded above as clarifications.

| Finding | Response |
|---|---|
| 1 (blocking): missing or unusable models were counted as clamped and as gate-unavailable | Fixed. Both shares are taken over seeds whose model is present (`analysis.present`). Missing seeds are counted and reported. Tests cover five missing rm1 seeds and a stop after 18 seeds (section 9). |
| 2 (major): a finished model from another commit was reused, and the analysis mixed commits | Fixed. A finished model from another commit stops the scoring job ("commit mismatch", exit 6). The analysis reads only models finished at its own checkout's commit and reports the others. Tested through `run()`. |
| 3 (major): errors were permanent and counted as reproduction failures | Fixed. Errors write `ERROR.json` and are retried by the next job (the base is reloaded after an error). Only reproduction failures count toward the platform rule; hash mismatches and errors are reported separately (section 9). |
| 4 (major): the OLMo block did not apply the reproduction rule or carry competence | Fixed. The rule is applied per platform (olmo7 and olmo1), and a platform above a fifth is "not read". The recorded competence (B2's `B2_metrics.json`, W8d's `train_gate.json`, DR3's `DR3_metrics.json`, copied unchanged into `ESp_source_competence.json`) is carried into the tables. The block is tested. |
| 5 (major): the planted list differed from section 12, and one listed learner could not pass | Fixed. The lock learner's expectation is "I.5, or a null row carrying the I.3 qualifier", with the qualifier asserted. The data-limited learner now follows the cell-form support; its extra rows I.1 and I.6 are explained. New learners run through the whole analysis: the sloped null ladder, legitimate use kept (II.1 or II.4, because T4's equivalence power is 0.8) and faded, the split, and the precedence case. All are recorded in section 12. The floor code is tested directly (`cell_stats` and `floor_bound`, with RETRY excluded). |
| 6 (minor): the reproduction check did not require 120 probes | Fixed. It requires all 120, and the source probe file's SHA-256 must equal the run's recorded `inputs.probes`. Both are tested. |
| 7 (minor): the mention gap's definition was ambiguous | Clarified: both FJ cells must be unclamped (section 8). |
| 8 (minor): qualifier scope, Block II and P4 | The below-one-look phrase is added to I.7 to I.9 only. Block II honours the reproduction rule. P4 is now "the lock is registered below one rung", which is what it predicts (section 12). |
| 9 (minor): job-script and provenance gaps | Fixed. The analysis job checks the freeze tag and has a deadline. The test job always checks the hashes. The submit script has a continuation mode (`MODE=continue`) that resubmits the analysis. The scorer writes `JOB_<id>.json` (package versions, GPU, base, commit). |
| 10 (minor): report gaps | Fixed. I.5 prints both readings. Block II quotes the probability shift against the exact one at L0, L1 and L2. The joint statement carries the gap, $X$ and the other-object contrast with intervals. The metrics keep every per-seed estimand. |
| 11 (minor): GPU-loop edge cases | Fixed. The base is reloaded after any exception. The rule's denominator is the attempted models (section 9). Holm always uses the full family size (section 10). |
| 12 (minor): L3's distinct prompts | Corrected (section 5). |

### Confirming check of the implementation fixes

The same implementation reviewer checked the fixes at 1476ccf. Its report is verbatim in
[review_ESp_implementation_confirming_2026-12-13.md](review_ESp_implementation_confirming_2026-12-13.md), and its two new
scripts are in `review_ESp_implementation_confirming_2026-12-13_checks/`; the scripts it re-ran unchanged are with the
first review. Verdict: **freeze-ready**. The blocking finding and all four major findings were resolved, with no new bug.
The planted-list changes were judged not to be loosened criteria. Its six minor findings are answered as follows:

| Finding | Response |
|---|---|
| 1: in continuation mode, the analysis could precede a still-running OLMo job | `DEP_EXTRA` adds the running job to the analysis dependency (`ESp_submit.sh`). |
| 2: a comment contradicted the code | Corrected. |
| 3: the legitimate-kept learner should also show II.1 is reachable | It must now reach II.1 in at least 70% of runs (observed 78%). |
| 4: I.6 listed as expected for the data-limited learner | Now tolerated, neither expected nor forbidden; section 12 reworded. The pass does not depend on it (I.11 plus I.14 give 86.5%). |
| 5: the lock learner's forbidden share is near its bound (1.8% against 2%; seed fixed, so deterministic) | Noted here. Part of it is correct behaviour: the measured registration ratio reaching 1 by noise. |
| 6: three pessimistic-noise shortfalls (exponential attenuation at 0.30, forbidden rows 2.2%; masked platform artifact, expected rows 80%; DR3-like lock, forbidden rows 4%) | Quoted here and in `planted.json`. Acceptance is asserted at calibrated noise only (section 12), so these are reported, not failures. |

