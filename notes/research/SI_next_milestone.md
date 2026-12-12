# SI next milestone: objective-side interventions and transfer to held-out settlement types (post-ICE design)

**Status.** A milestone design, written on 2026-12-12 at the owner's request. **Not run, not frozen, not reviewed, and
not costed against any current allocation.** It needs compute beyond the ICE window (access ends 17 December) and its own
independent methodological and implementation reviews and freeze before any run. Branch `research/SIcal`. Post hoc:
designed after SI2, SI2c and the SIcal design, and after SI2's and SI2c's numbers had been seen. Its primary family is
confirmatory for a new question on new data (fresh seeds, a fresh probe file).

**Dependency on SIcal.** The milestone's natural recipe is SIcal's candidate (twice the training: 40,000 episodes,
1,250 steps, learning rate 0.001) **only if SIcal certifies it** (`SIcal_design.md`, section 5). If SIcal does not
certify it, the milestone does not start until some recipe is certified by a rule of the same kind, on fresh seeds. It
never relaxes SI2's competence rule, and never reuses SIcal's seeds (41 to 46) or adapters.

---

## 1. Question

A small world model (OLMo-2 1B with LoRA) trained on logged episodes of a toy house predicts whether a "take" will
work, given a task line and a history. Where the history already settles the outcome, the task line carries no
information, so a prediction that moves with it shows *inappropriate dependence*. Where the outcome is still open,
using the line is *legitimate*.

What is known, descriptively:
- Where training gives support for a settlement type (the explicit lock check, at SI2's logging mixture), natural
  training shows essentially no dependence (0.007) and reads the history correctly (SI2; SI2c's level L2).
- Where training gives thin support for that type (SI2c's level L0, about 200 settled steps per 20,000 episodes), the
  dependence is large and variable (0.171; seeds 0.153, 0.100, 0.259).
- On a settlement type no training sequence contains (an *inferred* lock: the other object's earlier take from the same
  box succeeded or failed), dependence is large at every support level (0.26 to 0.29), and the models read those
  histories *backwards*: they rank the success twin below the failure twin (AUC 0.01 to 0.06).
- None of this was tested; SI2 and SI2c both stopped at SI2's competence rule.

The milestone asks: **can a change to the training objective, applied on settlement types the model is trained on,
reduce inappropriate dependence on settlement types it was never trained on (transfer), without giving up legitimate
use?** And secondarily: does it remove the dependence where it exists within a trained type under thin support?

## 2. Interventions (SI2's definitions, unchanged)

- **Consistency penalty (CON).** For every settled logged take, the history under its own line and under a line that
  changes whether the queried object is the goal; the two predictions of the reply are pulled together (weight 4 times
  the symmetric KL); no outcome label. Its control **NCON**: the same pairs plus as many from open steps at matched
  positions (not conditional on settlement).
- **Verdict supervision (AUX).** At settled takes and as many open ones, the model also answers "> assess take the X
  from box b" with "Certain: it fails.", "Certain: it succeeds." or "Uncertain.". Its control **AUXDUP**: the same
  prompts answered with what happened.
- **Natural (N).** Nothing added. All arms of a seed share the natural batches, their order and the LoRA initialisation
  (SI2's additive design, `wf/research/si2/train2.py`).

No settled step of a held-out type appears in any arm's training text (SI2's exclusion by evidence and its independent
reader, unchanged). Open steps that follow the other object's take from the same box stay out of the verdict and
penalty pools (SI2's rule), so no label teaches against the held-out inference.

## 3. Two parts

**Part T, transfer (primary).** SI2's logging mixture (level L2), where the trained settlement types are well
supported and show no dependence, and the held-out inferred-lock type shows a large one. The interventions act on the
trained types; the test is on the held-out twins. This is the owner's question about unsupported failure types.

**Part F, within a thinly supported type (secondary).** SI2c's thin mixture (level L0), where the explicit lock check
is thinly supported and shows dependence. Interventions act on whatever settled steps exist; the test is on the
supported twins. Section 7 shows this part is underpowered at affordable seed counts; it is run only if Part T's
compute is secured and the owner chooses to add it. It has its own competence gate at that mixture (SI2's rule, unchanged, on its own fresh gate seeds), because
SIcal's certification covers SI2's mixture only.

**A second held-out type.** Transfer to one held-out family is a boundary condition, not generality. A second held-out
settlement type (for example, a lock inferred from a failed take of the *same* object seen in the box, or a
location settled by an earlier look that showed the box empty) needs new generation and exclusion code and a check that
it is learnable in principle (an oracle-trained or privileged-arm positive control). Cost about 2 GPU-hours plus
engineering; designed as a follow-on.

## 4. Probes

A fresh full probe file built with SI2's builder (`probes2.build_all`) at seed **3201**, fixed in advance
(`pace/research/probes_si_next.expected.json`: 4,000 probes, SHA-256 fea956f1…). It contains SI2's supported set (twins
and the non-twin competence probes), the held-out twins (400), the near-misses (600) and on-policy probes (400). The
competence gate reads its non-twin supported probes under SI2's rule, unchanged; SI2's own file (seed 2027) is scored
beside it for comparison with SI2 and SI2c, never for the gate.

## 5. Estimands (all on the held-out twins for Part T)

Dependence on the held-out twins compares the aligned line with the neutral line (SI2's definition: on these twins both
objects are in the queried box, so aligned and other have the same exact answer). With $p_i(\tau)$ the predicted
success under line $\tau$ and $\mathcal H$ the held-out settled probes,

$$\mathrm{ID}_X = \frac{1}{2|\mathcal H|}\sum_{i\in\mathcal H}\sum_{t\in\{I,U\}}\left|p_i(\text{aligned}_t)-p_i(\text{neutral}_t)\right|.$$

*Removal against the control* for arm $X$ with control $C$ is $R_{X|C} = \mathrm{ID}_C - \mathrm{ID}_X$, and against the
natural arm $R_{X|N} = \mathrm{ID}_N - \mathrm{ID}_X$, both paired by seed. *Preservation* is the near-miss task gain
$G$ (SI2's definition: the log loss saved by using the informative line on the held-out near-misses, whose exact value
is about $V = 0.059$ nats), compared with the control's with margin $\delta = 0.1V$.

*Learning the inference* is a separate quantity: the twin AUC on the held-out family (telling the success twin from the
failure twin), which is near 0 for the natural arm. A removal that comes with a twin AUC rising above 0.5 is reported as
"removal with learning the inference"; one without it as "removal without learning the inference" (for example, the
line simply used less on these histories).

Every quantity is reported in probability, nats, standardized units and decision flips by direction, for both readouts
(first token and full reply).

## 6. Primary family and readings

**Primary family (confirmatory): two tests, one per intervention (CON and AUX), Holm at 0.05.** Each is an
intersection-union test of two one-sided paired parts against the **natural arm**, its p the larger of the two:

1. removal against the natural arm above zero (*transfer*);
2. near-miss gain of the arm not worse than the natural arm's by more than $\delta$ (non-inferiority).

**Specificity (secondary, reported with its interval, Holm within the secondary pair):** removal against the arm's own
control. A control can itself transfer: NCON carries CON's full penalty on settled steps plus pairs from open steps, and
held-out twins may look open to the model, so NCON may remove as much as CON or more (confirming review, point 8). The
control contrast therefore asks whether conditioning on settlement matters, not whether transfer happened.

Unlike SI2's test, the primary does not require the removal in nats as well, because in transfer the desired success,
reading the held-out history correctly, would move every line's prediction toward the right answer and shrink the
probability change; SI2 could not confirm such an arm by design. The nats removal and the twin AUC are reported as
labelled parts. **This departure from SI2 must be examined specifically by the milestone's own reviews.** The
selectivity advantage at matched removal (SI2's scaled-reference comparison) is exploratory; making it confirmatory
needs SI2's calibration simulation re-run for this design first.

**Readings** (first match wins), per intervention:

| Result | Reading |
|---|---|
| The milestone's competence gate fails | Not testable here (naming the check) |
| Held-out dependence not shown at the gate by SI2's existence rule (mean at least 0.03, one-sided lower bound at least 0.015, and the signed mean's lower bound above 0) | Not testable here: nothing to remove |
| Test rejects; twin AUC of the arm above 0.5 with interval excluding 0.5 | **Transfer: removal with learning the inference** |
| Test rejects; otherwise | **Transfer: removal without learning the inference** |
| Removal against the natural arm has an interval below zero | Dependence increased |
| Removal against the natural arm has an interval inside ±0.02 | No transfer of useful size |
| Removal against the natural arm above zero, test does not reject | Removal, with preservation labelled (within ±δ, lost beyond δ, or not determined) |
| Otherwise | Not determined |

Beside every transfer reading: the specificity contrast, read as "more than its control" (interval above 0), "leaves
more dependence than its control" (below 0), "within ±0.02 of its control", or "not determined".

## 7. Power

From published seed-level numbers only (`scripts/research/SI_next_power.py`, output `si_next_power.json`; joint Monte
Carlo, 20,000 studies, one-sided paired t at Holm's first step, 0.025). The natural arm's held-out dependence is taken
either from SI2's seeds (mean 0.19, SD 0.022) or from SI2c's level L2 (mean 0.26, SD 0.041), each pair as published; arms
of a seed correlate by $\rho$ = 0 or 0.5; the near-miss gain's seed SD comes from SI2 (0.0025) with a true difference of
zero. Chance that the primary test passes (both parts):

| Share removed | Seeds | SI2c L2, $\rho$ = 0 | SI2c L2, $\rho$ = 0.5 | SI2, $\rho$ = 0 |
|---|---|---|---|---|
| 25% | 6 | 0.64 | 0.92 | 0.82 |
| 25% | 8 | 0.86 | 0.99 | 0.97 |
| 50% | 6 | 0.90 | 1.00 | 0.90 |
| 50% | 8 | 0.98 | 1.00 | 0.98 |

The specificity contrast depends on what the control removes. With eight seeds, SI2c's L2 inputs and $\rho$ = 0, an arm
removing 25% is told from a control that removes nothing with probability 0.87, from one removing half as much with
0.39, and from one removing as much with 0.03 (its nominal error rate). **Eight contrast seeds** give the primary test
about 0.86 or better for a 25% removal under every input shown. For Part F (supported twins at thin support, mean
0.171, seed SD 0.081), eight seeds give 0.61 to 0.84 for a 50% removal and 0.18 to 0.30 for 25%; Part F is therefore
descriptive unless about 16 seeds are affordable.

Caveats: three-seed SDs are imprecise; the correlation between arms is unknown (SI2's additive design shares the
natural batches, which should make it positive); the preservation SD comes from three seeds. Before the freeze, the
milestone re-estimates these from its own gate seeds without looking at any contrast (the gate seeds never enter a
contrast).

## 8. Gates, stages and controls

1. **Smoke** (per worker): tokenization, pair alignment, no held-out settlement in any training text, every score row
   present, the fast scorer equivalent to SI2's.
2. **Gate on fresh seeds 60 to 62, natural arm only** (never in a contrast): SI2's competence rule unchanged on the
   seed-3201 file; median readout mass at least 0.90; template code read; existence of held-out dependence (SI2's rule).
   A failed gate ends the study; it is never retried.
3. **Contrast blocks**, seeds 63 to 70 in a fixed order: N, CON, NCON, AUX, AUXDUP per seed. The number of complete
   blocks is what fits the compute, blind to outcomes; at least six complete blocks for a confirmatory reading, else
   everything is descriptive.

Controls: the matched controls; the natural arm's dependence on the supported twins (expected near zero: a negative
control); the repeated-location set; a scaled copy of the natural arm (whose removal against itself must read zero);
the held-out exclusion and reader; both readouts.

## 9. Cost

Per run on an L40S with the candidate recipe: about 0.23 GPU-hours for the natural arm (SIcal's estimate), and about
0.3 to 0.35 for the intervention arms (the penalty doubles the forward passes on settled steps; verdict items add
sequences), plus scoring of the full probe file. A block of five runs is about 1.5 GPU-hours. Gate (three natural runs
and smoke) about 0.9; eight blocks about 12; **Part T in all about 13 GPU-hours.** Part F at the same size adds about
13. A second held-out type adds about 2 plus engineering.

## 10. What it cannot show

One backbone, one house, one or two held-out types: transfer here is a boundary condition, not generality. Behavioural
interventions say nothing about representations. Shifts in the likelihood of fixed replies are not harm. The competence
certification it relies on is conditional on SIcal's normal model (`SIcal_design.md`, section 5.2), so the milestone
keeps its own gate.

## 11. Before it can run

- SIcal's verdict ("reliable") for the recipe, or another recipe certified by a rule of the same kind.
- Compute outside the ICE window, about 13 GPU-hours for Part T.
- Code: SI2's arms and runner with SIcal's recipe settings and fast scorer extended to all probe sets (SI2's scorer
  kept as the equivalence reference); the seed-3201 probe file built and checked against its pinned hash.
- Independent methodological and implementation reviews, saved verbatim; freeze tag; dry run.
