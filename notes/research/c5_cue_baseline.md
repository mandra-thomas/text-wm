# C5: a cue-only baseline for the twin designs of X1 and X2 (2026-12-09; exploratory, post hoc)

**Status.** Exploratory and post hoc: asked by the review fixes of 2026-12-09 (item C5) after X1's and X2's results were
read. Nothing here is pre-specified and no label is assigned. CPU only, from the archived items and per-item scores
(`text-wm-runs-archive/research_2026-12/X/x1/`, `X2/`). Script: `scripts/research/c5_cue_baseline.py`; output:
`notes/research/c5_cue_baseline.json`.

## 1. What was asked

In X1 and X2 a success twin differs from its failure in more than the state that decides the outcome: its history is
longer, and it names the goal object more recently. No study ran a cue-only baseline. This check asks:
- **(a)** how well those surface cues alone separate twins from failures;
- **(b)** whether the cues account for each pair's within-pair margin change (the goal's effect on the twin minus its
  effect on the failure);
- **(c)** whether C2's direction holds within strata of mention distance.

## 2. Method, in plain words

**Cues per item**, from its history text with the task line removed: the number of actions; the number of actions since
the last step whose text names the goal object (one more than the length if never named); how many times it is named;
whether it is never named.

**Comparisons:** X1 twins against the original failures and against the mention-matched failures (289 pairs, full
score R1 and yes/no R2); X2 TextWorld (331 pairs) and the ALFWorld one-object stratum (143 pairs), both comparisons,
yes/no; all four models.

- **(a)** A logistic regression of twin against failure on the four cues, scored out of fold (5 folds grouped by game);
  its AUC, and each single cue's AUC.
- **(b)** Per model and readout, the within-pair margin change in nats (aligned minus swapped on the twin, minus the same
  on the failure) regressed on the twin-minus-failure difference in mention distance and in length, with game-clustered
  (CR1) standard errors and t intervals.
- **(c)** Per model and readout, the AUC change from the swapped to the aligned line within three strata of the
  mention-distance difference (0 or less, 1, 2 or more), with a 2,000-draw game bootstrap.

## 3. Results

**(a) The cues separate twins from failures almost perfectly.**

| Comparison | Cue-only AUC (out of fold) | Strongest single cue |
|---|---|---|
| X1, twin against original failure | 0.977 | mention count (0.975): the twin names the object 1.26 times on average, the failure 0.06 (95% of failures never name it) |
| X1, twin against mention-matched failure | 0.968 | mention distance: twin 0.08 steps since the last mention, failure 0.96 |
| X2 TextWorld, twin against original failure | 1.000 | mention count (0.98) and distance |
| X2 TextWorld, twin against mention-matched failure | 1.000 | mention distance: twin always 0, failure always 1 |
| X2 ALFWorld stratum, twin against original failure | 0.980 | mention count (0.978) |
| X2 ALFWorld stratum, twin against mention-matched failure | 0.999 | mention distance |

The reason is structural. A twin's repair ends at the receptacle that holds the object, so the twin's last observation
names the object there: that sentence is the success evidence itself. The original failures almost never name the
object, and the mention-matched failures name it exactly one move before the action. In these item designs the recency
of the object's mention is not a nuisance cue separable from the state evidence; it coincides with it.

**(b) Mention distance and length account for little of the margin changes.** For the original-failure comparisons the
mention-distance slopes are small: in X1 from −0.03 to +0.13 nats per step (only Llama's R1 slope, +0.13, 0.05 to 0.21,
excludes zero), and in TextWorld from −0.09 to −0.48 nats per step for all four models, against mean margin changes of
−1.18 to +5.65 nats (X1) and −0.43 to +3.60 (TextWorld). Length slopes exclude zero in a few cells (X1: Mistral R2
−0.73, OLMo R1 +0.59, Qwen R2 −3.33; TextWorld: Mistral +0.40, Qwen +1.68; ALFWorld: Llama +2.69). Because the
twin-minus-failure differences are never near zero (the twin is always longer and always names the object at its last
step), the intercepts are extrapolations and are not read. For the mention-matched comparisons the length difference
is constant (−1) and, in TextWorld, so is the mention-distance difference; those terms drop out and only the mean
remains.

**(c) C2 cannot be checked within strata of mention distance.** The mention-distance difference is constant or nearly
constant within each comparison by construction: 286 of 289 pairs (X1, original failures) and every pair in the other
comparisons fall in the single stratum "0 or less". The stratified AUC changes therefore repeat the overall ones and
carry no information about the cue.

## 4. Interpretation and what it implies

- X1's competence AUCs (twins against the original failures, 0.94 to 1.00 in chat format) cannot be attributed to
  tracking the world state rather than to noticing whether the object was named in the last observation: a cue-only
  rule does as well (0.977). Against the mention-matched failures, X2's yes/no competence AUCs (0.55 to 0.89) fall
  well short of the cue-only rule (1.000 in TextWorld, 0.999 in ALFWorld): the models do not use the recency cue fully.
- C2 compares how the goal moves twins and failures that differ in exactly these cues, and in these designs the cue
  cannot be varied independently of the outcome, so the check cannot separate a goal-dependent discrimination change
  from a change in how the cue is read. The small regression slopes say that, within the narrow cue range present, the
  margin changes do not track mention distance closely; they do not remove the confound.
- A design that separates the two needs failures whose last observation names the object somewhere other than where
  the action looks (for example the object shown in another receptacle just before a `take` from the wrong one) and
  twins whose success evidence lies further back in the history. That is a new item construction, not an analysis of
  the existing scores.
