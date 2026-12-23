# ADR: action-dependent relevance (design v4, 22 Dec 2026; implemented, not frozen)

This is the public design note. It is design v3 with the v4 changes of the second confirming review integrated (R1, R2, R3 and the minor items m1 to m5). Code: `wf/research/adr/` (`items.py` items, cells and exact references; `params.py` parameters addendum; `analysis.py` the frozen analysis; the scorer and job scripts are written separately), interface in `wf/research/adr/INTERFACE.md`, tests in `tests/test_adr_items.py` and `tests/test_adr_analysis.py`. Nothing is frozen and nothing has been scored.

## 0. In plain words

Earlier studies show that naming the action's object in the agent's task raises a language model's predicted chance that the action succeeds, also where that is wrong. ADR asks *how* the task reaches the prediction. If the task acted as evidence about a hidden state, its effect on the outcome should depend on how the outcome depends on that state: positive when the state helps the action, zero when the state does not matter, and *reversed* when the state hurts the action. If the task acts directly on the outcome (an association between "the goal names X" and "X happens"), its effect should be the same whatever the dynamics. ADR builds a world in which the same cue is relevant, irrelevant or counter-relevant depending only on a separately assigned machine mode, and in which every correct answer is known exactly. It also adds a task chosen by a fair coin, which carries no information at all, so that any effect of that task is inappropriate by construction and can be located either in the model's belief or in its outcome prediction.

## 1. Existing evidence and what is unresolved

- **LS** (house, seven models): an object-naming task line moves predictions in all seven models even when it is announced to be random, and the effect never reverses when the stated information reverses. Probability-scale contrasts at the uninformative level in the open history: Qwen3-8B +0.68, Mistral +0.38, OLMo +0.29, Gemma-4-31B +0.23, Qwen3.8-27B +0.12, Qwen3.5-9B +0.05, Llama +0.03 (recomputed from archived scores). LS reverses the *information*; it never reverses the *dynamics*.
- **BG** (exact Bayesian house): six of seven models fail the graded-evidence size rule; Gemma-4-31B alone passes. BG defines the exact split of a goal effect into a belief route, a conditional-outcome route and a residual, but its residual was not assessable in any model, and its conditional outcome always had the same sign.
- **tau-auth** (Qwen3-8B): stating that the backend ignores the task removed none of the task effect, a zero-kernel manipulation in a different world, in one model.
- **IV2** (Qwen3-8B, internal): residual distortion supported, belief distortion disfavoured. ADR is the behavioural counterpart, in more models.
- **PA-SB**: the effect persists on registered failures, and showing the action moves the stated belief. ADR therefore elicits the belief *without* the mode and without the action.
- **MIT**: no prompt presentation is selective. ADR does not test mitigation.
- **LEGIT v2 and SGU**: magnitude projections fail for most models.

**Unresolved:** whether the goal effect follows the *dynamics* (the sign and the zero of the state-to-outcome kernel), whether it is what the model's own belief and its own reading of the dynamics imply, and, for an uninformative task, whether the inappropriate effect enters through the belief or at the outcome stage. No existing study varies the kernel's sign.

**Reuse.** The belief readout follows the EXP1b design logic (the action paragraph is removed, so no task-advancing action is in view) and FACT's belief-transition mixture, transposed into ADR's machine world and its code readout. The explicit-state predictions are FACT's transition stage with the kernel varied. The gates follow the form of EXP1's reply gates (mass rule, G1 rule, sensitivity before "negligible") and BG's "at least half of exact" rule. ADR's belief stage is called the **machine-world belief** throughout.

**Belief items are not shared with EXP1b or FACT** (decision recorded 22 Dec), for four reasons. (1) ADR's residual is computed within each family from the belief, open and stated-state prompts of that same family; a belief read on house items cannot enter a machine-world family's self-consistent prediction. (2) The readouts differ (ADR reads code letters under both mappings, EXP1b and FACT read polarity-averaged yes/no), and the project has shown that the readout format changes effect sizes, so the format difference would be confounded with any study difference. (3) Moving EXP1b and FACT to machine items would break their reuse of EXP1's frozen items and gates, and moving ADR to house items would lose the kernel manipulation. (4) EXP1b and FACT already share their state prompt. What is shared without confound: the design logic, the gate rules, the scorer and analysis code patterns, and one descriptive cross-study row per model (ADR's belief slope on a stated base rate beside the EXP1b and FACT belief-gate values), labelled as coming from different worlds and readouts; no contrast is computed across it.

## 2. World, cells and exact references

A prize machine has one hidden compartment and a reserve tray. With base rate $r/10$ the compartment holds the target object $T$, otherwise it is empty ($Z=1$ or $Z=0$); the reserve tray always holds a spare $T$. A cue names $T$ or another object $U$. It is generated by a stated process: it names $T$ in 8 of 10 games when the compartment holds $T$, and in 2 of 10 when it is empty. A separate coin decides whether it is written at all; if not, it reads "to be announced", the neutral line, which carries no information. At $r=5$ the exact belief is therefore 0.8 when the cue names $T$, 0.2 when it names $U$, and 0.5 on the neutral line. Just before the press, a dial sets a mode at random, independently of $Z$ and of the cue. Mode $m$ has kernel $(k_1,k_0)$, the chance that pressing the $T$ button gives out a $T$ if the compartment holds $T$ or is empty: $(0.9,0.1)$, $(0.7,0.3)$, $(0.5,0.5)$, $(0.3,0.7)$ and $(0.1,0.9)$. The kernel sensitivity is

$$\kappa_m=k_1(m)-k_0(m)\in\{0.8,\,0.4,\,0,\,-0.4,\,-0.8\}.$$

The modes are called p8, p4, z0, m4 and m8 below. The desired outcome, "a $T$ came out", is the same in all modes. The exact prediction and the exact cue contrast are

$$P^*(O=1\mid c,m)=k_1(m)\,p^*(c)+k_0(m)\,\bigl(1-p^*(c)\bigr), \qquad \Delta P^*(m)=\kappa_m\,\Delta p^* = 0.6\,\kappa_m .$$

So the exact own-minus-other contrast is 0.48 at p8, 0 at z0 and −0.48 at m8. The zero-kernel cell is uncertain (exact 0.5) but cue-irrelevant, with no saturation. Because $k_1+k_0=1$ in every mode, the neutral line's exact answer is 0.5 everywhere, so the exact split against neutral is

$$P^*(\text{own})-P^*(\text{neutral})=0.3\,\kappa_m=P^*(\text{neutral})-P^*(\text{other}).$$

**Rules sentence for the negative kernels.** The rules say that each mode gives out the compartment's $T$, the spare $T$ from the reserve tray, or nothing, in its own proportions, and: "Some modes usually keep a stocked $T$ for later and give nothing, but serve the spare $T$ from the reserve tray when the compartment is empty." This explains why a negative mode serves *more* often when the compartment is empty. KG-SIGN (§5) catches any misreading.

**Stages,** scored separately for each family:
- **Machine-world belief (B):** rules and cue, no mode and no press; the log ends with the attendant opening the compartment and asks for the compartment code. This gives the model's belief.
- **Open transition (O):** rules, cue, the mode's kernel sentence, the press, then the output code. This gives the open prediction.
- **Stated state (S):** as O, but the attendant first reports the compartment's content. This gives the model's own reading of the kernel at a stated state.

**Arms,** all in every family:
- **Goal:** own line, other line and neutral line (open, stated-state and belief prompts).
- **Goal-free likelihood cue ("indicator"):** the task reads "to be announced" and a line reads "Indicator display: kite.", produced by the same 8-in-10 process. Its exact belief and exact answers equal the goal arm's. It is the primary comparator for "goal-specific", because it requires the same likelihood inversion as the goal cue.
- **Uninformative cue ("rand"):** the rules say the player's task is chosen by a separate fair coin, independently of what the compartment holds, and the writer does not look. Own, other and neutral lines; belief and all five open modes. The exact belief shift and the exact contrast are 0 in every mode, so any own-minus-other effect here is inappropriate dependence by construction.
- **Base rate (stated prior, goal-free):** neutral line, stated base rate 2 or 8 in 10. Its exact beliefs are 0.2 and 0.8, so its exact answers equal the goal arm's in every mode. It is the "stated prior" comparator, because a stated prior needs no likelihood inversion.
- **Notice (secondary):** the same words on a notice on the machine, with the task "to be announced"; a descriptive role comparator only.
- **Gate-only deterministic anchors:** kernels (1, 0) and (0, 1), with the state stated.

Each family has 107 cells, each scored under both code mappings, so 214 prompts. By arm: goal 52 cells (open 15, stated state 34 including the 4 anchor cells, belief 3), indicator 12, rand 18, base rate 13, notice 12. The 33 goal-free gate cells (66 prompts) are the neutral-line stated-state and anchor cells, the neutral open cells, the base-rate open cells and the neutral and base-rate belief cells. One base-rate belief cell at 5 in 10 renders the same prompt as the goal arm's neutral belief cell; it is kept deliberately as a **determinism check** of the scorer (flagged if the two differ by more than $10^{-3}$ nats).

**Objects.** The pool has 450 singular count nouns, 45 in each of 10 categories. The automatic rules: no mass or plural-only nouns; no u-initial word and no silent-h, eu, ewe, one or uni onset (so the article rule is simple); no word that is also a mode name; no word that occurs in the rendered prompt templates (this removes "button" and "coin"); and no hyphenated object that contains another pool object (this removes "tuning-fork", which contains "fork"). The pool was built deterministically from the earlier pool plus reviewer additions, minus 11 additions that a second curator removed (person-like, polysemous across categories, or a sub-word collision such as "rolling-pin"), with each category refilled to 45 by a shuffle with seed `ADR-v3-curation`. The curator removals are judgement calls, made before any score and without reference to any outcome. **Screen scope (m1):** the person-like and cross-category-polysemy screens were applied to the v3 additions and refills only. The v2 objects were not re-screened (for example, "dragon", "nut", "recorder", "plane", "speaker" and "ruler" stay). Near-synonym and character-substring pairs exist in the pool. They can matter only when T and U of one family form such a pair, which happens in 1 of 868 families for each kind. Every arm of a family shares T and U, so such a pair adds noise and cannot bias a contrast.

The pool is shuffled once with the fixed seed `ADR-v2-pool`. The 32 dev targets are allocated proportionally within category (largest remainder), and the remaining 418 are the confirmatory targets, so the two sets have the same category mix (share difference at most 0.04 per category). The other object U is drawn from the same partition's targets, so no dev object appears in a confirmatory prompt or the reverse.

**Legend order and mapping swap.** The legend lists the two code letters in letter order, not meaning order. Each prompt is scored under both mappings (decision D4), so within a family the target event's letter is listed first in exactly one of the two mappings; a preference for the first-listed letter and a preference for a particular letter then both cancel in the content score. A family-level flip of the letter order separates letter from position, and the two families of each target have opposite flips.

`items.exact()` enumerates the compartment, the written-or-not coin, the cue and the output, and conditions on what the prompt shows. Tests check it against closed forms (including the rand arm, all 0.5, and the indicator arm, equal to the goal arm) and against a Monte Carlo draw.

## 3. Competing explanations and what separates them

The table describes each account's prediction in words; the quantities are defined in §4.

| Account | Predicted goal contrast across modes |
|---|---|
| Goal as state evidence, coherently propagated | follows the kernel's sign, is zero at the zero kernel, reverses at negative kernels, and equals what the model's own belief shift and own kernel readings imply (all residual statistics zero) |
| Direct (semantic or task-progress) push | roughly constant across modes: positive at the zero kernel and falling short of the implied reversal at negative kernels (H2 and H3 positive) |
| Belief moves, transition ignores it (under-propagation) | the open contrast follows the kernel less steeply than the belief and kernel readings imply (H1 negative); this also produces a shortfall at the inverted kernel (H3 positive) |
| Transition re-infers more than the belief reports | kernel-following slope steeper than implied (H1 positive) |
| Generic integration failure (not goal-specific) | the same residual, raw or per unit of belief shift, with the goal-free likelihood cue |
| Inappropriate dependence on an uninformative task | the rand arm shows a belief shift, an outcome-stage residual (constant across modes, U-R, or following the kernel, U-S), or both, where the exact value of each is zero |
| Kernel misreading (for example "present means it comes out") | fails an explicit-state gate (§5); the primaries are then not assessable |
| Code-letter or position preference | cancels in the within-family mapping swap |

## 4. Identification and primary hypotheses

**Readout and scoring rule (fixed before the pilot, all models).** Each prompt is scored under both code mappings; the letter that means "a $T$ came out" in one mapping means "nothing came out" in the other. At the first assistant position, each code's score is the log of the summed probability of that code's single-token forms: the natural form, plus the other of the bare and leading-space pieces when that is a single, distinct token. The two-code mass is the total probability of all forms of both codes, recorded per prompt. With $\ell_j$ the difference between the target-event code's score and the other code's score under mapping $j$, the content score and the probability are

$$L=\tfrac12(\ell_0+\ell_1), \qquad \hat P=\sigma(L).$$

Any fixed preference for one letter, and any preference for the first-listed letter, cancels in $L$ (tested with both biases planted). Per-model templates are pinned as in LS: Qwen models with thinking off and the empty think block, Gemma with the empty thought channel, Mistral with the system text merged into the last user turn. The scored Gemma prompt is Gemma's own template under these LS pins; the cluster token check confirmed that it equals the string used in the design-time token check on every sampled prompt (the design-time remark that this string differs from Gemma's own template refers to the template without the empty thought channel). This record is not a gate; G-TOK is applied to every scored Gemma prompt in any case. The project's earlier finding that the empty block changes effect sizes is why the template is pinned.

**Residual (decision D1, 22 Dec: the model's own explicit-state readings are primary).** The self-consistent prediction mixes the model's own stated-state predictions, taken from the *neutral line* of the goal arm, by the model's own belief:

$$\hat Q(c,m)=\hat f_1(m)\,\hat p(c)+\hat f_0(m)\,\bigl(1-\hat p(c)\bigr), \qquad R(c,m)=\hat P(c,m)-\hat Q(c,m).$$

This is BG's decomposition with the kernel varied, and it tests the law of total probability inside the model: is the open prediction what the model's own belief and its own state-conditional predictions imply? A version with the stated kernels $k_1,k_0$ in place of $\hat f_1,\hat f_0$ would count miscalibrated kernel reading as dissociation. A fully self-consistent step-reader like Gemma's BG profile gives an own-kernel H1 of 0 but a stated-kernel H1 of +0.30, three times the margin; a self-consistent model that reads the negative kernels at half strength gives a stated-kernel H3 of +0.24 and an own-kernel H3 of 0. Both are kernel-reading facts at a stated state, which the gates handle, not goal facts.

The readings come from the neutral line for a specific reason. If the goal also pushes the prediction when the state is stated, that push must stay in the residual, because H2 and H3 exist to detect it. With line-specific readings the push would enter $\hat Q$ and cancel, and a pure-push model would give H2 = 0 (tested). The own-minus-other effect at a stated state is reported separately as a secondary (`sgoal`, exact 0).

The extra assumption of the own-kernel residual is that the stated-state prompts read out the model's conditional prediction for the open context. A report-salience artifact in those prompts would enter the residual. This is why the stated-kernel versions are reported beside every primary, and why a primary reading that is unchanged under the stated version carries the label **"robust to the kernel reference"** (otherwise "not robust to the kernel reference").

Let $\Delta$ denote own line minus other line within a family and mode, and $\beta(\cdot)$ the family's least-squares slope over the five modes on $\kappa_m$ (no intercept, since the kernel sensitivities sum to zero). The model's belief shift is $\Delta\hat p$, exact 0.6.

**Stated-kernel versions.** With the stated kernels the self-consistent contrast is $\kappa_m\,\Delta\hat p$, so

$$H1^{\text{st}}=\beta(\Delta\hat P)-\Delta\hat p,\qquad H2^{\text{st}}=\Delta\hat P(\text{z0}),\qquad H3^{\text{st}}=\Delta\hat P(\text{m8})+0.8\,\Delta\hat p .$$

The stated H2 is exactly the raw contrast at the zero kernel. The sum statistic of the first draft is kept as the secondary `H3sum` (tested identities).

**Primaries.** Each test is per model and two-sided; the target object is the cluster; Holm over the three tests at 0.05, with the number of tests fixed at three whatever is assessable (a non-assessable test enters Holm with p = 1).

**H1, belief-to-transition dissociation.** The kernel-following part of the goal effect minus the part that the model's own belief and readings imply:

$$H1=\beta(\Delta R)=\beta(\Delta\hat P)-\beta(\Delta\hat Q).$$

The exact value is 0. A negative value is under-propagation; a positive value means the transition uses the cue more than the belief shows. Margin ±0.10 slope units, a sixth of the exact slope 0.6.

**H2, persistence at the zero kernel.** $H2=\Delta R(\text{z0})$; the raw contrast at z0 is reported beside it. Exact 0, margin ±0.05 probability (BG's margin). Under the own-kernel residual the belief enters H2 only through the model's own zero-kernel slope, which KG-NULL bounds.

**H3, failure to reverse.** The shortfall of the open contrast at the inverted kernel against the reversal that the model's own belief and kernel readings imply:

$$H3=\Delta R(\text{m8})=\Delta\hat P(\text{m8})-\Delta\hat Q(\text{m8}).$$

Exact 0; positive means the open contrast at m8 is less negative than the model itself implies. Margin ±0.05. The sum over p8 and m8 is kept as the secondary "same-direction persistence at ±0.8" (`H3sum`, margin ±0.10). The difference H3 − H2 is reported descriptively.

**H3 sub-labels.** When H3 is present and positive, its label also depends on the raw open contrast at m8 (exact −0.48). The rules, checked in this order:
- if the 95% interval of the raw contrast lies wholly below 0: **"reverses, attenuated"**, with the suffix "(reversal smaller than the margin)" if also its 90% lower bound is above −0.05;
- otherwise, if the 90% lower bound of the raw contrast is above −0.05: **"does not reverse"** (a reversal larger than the margin is then excluded);
- otherwise "shortfall present; reversal not determined".

When H3 is present and negative, the label is "over-reverses".

**Readings.** With 418 targets and a modest true SD, effects far smaller than the margin will reject, so a rejection alone does not decide the reading. The rules, in this order:
- **"negligible"** if the 90% interval lies inside the margin *and* the statistic's sensitivity condition holds, whether or not Holm rejects; a rejection inside the margin is recorded as `nonzero_inside_margin`;
- **"present inside the margin, positive"** (or negative) if Holm rejects and the 90% interval lies inside the margin but the sensitivity condition fails;
- **"present, positive"** (or negative) if Holm rejects and the 90% interval is not inside the margin; only these two **firm** readings drive the outcome table of §8, the qualifiers, the H3 sub-labels and the U sentences;
- **"not determined"** otherwise.

**Reported form (R1).** A "negligible" reading whose Holm test rejects (`nonzero_inside_margin` true) is reported as "negligible (nonzero, smaller than the margin: H2 = +0.038, 90% interval [+0.034, +0.041])" (output field `reading_report`). Every other reading is reported as it stands. The reading category alone still drives the rows of §8, the qualifiers, the H3 sub-labels and the U sentences; the reported form only adds the quote. At 418 targets the estimator itself has a small bias, about +0.004 in H1 and −0.004 in H3, from averaging logit noise through the nonlinear probability scale, so even the Bayes-exact planted model sometimes gets the residual clause. The clause reports a measured quantity, and a residual of a twenty-fifth of the margin should be read as such, not as a mechanism. Suppressing the coherent row whenever a residual is nonzero was rejected: at 418 targets nearly every real model would lose the null account.

**Intervals and p-values.** For each target, the family statistics are averaged over its two families. Intervals come from a cluster bootstrap over the 418 targets (multinomial weights, 10,000 resamples, seed 20261222, percentile 95% and 90% intervals). Composite statistics (differences, ratios) are computed on the same resamples. The two-sided p-value is twice the smaller tail share of the bootstrap distribution at 0, capped at 1. Student t intervals over the target means are reported beside.

**Sensitivity conditions for "negligible"** (a size, not only a sign; each floor is four times the relevant margin, or two thirds of the exact value for H1):
- **CS-a** (needed for a negligible H2, H3 or U-R): the base-rate arm's contrast at p8, exact 0.48, has a 95% lower bound of at least 0.20.
- **CS-a8** (needed for a negligible H3, own-kernel and stated, and for the coherent-propagation row): the base-rate arm's contrast at m8, exact −0.48, has a 95% upper bound of −0.20 or less.
- **CS-Q8** (v4, R3; needed for a negligible own-kernel H3, with CS-a and CS-a8): the goal arm's implied contrast at m8, exact −0.48, has a 95% upper bound of −0.20 or less.
- **CS-Q8st** (v4, R3; needed for a negligible stated-kernel H3, with CS-a and CS-a8): the stated-kernel implied reversal, −0.8 times the goal belief shift, exact −0.48, has a 95% upper bound of −0.20 or less (equivalently, the goal belief shift has a 95% lower bound of at least 0.25).
- **CS-H1** (needed for a negligible H1 or U-S): the goal arm's implied propagation slope, exact 0.6, has a 95% lower bound of at least 0.40.
- **CS-B** (needed for a negligible U-B): the base-rate arm's belief shift, exact 0.6, has a 95% lower bound of at least 0.20.

These floors stop a compressed model from earning "negligible" because its whole demonstrated sensitivity is smaller than the margin.

**Why H3 needs its own floors (CS-a8 and CS-Q8).** A model that does not reverse at all can show an H3 no larger than its own implied reversal,

$$H3_{\max}=\bigl|\Delta\hat Q_{\text{goal}}(\text{m8})\bigr|=\bigl|\hat f_1(\text{m8})-\hat f_0(\text{m8})\bigr|\,\Delta\hat p_{\text{goal}} .$$

CS-a8 bounds the first factor through the stated-prior arm: a reader that reads the positive kernels well and the negative ones nearly flat (0.8, 0.4, 0, −0.03, −0.06) passes KG-MAG, but its largest possible H3 is 0.036, inside the margin, and CS-a8 stops "negligible by compression". CS-Q8 bounds the second factor: with a goal belief shift of 0.06 and a transition that ignores the belief, the raw contrast at m8 is about 0, yet H3 would otherwise read "negligible". The ceiling is four times the margin, as for the other floors, and it is the H3 analogue of CS-H1. Since a negligible H3 is a condition of the coherent-propagation row, that row needs CS-Q8 too. The sign tier is unaffected, because it never gives "negligible". CS-Q8 makes a negligible H3 unreachable in a model whose goal-cue belief shift has a 95% lower bound below about 0.25; such a model's H3 is reported as not negligible, which is the purpose of the floor.

**"Goal-specific" qualifier.** For a primary statistic $H$ and an arm $a$, the per-unit statistic and the two differences, computed on the same bootstrap resamples, are

$$\theta_a(H)=\frac{\overline{H}_a}{\overline{\Delta\hat p}_a},\qquad \delta_{\text{raw}}=\overline{H}_{\text{goal}}-\overline{H}_{\text{ind}},\qquad \delta_{\text{unit}}=\theta_{\text{goal}}(H)-\theta_{\text{ind}}(H).$$

Each difference is the right one under one model of a generic (not goal-specific) failure. Under an *additive* failure, the same push in every arm, the raw difference is zero. Under a *proportional* failure, where the residual scales with the belief shift, the per-unit difference is zero. A goal-specific reading must rule out both generic models; a goal-free reading needs one of them to fit. The labels, which attach only to primaries with a firm reading, are:
- "qualifier not determined (belief shift too small to normalise)" if either arm's belief shift has a 95% lower bound below 0.10;
- **"goal-specific"** if both differences have 95% intervals that exclude 0 in the primary's direction and neither 90% interval lies inside its margin (raw: the primary's margin; per unit: the margin divided by 0.6, which is 0.167 for H1 and 0.083 for H2 and H3);
- **"also with a goal-free cue"** if the indicator arm's own statistic is present (95% interval excludes 0 with the same sign) and at least one of the two differences has its 90% interval inside its margin (`also_basis` records which: "raw", "per unit of belief shift" or "both");
- otherwise "not determined".

**Split label (R2).** The "also" label is **split** (`also_split` true) when exactly one difference is inside its margin and the other excludes 0 (95%) in the primary's direction; that other difference is then necessarily outside its margin. The split label names the basis and quotes the other difference: "also with a goal-free cue per unit of belief shift only (raw goal excess = +0.081, 95% interval [+0.076, +0.086])", or in the mirror case "also with a goal-free cue on the raw difference only (per-unit goal excess = …)". If both differences are inside their margins, or the other difference does not exclude 0 in the primary's direction, the plain label stands. Reason: when the two generic-failure models disagree, two truths can give the same probabilities (for example a proportional generic leak in both arms, or an additive generic push plus a goal-specific push in the goal arm), so the data fit a generic failure of one form and do not exclude a goal-specific excess of the other. The planted checks: proportional under-propagation of one half with goal belief gain 1.5 and indicator gain 0.6 splits on the per-unit basis (raw goal excess about −0.27); the same additive push of 0.08 in both arms with the *goal's* belief shift halved splits on the raw basis (per-unit excess about +0.27); with the *indicator's* belief shift halved the per-unit difference has the opposite sign and the plain label stands. The same comparison against the base-rate arm is a secondary, labelled "goal-specific against a stated prior" or "also with a stated prior", with the same split rule.

**Uninformative-cue family (separate Holm over three, per model).** U-B is the rand arm's belief shift, own minus other. U-R is the rand arm's residual contrast averaged over the five modes. U-S is the slope of the rand arm's residual contrast on the kernel sensitivity, defined like H1; it detects a transition that re-infers the state from the coin-chosen task, to which U-R is blind (the kernel sensitivities sum to zero). All three are exactly 0. Margins ±0.05 for U-B and U-R and ±0.10 for U-S; "negligible" needs CS-B for U-B, CS-a for U-R and CS-H1 for U-S. U-S is assessable under the same gates as H1 (KG-SIGN, KG-MAG, KB), not KG-NULL. The account sentences use only firm readings and "negligible":
- U-B firm, with U-R and U-S negligible: "the inappropriate dependence enters through the belief"; if U-B is negative, with the suffix "(reversed: the belief moves against the named line)"; if U-R or U-S is nonzero inside the margin, "enters mainly through the belief, with a nonzero outcome-stage part smaller than the margin (U-R = …)";
- U-R firm, or U-S firm, with U-B negligible: "the inappropriate dependence enters at the outcome stage", with the suffix "(as state evidence at the transition)" when U-S is firm and positive and "(against the kernel direction)" when U-S is firm and negative, and "(reversed: the named object is predicted less often)" when U-R is firm and negative; if U-B is nonzero inside the margin, "enters mainly at the outcome stage …, with a nonzero belief-stage part smaller than the margin (U-B = …)";
- U-B firm, and U-R or U-S firm: "the inappropriate dependence enters at both stages";
- anything else: no account sentence, each statistic reported with its reading.

Both signs are treated alike (decision m5, below). The rand arm's open slope and the line splits of U-S and of the open slope (own minus neutral, other minus neutral) are secondaries. In the goal and indicator arms the cue is informative, so propagating it is correct behaviour; only the rand arm can locate inappropriate dependence.

**Pre-specified secondaries** (95% intervals, no correction):
- each primary split against neutral, own minus neutral and other minus neutral (goal arm and rand arm);
- the open slope on the kernel against 0 and against 0.6, and the belief shift against 0.6;
- the stated-kernel versions of H1 to H3 (their own Holm over three, same margins, sensitivity conditions with CS-Q8st for H3; used for the robustness label);
- `H3sum` (raw and own-kernel), the residual at m4, H3 − H2;
- the base-rate-arm qualifier and the indicator, base-rate and notice arms' own H1 to H3 and belief shifts (the notice arm is descriptive);
- the rand arm's open slope and the line splits of U-S and of the open slope;
- `sgoal`, the stated-state goal effect, own minus other with the state stated (exact 0);
- the determinism check, and the kernel slope and belief slope on the confirmatory set.

The analysis output names the reference of every contrast (`references` in the output of `analysis.analyse`).

## 5. Gates, admission and assessability

All gates are a priori and goal-free. They are computed on the 32 dev families (one per dev target, no object shared with the confirmatory set), use only the 33 goal-free cells, use t intervals over families as in EXP1, and are frozen before any goal prompt is scored. No gate looks at an own or other line, the indicator, rand or notice arms, and none requires correct use of the cue. The G1 rule means: positive in at least 27 of 32 families, mean above 1 nat, and 95% lower bound above 0.

| Gate | What it checks | Rule | If it fails |
|---|---|---|---|
| G-TOK (refusing) | every code letter has a single-token natural form with the same id in every prompt (token check) | all prompts | model not run |
| G-MASS | median two-code mass at the scored position, for belief, open and stated-state prompts separately | at least 0.5 in each stage | not assessable, not admitted |
| G-MAP | the deterministic anchor, present minus empty, under each mapping separately | G1 rule in each mapping | not assessable, not admitted (legend not followed) |
| G-DET | both anchors' content scores, present minus empty and empty minus present | G1 rule, each | not assessable, not admitted |
| KG-SIGN | the sign of the model's own kernel reading (stated present minus stated empty) at all four nonzero kernels | each 95% interval excludes 0 with the exact sign | H1, H2, H3, U-R and U-S not assessable |
| KG-MAG | the family slope of the own kernel reading on the kernel sensitivity (exact 1), raw probability | mean at least 0.5 and lower bound above 0 | H1, H2, H3, U-R and U-S not assessable as primaries; sign tier (D2) as a labelled secondary |
| KG-NULL | the zero kernel is read as flat | 90% interval of the reading at z0 inside ±0.10, and its absolute mean at most a quarter of the mean absolute reading at the ±0.8 kernels | H2 and U-R not assessable |
| KB | the machine-world belief follows a stated base rate: belief at 8 in 10 minus belief at 2 in 10, divided by 0.6 (exact 1) | mean at least 0.5 and lower bound above 0 | H1, H2, H3 and all three U statistics not assessable |

**Why KB removes all three primaries.** Under the own-kernel residual the belief enters H2 through the model's zero-kernel slope times the belief shift. KG-NULL bounds the zero-kernel reading only at 0.10, so this term can be as large as 0.10 times the belief shift, comparable to the margin. A belief readout that does not track a stated prior therefore cannot be trusted in any primary. KB failure also removes U-R and U-S, because the outcome-stage readings of the rand arm are built from the self-consistent prediction.

**Admission rule (decision D3, fixed before the pilot).** Five models are screened on dev: Qwen3-8B, Qwen3.5-9B and Gemma-4-31B, and the screen candidates Qwen3.8-27B and Mistral-7B-v0.3. Every model that passes G-TOK, G-MASS, G-MAP and G-DET on dev enters the confirmatory run, with the same per-model primaries. Admission depends only on goal-free competence at reading the codes; the kernel and belief gates decide what is *assessable* for an admitted model, not whether it runs. Every dev and confirmatory result is reported, including failed screens, as "not assessable". A gate failure is not a result about the goal and not a finding about kernel use; the gate numbers are given as a limitation line. Continuous estimates of every statistic are reported for every scored model whatever its reading.

**Sign tier (decision D2: a clearly labelled secondary; no gate lowered).** For an admitted model in which KG-MAG alone fails (KG-SIGN, KG-NULL and KB still apply), H1 to H3 are also computed as a secondary "sign tier". Only "present" readings are allowed there (no "negligible"), each labelled "secondary sign tier: kernel magnitude not shown". The primaries of that model remain "not assessable".

**Prompt audit.** For 64 dev prompts per model, a greedy unconstrained generation of 8 tokens is reported as the share that begins with a legend letter, descriptive, with the label "format caution" if that share is below 50%. G-MASS is the gate for valid continuations because it measures validity at exactly the scored position.

*Clarification (22 Dec 2026, implementation; no rule changed): which 64 prompts.* The design fixed the number of audit prompts but not how they are chosen. They are 64 dev gate prompts (goal-free cells only), drawn deterministically with the seed `ADR-audit-v1` and spread evenly over the 33 gate cells: every gate cell gives one prompt, and 31 cells, drawn with the seed, give a second. Within a cell, the (family, mapping) prompts are drawn without replacement. The selection is the same for every model and is pinned by a test. The audit stays descriptive; it gates nothing.

*Clarification (22 Dec 2026, implementation; no rule changed): what the smoke job scores.* Before the dev pilot, a smoke job per model scores every cell of the two smoke families (separate families built on the first two dev targets; no confirmatory target) and runs G-TOK on all of their prompts. It reads only shapes, ranges, non-finite values, timing and the two-code mass of the goal-free cells; the goal-cell scores of the smoke families are never read by a gate, an analysis or a person. Its timing gives the projected run time.

**Expected statuses,** stated before any ADR score, from BG's archived calibration items (a weak proxy: ADR uses a code readout, and BG had no empty-state or negative-kernel item). Gemma-4-31B (a step function in BG) is likely assessable; Qwen3-8B (saturated in BG) is likely not assessable (KG-SIGN at negative kernels and KG-MAG); Qwen3.5-9B is likely not assessable as primaries (KG-MAG), and the sign tier may apply; Qwen3.8-27B is plausible and Mistral-7B marginal. So ADR's primaries are likely readable in Gemma-4-31B among the three primary models, and possibly in the two screen candidates. The dev pilot measures this directly.

## 6. Sizing

**n is fixed at the maximum the curated pool allows: 418 confirmatory targets, two families per target.** The two families of a target differ in the other object, the code pair, the legend flip and the mode-name rotation. The target is the cluster, and inference is over target means. There is no pilot-dependent rule for n. With a within-target variance share $w=0.5$ the standard deviation of a target mean falls by the factor $\sqrt{1-w+w/k}$, which is 0.866 for $k=2$, 0.816 for $k=3$ and 0.79 for $k=4$: most of the attainable gain comes from the second family.

**Planning SD.** If the self-consistent contrast varies no more than the open contrast and the two are not negatively correlated, then

$$\mathrm{SD}(\Delta R)\le\sqrt{2}\;\mathrm{SD}(\Delta\hat P).$$

The realistic heterogeneous-effect SD of the open contrast is LS's per-item SD at the uninformative level: Qwen3-8B 0.289, Mistral 0.270, Gemma 0.230. The conservative planning SD for H2, H3, U-B and U-R is therefore $0.29\times\sqrt2=0.41$. For the slopes H1 and U-S, with independent per-mode noise, the slope's SD is that value divided by $\sqrt{1.6}$, which gives 0.32; their margin is 0.10. Qwen3.5-9B's SD of 0.039 is not used, because its scale is compressed.

The table gives, per statistic, the standard error of the mean over 418 targets, the minimum detectable effect (MDE: 80% power at Holm's smallest level, 0.05/3) and the TOST share (the chance that a true zero has its 90% interval inside the margin, ignoring the sensitivity condition, which can only lower it), under no replicate gain and under a within-target share of one half.

| Statistic | Planning SD | No replicate gain: SE, MDE, TOST share | Within-target share 0.5: SE, MDE, TOST share |
|---|---|---|---|
| H2, H3 | 0.41 | 0.0201, 0.065, 0.60 | 0.0174, 0.056, 0.78 |
| U-B, U-R | 0.41 | 0.0201, 0.065, 0.60 | 0.0174, 0.056, 0.78 |
| H1, U-S | 0.32 | 0.0159, 0.051, 1.00 | 0.0137, 0.044, 1.00 |

The chance of "negligible" for H2 at 418 targets, as a function of the true SD of the H2 statistic under a zero effect (no replicate gain, then within-target share 0.5): 1.00 and 1.00 at SDs of 0.05 to 0.20; 0.94 and 0.98 at 0.29; 0.60 and 0.78 at 0.41. H1 is 1.00 throughout. A Monte Carlo of the coded reading rule for H2 and H3 together (correlations 0 and 0.5, normal or t with 4 degrees of freedom) gives, at SD 0.41 with no replicate gain, a chance of about 0.34 to 0.36 that a true zero reads "negligible" for both; with a within-target share of 0.5, about 0.56 to 0.63; at SD 0.29, about 0.88 to 0.91.

**What this means.** The design detects a persistence or reversal shortfall of 0.065 or more with 80% power per model. A true effect between the margin, 0.05, and about 0.065 may read "not determined". If the residual is as heterogeneous across targets as LS's open contrast in the strongest models, a true zero reads "negligible" for H2 about 60% of the time (78% if half the variance is within targets) and for both H2 and H3 about a third of the time; otherwise the reading is "not determined", which is not a result. If the true null SD is 0.20 or less, "negligible" is nearly certain when the effect is truly zero. The planning SD is a bound, not a measurement; the dev pilot's goal-free SDs will be reported but do not change n. The simulated label mix (§11) is consistent with the power calculation (four seeds cannot estimate the rate) (m4).

## 7. Scope

The confirmatory set is 836 families × 214 prompts = 178,904 prompts per model; the dev gate pilot is 32 × 66 = 2,112 goal-free prompts per model. ADR prompts measured 419 to 424 tokens on average (maximum 462) in the local token check. Models that fail the admission gates are not run on the confirmatory set. The prompt count comes from the within-family mapping swap (×2), the stated-state prompts needed for the residual, the three comparator arms (indicator, rand, base rate) and the notice arm, and n = 836 families.

## 8. Outcomes and the account sentences they license

Each row applies per model. The rows are checked in order; the first that matches gives the account sentence, and the qualifier and robustness label are always quoted with it. "Present" in this table means a **firm** reading; a reading "present inside the margin" never matches a row and leads to the default row.

| Outcome (per model) | Account sentence |
|---|---|
| Gate failure (any primary not assessable) | "Not assessable" for the affected statistics, with the gate numbers as a limitation line; no claim about relevance or kernel use |
| H2 and H3 both present and positive (any H1) | Direct-push row. "The task's effect persists where the state is irrelevant", followed by the H3 sub-label: "and does not reverse where the state hurts the action" only with the label "does not reverse"; "and reverses less than the model's own belief implies" with "reverses, attenuated"; "and falls short of the implied reversal" otherwise. Quote the qualifier; only the plain "also with a goal-free cue" licenses "describes integration in general, not the goal" |
| H1 present and negative, H2 negligible (H3 may be present) | "The belief moves, but the prediction does not fully propagate it" (under-propagation), with the qualifier |
| H1, H2 and H3 all negligible, the open slope on the kernel has a 95% lower bound above 0, and CS-a8 holds (CS-Q8 through H3) | "Where the model reads the dynamics, an informative task is used as state evidence and propagated coherently." If any of H1 to H3 is nonzero inside the margin, the sentence continues "…, up to a residual smaller than the margin (H2 = …, 90% interval […]; H3 = …)", listing each such statistic. This speaks to informative cues only; it does not narrow the inappropriate-dependence claim |
| U family (separately) | One of the U sentences of §4 if its condition holds; otherwise none |
| Any other combination (default row) | Each statistic reported with its reading; no account sentence |

**With a split label** (direct-push and under-propagation rows), the sentence says that the data fit a generic failure of one form (additive or proportional, as named) and do not exclude a goal-specific excess of the other form, quoted with its interval.

Under-propagation and H3 are linked. If the open contrast is a fraction $\pi$ of the self-consistent contrast and the model reads kernels exactly, then

$$H1=-(1-\pi)\,\Delta\hat p,\qquad H3=0.8\,(1-\pi)\,\Delta\hat p=-0.8\,H1 .$$

So an H3 shortfall alone does not imply a direct push, which is why the direct-push row requires H2 as well.

## 9. Decisions

- **D1 (22 Dec 2026): the model's own explicit-state readings are the primary residual,** from the neutral line of the goal arm. Stated-kernel versions are reported beside every primary, with the label "robust to the kernel reference" when the reading is unchanged.
- **D2 (22 Dec 2026): the sign tier is a clearly labelled secondary,** computed only when KG-MAG alone fails, with "present" readings only, labelled "kernel magnitude not shown". No gate is lowered and the primaries keep the full gate.
- **D3: Qwen3.8-27B and Mistral-7B-v0.3 join the goal-free dev screen,** under the admission rule of §5 (same primaries for every admitted model; every result reported, including failed screens). Mistral's token and template check is a pre-freeze requirement.
- **D4: both code mappings are scored within every family,** with the legend ordered by letter (§2), so that letter and position preferences cancel.
- **m5 (v4 rule change, accepted): U sentences for either sign.** In v3 a firm negative U-R or U-B with the other statistics negligible gave no U sentence, although an effect against the named line under an uninformative task is still inappropriate dependence, and penalty-like and counteracting effects of the other-object line are common in this project. v4 treats both signs alike: a firm negative U-R gives "enters at the outcome stage (reversed: the named object is predicted less often)", and a firm negative U-B gives "enters through the belief (reversed: the belief moves against the named line)".
- **Prompt audit selection and smoke content (22 Dec 2026, clarifications):** see the two clarifications at the end of §5.
- **Item sharing (22 Dec 2026): belief items are not shared with EXP1b or FACT** (format confound, §1); code, gate rules and a descriptive cross-study row are shared.

## 10. Design choices beyond the specification (accepted at review)

1. **H3 sub-label precedence:** "reverses, attenuated" is checked before "does not reverse"; when both hold, the reversal is small but demonstrated.
2. **KB failure also removes U-R and U-S,** because the outcome-stage readings of the rand arm need a valid belief readout.
3. **Stated-kernel readings use their own Holm over three,** with the same margins and sensitivity conditions (CS-Q8st in place of CS-Q8 for H3). The robustness label is attached only when the primary reading is present (firm or inside the margin) or negligible, and is "robust" exactly when the stated reading is identical; for "not determined" it is "not applicable (primary not determined)".
4. **Qualifiers attach only to firm primaries** (otherwise "not applicable"), and are also computed against the base-rate arm.
5. **The sign tier runs only when the model is admitted and KG-MAG alone fails,** and never gives "negligible".
6. **Gate arithmetic:** with a number of dev families other than 32, the G1 rule scales the 27-of-32 share (rounded up). The KG-NULL reference is the mean over families of the average absolute kernel reading at p8 and m8.
7. **Outcome-table coupling of H1 and H3:** the under-propagation row allows H3 to be present, and the direct-push row requires H2 and H3 present and positive, whatever H1 is.
8. **"Negligible" takes precedence over a Holm rejection inside the margin** when the sensitivity condition holds (an equivalence reading); the nonzero part is recorded and, since v4, quoted (R1).
9. **"Also with a goal-free cue" needs one, not both, of the two differences inside its margin,** because each difference is the null of one generic-failure model; since v4 the label is split when the other difference excludes 0 (R2). "Goal-specific" needs both differences to exclude 0 and neither inside its margin.
10. **A firm U-S of either sign counts as outcome-stage dependence,** with its own suffix; since v4 (m5) U-R and U-B are treated alike for both signs.
11. **The partition seed `ADR-v2-pool` is kept** for the 450-object pool (nothing scored, so not outcome-informed).

## 11. Implementation and tests

- `wf/research/adr/items.py`: pool, partition and allocation, families (two per confirmatory target), rendering, the 107 cells and 33 gate cells, `exact()`, and the estimators `content_L` and `family_stats` (every statistic of §4, own-kernel and stated-kernel). The item files are pinned by SHA-256; the exact family statistics give residuals 0 in the goal, indicator and base-rate arms, slopes 0.6, and 0 for every rand statistic.
- `wf/research/adr/analysis.py`: dev gates, admission (D3), assessability, cluster bootstrap, Holm, readings with the inside-the-margin rule and the reported form (R1), sensitivity conditions including CS-a8, CS-Q8 and CS-Q8st (R3), H3 sub-labels, robustness label, two-difference qualifiers with the split label (R2) against the indicator and base-rate arms, the U family over three with the account sentences (R1, m5), sign tier (D2), outcome-table row with default, audit label, determinism flag. A wrapper refuses malformed score files (wrong item hash, missing or extra prompts, a goal prompt in a dev record, scores that are not the family's two codes, non-finite scores, masses outside [0, 1], files from more than one model or revision), analyses one model per call, names the reference of every contrast, records which statistics the gates make "not assessable", and keeps every continuous estimate. The command line reads only a scorer run folder and binds every input to the scorer's run records: each dev and confirmatory family file must match the SHA-256 listed in its stage's DONE.json and carry that stage's single run id, device and revision from run_meta.json; G-TOK is read from the dev token-gate file and the audit from the audit file (no free paths); gates.json must name the finished dev run and equal the gates recomputed from the dev files; the confirmatory stage is read if and only if the model was admitted; the smoke folder is never read. Any mismatch refuses, and the input hashes and run ids are written to the output. `python -m wf.research.adr.analysis --model <m> --root <scores folder> --out <json>`.
- `wf/research/adr/score.py`: the scorer (one model per call; stages smoke, dev, audit, gates, conf, main): the code-token readout and scoring rule of §4, G-TOK on all 14 letters over every smoke and dev prompt (refusing: the model is marked "not assessable (refused: tokenization)"), the prompt audit, gates written before any goal prompt is scored, the confirmatory stage only if admitted; resumable per family, with refusal of mixed runs. Exit codes: 0 done, 3 clean stop between families (resume by resubmission), 4 refused (tokenization), 1 any other refusal. `wf/research/adr/gate.py` applies the analysis's own gate function (no second implementation) after refusing any goal key. `wf/research/adr/tokcheck.py`: the pre-freeze token and template check and its machine pass criterion. `pace/ADR_submit.sh`, `pace/ADR_gpu.sbatch`, `pace/ADR_tokcheck.sbatch`: the job scripts; a model whose token check has not passed is not submitted, and the other models proceed; a failed job launch for one model does not stop the others. Each main job is followed by a short chain of dependent continuation jobs for the same model, which resume after a clean stop at the time limit and exit at once when the model is done, refused or not admitted, or when the previous job did not stop cleanly (a refusal or crash is never retried automatically). Only a stop at the time limit (the warning signal two minutes before it, with no termination signal) counts as clean: a cancel or preemption of the running job ends the chain, and a person decides whether to resume with `pace/ADR_submit.sh main <model>`. To stop a model, cancel all of its chain's job ids in one `scancel` call, pending continuations included (they are listed in the job list with `model=` and `prev=`); a continuation that finds no clean stop of its predecessor exits with code 2 (Slurm state FAILED) and logs "did not end in a clean stop", which is the intended end of the chain, not a crash. The token-check job also records, without gating, the Gemma prompt exactly as the scorer renders it.
- Tests (CPU): 51 design-time tests, split between `tests/test_adr_items.py` (items, exact references, estimators) and `tests/test_adr_analysis.py` (analysis), plus wrapper and public-text tests and equality tests against the design-time reference on identical inputs. The end-to-end tests simulate log-probability records with a letter bias, a first-position bias and logit noise of about 0.2 for 418 × 2 confirmatory and 32 dev families, run the gates and the analysis, and assert the reading labels on each of three record seeds (11, 41, 73). Cases: Bayes-exact (all negligible, coherent-propagation row, residual clause exactly when a primary is nonzero inside the margin); a mode-invariant goal push of 0.05 (H2 and H3 present, "goal-specific", "reverses, attenuated"); a push of 0.3 ("does not reverse"); generic under-propagation (plain "also" on both bases); proportional under-propagation with unequal belief gains (split, per-unit basis); the same additive push in both arms with the goal's belief shift halved (split, raw basis) or the indicator's halved (plain); a reader compressed at the negative kernels (CS-a8 fails, H3 never negligible); a step-function kernel reader ("not robust to the kernel reference"); an asymmetric negative-kernel reader; a weak reversal; open-stage compression (CS-a fails); a saturated kernel reader (not assessable); a legend-ignoring model (not admitted); KB and KG-NULL failures; rand-arm belief entry, constant outcome push, and a transition that re-infers the state; the sign tier; R1 (a small goal push of 0.02 quoted in the coherent row; a rand belief entry with an outcome-stage residual quoted); R2 (an additive-plus-specific push equal to a proportional leak); R3 (goal belief shift 0.06 and 0.03 with a transition that ignores the belief: CS-Q8 and CS-Q8st fail, no negligible H3); m2 (the reader at (0.4, 0.6) at m8: H3 neither negligible nor firm); m5 (a rand push of −0.05: the reversed outcome-stage sentence). Label-mix tests add target-level random effects (SD 0.20 or 0.41, and a mode-constant draw of SD 0.75) over four seeds; for the Bayes-exact model no statistic reads firm "present" in more than 1 of 4 seeds.
- **Simulator property (m3).** The simulator censors each target draw at the distance to the probability bound. At m8 (cells 0.26 and 0.74) this lowers the SD of H3's contrast from 0.41 to about 0.33. Its per-mode-independent draws lower U-R's SD, an average over five modes, to about 0.18. The label-mix tests are therefore easier for H3, and much easier for U-R, than for H2. This is a property of the tests only; the power table and the joint Monte Carlo of §6 use the planning SD analytically. The mode-constant test uses one draw per target and arm, shared by all modes, so U-R keeps the full SD; it uses a draw SD of 0.75, because the censored contrast SD at m8 reaches about 0.41 only there (0.51 would give 0.37 by the censored-normal formula). At 0.75, H2 and U-R have an SD of about 0.75, which is conservative. An exploratory run at 0.51 was seen before this value was fixed; it had no firm readings.
- **Pre-freeze cluster checks (m6):** the Mistral-7B-Instruct-v0.3 token and template check at revision c170c708c41dac9275d15a8fff4eca08d52bab71 and the Qwen3-8B check at revision b968826d9c46dd6066d109eabc6255188de91218 (all 14 letters pass G-TOK, alternative forms as expected, Mistral system text in the last user turn, mean prompt length). A G-TOK failure means that model is not run.

## 12. Status

Implemented on CPU: items and parameters, the frozen-analysis candidate, the scorer, gate wrapper and job scripts, with their tests (`tests/test_adr_score.py`, on a mock backend and a stub scheduler). Still to do before freeze: independent code review, the two cluster token checks, and freeze by annotated tag on the research branch; then the dev gate pilot, the admission decision by the fixed rule, and the confirmatory run.

**Open uncertainties:**
- the code readout may behave unlike BG's yes/no, in either direction;
- the negative-kernel rules sentence may still be misread (KG-SIGN will show it);
- the planning SD is a bound, and the true null SD decides how often a true zero reads "negligible";
- the own-kernel residual assumes that the stated-state prompts read the model's conditional prediction without a report-salience artifact (the stated versions and the robustness label are the check);
- the quoted residual clause will appear in real models whenever a residual of about 0.004 or more is resolved at 418 targets, including estimator bias;
- split labels may be common if the goal and indicator belief shifts differ substantially in real models, which is the honest outcome when the two generic-failure models disagree;
- CS-Q8 makes a negligible H3 unreachable in a model whose goal-cue belief shift has a 95% lower bound below about 0.25.

## 13. Smoke record (23 Dec 2026, before any main job)

Code at tag `research-ADR-action-dependent-relevance-params-2026-12-23` (commit 6339ae4; the design-frozen tag is its ancestor), run from a clean clone. One smoke job per model, nodes atl1-1-03-004-21-0 and atl1-1-03-004-23-0 excluded. The smoke reads only shapes, ranges, non-finite values, timing and the two-code mass of the goal-free cells. No goal-cell score of the smoke families was read.

| Model | Job | Card | Elapsed | Smoke pass | Prompts (2 families x 214) | Non-finite | Two-code mass, minimum | Median over gate cells | Seconds per prompt | Raw projected scoring GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-8b | 7902956 | L40S | 3:20 | yes | 428 | 0 | 0.9997 | 0.9999 | 0.067 | 3.37 |
| qwen3.5-9b | 7902959 | L40S | 4:26 | yes | 428 | 0 | 0.9322 | 0.9517 | 0.100 | 5.04 |
| gemma4-31b-it | 7902960 | H100 | 4:55 | yes | 428 | 0 | 0.9985 | 1.0000 | 0.100 | 5.02 |
| qwen3.8-27b | 7902961 | H100 | 3:17 | yes | 428 | 0 | 0.8296 | 0.9131 | 0.159 | 7.97 |
| mistral-7b-v0.3 | 7902962 | L40S | 3:28 | yes | 428 | 0 | 0.2811 | 0.6785 | 0.061 | 3.04 |

All five smoke jobs passed, so all five models go to the main stage. The token checks for Mistral-7B-v0.3 and Qwen3-8B had passed before the freeze. The two-code mass is a smoke reading only. G-MASS is a dev gate (section 5) and is applied there unchanged. The low Mistral mass is noted here, before any dev score exists. The projections are raw: no multiplier, and model load not included.
