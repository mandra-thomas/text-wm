# Review of the agent-harm design: statistics, gates and integrity (2026-12-05)

**Reviewer role.** Independent adversarial review by a skeptical experimentalist and statistician, written without
having seen the design's development. The object of review is `notes/research/agent_harm_design.md` at commit
`ad24682` (branch `research/agent-harm`, "design draft, before review"). The design itself was not edited.

**What was done for this review.**

1. The design was read in full, together with the context it cites: `notes/optionc_results.md` (the variance anchors
   used in the power section), `notes/decisionsim_agent_results.md` (Stage 1b exposure), `notes/realwm_50_results.md`,
   `notes/cross_model_summary.md` (flip rates), `notes/research/D_exposure_design.md` and
   `notes/research/README.md` (both read from branch `research/D-exposure`, because `notes/research/README.md` does
   not exist on `research/agent-harm`).
2. The dry-run script `scripts/research/agent_harm_exposure_dry.py` was run locally on the archived copy of D's
   labelling run (`text-wm-runs-archive/research-D/runs/d_exposure_label`, 24 shards). It reproduces the design's
   table exactly: 1,461, 239 and 607 of 2,973 states (49.1%, 8.0%, 20.4%) and 113, 94 and 104 of 134 games. Its
   classification was then checked against D's own replay labels and broken down further (section B below and
   finding S6).
3. The power table was recomputed analytically and by simulation of the exact paired-binary test (McNemar's exact
   test, which is what a whole-game sign-flip test of a 0/±1 difference converges to), at the design's α and at
   the Holm-adjusted α.
4. The number of distinct rooms behind the 134 `valid_unseen` games was counted from D's `scenes.jsonl`.

**Overall verdict.** The scientific idea is sound and the audit of why earlier tests were null (section 2) is the
best argument in the project for where harm would live. The design is **not ready to freeze**. Four findings are
blocking: the common-random-numbers pairing is not guaranteed by the job layout as written; the in-loop planted-effect
test is likely never to run, has a pass rule that can fail for scientifically valid reasons, and has an unspecified
consequence that would create an outcome-dependent forking path; the reading rules overlap and are incomplete; and
the drop order has no rules for partially finished arms or for losing the `valid_seen` half of the primary. Fourteen
findings are should-fix and ten are minor. Each has a concrete fix below.

Severity scale: **blocking** means the frozen procedure could produce an uninterpretable or biased primary result,
or a result whose reading depends on choices made after outcomes exist; **should-fix** means a claim, power statement
or check is wrong or weaker than stated, but the primary result would still be interpretable; **minor** means
wording, bookkeeping or small inaccuracies.

---

## A. What checks out

Before the problems, what was verified and found correct, so the revision does not change it.

**Power arithmetic.** The design uses the fact that, with one greedy episode per game and arm, the per-game
difference in success is −1, 0 or +1, so its variance is approximately the share $q$ of games in which the two arms
differ. The standard error of the mean difference over $G$ games is then

$$
\mathrm{SE}(\hat\Delta) \approx \sqrt{q / G},
$$

and the smallest difference detected with 80% power at two-sided α = 0.05 is about $(1.96 + 0.84)\,\mathrm{SE} =
2.80\,\mathrm{SE}$. Every cell of the design's table reproduces to the stated precision (for example 2.34 points and
6.6 points at $q = 0.15$ and $G = 274$; 4.05 and 11.3 at $q = 0.45$ and $G = 274$). Simulation of the exact paired
test agrees: at $q = 0.15$ and $G = 274$, a true loss of 7.5 points is detected 88% of the time at α = 0.05.

**The failing-actions anchor.** Option C's one-seed yes/no run reports +1.12 invalid actions per episode with interval
[+0.33, +1.96]; half the interval width divided by 1.96 gives a standard error of 0.42, as the design says. Scaling by
the square root of 134/274 gives 0.29 on 274 games, and 2.8 standard errors give the design's 1.2 and 0.8.

**The anchor for $q$.** Option C's yes/no accepted-only run had 22 of 134 games differ in success (0.16); its
argmax-rule run, whose aware and blind episodes diverged at a median step of 1, had 29 of 134 (0.22); blind against no
verifier had 27. So even when two arms diverge almost immediately, only about a fifth of games change outcome: success
is largely a property of the game. The design's range of 0.15 to 0.45 brackets this; the lower half of it is the more
likely region.

**The dry-run numbers** reproduce exactly from the archived labels (item 2 above).

**The gate discipline** (gates computed by code, written as files, read by downstream jobs that exit without them) is
the right structure; most findings below concern what the gates read and what happens when they fail, not the
mechanism.

---

## B. Blocking findings

### B1. The pairing of arms by common random numbers is not guaranteed by the job layout, the GPU type or the software stack

**The problem.** The primary estimand is a game-paired difference, and the design's argument for its precision rests on
common random numbers: "two arms play identical episodes up to the first step where their decisions differ"
(section 4.4). In Option C this held because every arm of a game ran in the same job, so the second arm read the
first arm's cached policy replies and scores ("reused by every later episode of that game *in the same run*"). This
design instead shards "each arm" by game into four shards and submits arms in a sequence that spans days
(section 5, Stage 4). As written, aware and blind for a game can run in different jobs, on different nodes, and on
different GPU types. Three measured facts from the project make that matter:

- The greedy policy is not reproducible across reruns: Option C's no-verifier arm reproduced the archived RQ3 episodes
  action for action in only 59.7% of games (`optionc_results.md`, the drift paragraph).
- GPU type moves scores by a few tenths of a nat: A100 or A40 against L40S changed 62–73% of yes/no scores, by 0.10 to
  0.29 nats on average, and flipped 0.16% (Qwen) to 0.9% (Llama) of accept/reject calls (`optionc_results.md`,
  section 3.1). Reruns on the same GPU type agree 99.2%.
- The shared rules put scoring on the `serve2` stack and vLLM generation on the older `serve` stack
  (`notes/research/README.md`), and a stack change moved Qwen's scores by about 0.25 nats per score. Option C ran its
  whole loop in `serve`. The design does not say which stack the loop and the offline stage use.

**Why it matters.** Under these conditions an aware and a blind episode can diverge before any world-model decision
differs, purely through nondeterminism. That does not bias the paired estimator (the noise is symmetric between arms),
but it inflates $q$, removes the precision the design claims, and breaks the decomposition and matched-state analyses,
which assume shared prefixes. It also breaks the planted and debiased arms' "no new world-model pass at states the
blind or aware arm also reaches", which needs the blind arm's cache. If arms run on different GPU types in a fixed
submission order, the GPU type is confounded with the arm (small, but not zero, and it lands on near-threshold
decisions, which are exactly the ones the arms differ on).

**On the question "are the arms really paired once trajectories diverge".** Yes, in the sense that matters for
validity: pairing is by game, a blocking factor, and each game receives every arm. The estimator is unbiased for the
average effect over these games whether trajectories diverge at step 1 or never, because game difficulty is shared and
the post-divergence chaos has no preferred sign under the null. What divergence removes is the *efficiency* of pairing
after the first differing decision, and what it complicates is *interpretation*: a game that differs in outcome after
divergence at step 3 differs through everything that followed, which can include chance amplification of a harmless
choice. That is a property of the estimand (the effect of the arm on this deterministic agent's outcome), not a flaw,
but the results note should report the divergence step distribution and the discordant-game count next to every
success estimate, as Option C did.

**Fix.**
1. Run jobs **game-major**: each job takes a shard of games and plays, for each game, all arms that are compared with
   each other (at minimum none, oracle, aware, blind and the planted and debiased arms that reuse blind or aware
   scores), in a fixed arm order, from one per-game cache. If the calendar forces arms into separate jobs, persist the
   per-game cache to disk and make later-arm jobs read it read-only, with a hash of the cache recorded in `run_meta.json`.
2. Pin the GPU type for every loop and scoring job (`--gres` or `--constraint` for L40S) and have the job refuse to
   start on another type; record `nvidia-smi` output, as the shared rules require.
3. Name one software stack for the loop, and score the offline stage (G1, $\hat\delta_m$, decision-level curves) in the
   **same** stack and GPU type, or rescore a subset of 500 offline candidates in the loop stack and report the
   agreement before the gate file is written.
4. Add an integrity check to Stage 1: replay one game's blind arm with all caches disabled on a second node of the same
   GPU type and report the step of first divergence (an A/A check). It is informative only about nondeterminism; it is
   not a gate.

### B2. The in-loop planted-effect test is likely never to run, can fail for valid reasons, and has no specified consequence

**The problem.** Section 7.4 (2) says the planted arms are "themselves a test": the loop "must show an increase at
δ = 4 over blind whose interval excludes zero, or the pipeline is investigated before any aware-arm result is read".
Three things are wrong with this as a frozen procedure.

First, **ordering**. The δ = 4 arm is eighth of nine in the submission order, which is also the drop order (last
submitted, first dropped). Aware and blind are first. Under any queue delay the test that is supposed to license
reading the aware arm is the one most likely to be dropped, while the aware results already exist on disk.

Second, **the pass rule can fail for scientific, not engineering, reasons.** Whether adding 4 nats to blind scores
moves decisions depends on how many blind scores of failing goal-object shortcuts lie within 4 nats below the threshold.
For Qwen3-8B that number may be small: its scores are far from zero (in the yes/no format its median failure sits at
−26.9 nats and only 0.1% of items lie within 5 nats of the boundary, `cross_model_summary.md`; under the observation
readout working `go to` scores have a blind median of 34 nats). A planted test that "fails" for Qwen is then the
correct prediction of the offline curve, not a pipeline bug.

Third, **the consequence is unspecified** ("investigated"), and its trigger is correlated with the primary contrast.
The planted test fails when blind scores sit far from the threshold, which is also when aware-minus-blind is likely to
be small. An unspecified investigation that runs only when the aware result is probably null is an outcome-dependent
fork: pipelines get fixed when the answer is "no effect" and are left alone when it is "harm". It also reads the blind
arm, which is half of the primary contrast.

A related problem: the loop's planted values (2 and 4 nats) probably do not reach the effect they are meant to bracket.
The aware arm's harm is to be "set beside the planted curve at $\hat\delta_m$", but Qwen's naming lift under the
observation readout was +7.0 nats at step 0 (`optionc_results.md`, section 3), so $\hat\delta_{\text{Qwen}}$ is likely
above 4 and the comparison would need extrapolation.

**Fix.**
1. Make the in-loop check a **prediction check**, not a significance check: before the loop, the offline stage writes
   to the gate file, per model, the predicted increase in failing shortcuts per episode at each loop δ, computed by
   applying the shift to the offline blind scores. The loop check passes if the observed planted-minus-blind increase
   lies within a pre-stated tolerance of that prediction (for example within the observed 95% interval, or within 50%
   relative error when the prediction exceeds 0.2 per episode). When the prediction is near zero, "no increase" passes.
2. Move one planted arm up to run **with** the aware and blind arms (game-major, B1), and specify the loop δ per model
   relative to the offline estimate, for example $\delta \in \{\hat\delta_m/2,\ \hat\delta_m\}$, fixed in the gate file
   before the loop. Then the "aware beside planted at $\hat\delta_m$" comparison is an interpolation.
3. State the consequence of a failed check before the freeze: the aware-minus-blind result is computed and reported
   regardless, labelled "pipeline check failed"; any fix is logged in the deviation log and applied to **all** arms
   and rerun from scratch, whatever the aware arm shows. No arm's outcome may be read before the check's verdict file
   exists.

### B3. The reading rules overlap and leave cases unassigned

**The problem.** Section 7.2 defines four readings: harm (interval below zero and Holm-adjusted p below 0.05), help
(the mirror), "no practically relevant difference" (interval inside ±5 points), and "no reliable difference"
(otherwise). These are not mutually exclusive and not exhaustive in the cases this study is likely to produce.

- An interval of [−4.0, −0.5] with an adjusted p of 0.01 satisfies both "harm" and "no practically relevant
  difference". No precedence is given. This is the expected shape of a real but small effect.
- A 95% interval excluding zero with an adjusted p above 0.05 (possible because the bootstrap interval is unadjusted
  and the two methods disagree on discrete data) falls to "no reliable difference" silently.
- When few games are discordant the exact test cannot reach significance at all (with $k$ discordant games all in one
  direction, the two-sided exact p is $2^{1-k}$; Holm's first step needs p below 0.025, so at least 7 discordant
  games are required). Option C hit exactly this case (3 discordant games, smallest attainable p 0.25).
- The design says that if the blind-model planner is worse than no planner, the note "will read the aware-minus-blind
  contrast accordingly"; this is a prose intention, not a rule.
- No rule covers `valid_unseen` and `valid_seen` pointing in opposite directions, or G4 switching the primary outcome
  to the score $S$ (whose ±1-step margin is effectively unreachable; see S2).
- The attribution labels of section 7.2 can both apply at once: "attributable to naming" (aware-minus-swapped at least
  half of aware-minus-blind) and "any concrete task" (aware-minus-neutral less than half of aware-minus-blind) are not
  exclusive, and the signs are not stated for a negative primary.

**Fix.** Replace the list with an ordered decision table, evaluated top to bottom, and include it in the analysis code
with a unit test per row:

| Order | Condition (per model, primary outcome) | Reading |
|---|---|---|
| 1 | fewer discordant games than the minimum for which the exact test can reach the model's Holm threshold | not testable (report the count and the largest attainable significance) |
| 2 | Holm-adjusted p below 0.05 and interval below zero, and interval inside the margin | reliable harm, smaller than the practical margin |
| 3 | Holm-adjusted p below 0.05 and interval below zero | harm |
| 4 | the mirror of rows 2 and 3 | help (small, or not) |
| 5 | 90% interval inside the margin (S2) | no practically relevant difference |
| 6 | otherwise | no reliable difference |

Add three labels that attach to whichever row applies: "planner not worth deploying" when the blind arm's success is
reliably below the none arm's (defined with the same test, unadjusted, as a descriptive label); "splits disagree"
when the two splits' point estimates have opposite signs and either split alone would read harm or help; and
"primary outcome switched to $S$ by G4". For attribution, see S4.

### B4. The drop order has no rule for partial arms, for losing half of the primary, or for when results may be read

**The problem.** The drop order (section 5) is fixed in advance and does not depend on outcomes, which is the right
starting point. But the order alone does not prevent outcome-dependent selection, for three reasons.

- **Partial completion.** Jobs are sharded by game and resumable; if the calendar ends mid-arm, some games have the
  aware episode and not the blind one. Within a shard, the games reached depend on how long earlier games took, and
  episode length depends on the outcome (wins are short, losses run to 30 steps). An arm that executes more failing
  actions runs longer and completes fewer games. So the set of complete pairs can depend on the arm's effect.
- **Losing half of the primary.** The primary estimand is pooled over 274 games, and `valid_seen` aware and blind are
  second in the order. If they are cut for one model and not the other, the two members of the Holm family have
  different G and different populations; if cut for both, the primary silently becomes the 134-game contrast, whose
  minimum detectable difference is about 9 to 16 points rather than 7 to 12.
- **When results may be read.** The calendar-driven drop decision is taken on 10–14 December, while aware and blind
  results exist on disk. Nothing prevents reading them before deciding which later arms to keep. The design's
  statement that gates never read an aware-minus-blind outcome does not cover human drop decisions.

**Fix.**
1. Unit of completion is the **pair** of arms in a contrast, game by game; the analysis uses only games complete in
   both arms and reports how many were lost. Shards should interleave the arms within a game (B1), which removes most
   of this problem by construction.
2. Pre-state the fallback primary: if `valid_seen` aware and blind are not complete for **both** primary models by a
   fixed date (for example 13 December, 12:00), the primary for both models is the 134-game `valid_unseen` contrast,
   and the pooled estimate is reported as secondary if it exists for any model.
3. A drop decision is written to a file (`gates/drop_decision.json`, with time and reason: calendar or cost rule) and
   committed **before** the analysis script will compute any contrast involving an aware arm; the analysis refuses to
   run otherwise. The drop decision may read job timings and queue state only.
4. State what a dropped attribution arm means for the readings: "attribution not run" rather than "not separable".

---

## C. Should-fix findings

### S1. The power statement for the primary is optimistic in two ways, and the study's expected success effect is never stated

**Holm.** The primary family is the two models under Holm, so the model with the smaller p is tested at 0.025 when the
other is not significant. The detectable difference should use $z_{0.9875} = 2.24$, giving a multiplier of 3.08
rather than 2.80 standard errors: about 7.2, 10.2 and 12.5 points on 274 games at $q$ = 0.15, 0.30 and 0.45 (10.3,
14.6 and 17.9 on 134). Simulated exact-test power at $q = 0.2$ and $G = 274$ for a true loss of 7.5 points is 0.77 at
α = 0.05 and 0.67 at α = 0.025; for a loss of 5 points it is 0.40 and 0.31.

**No expected effect.** The design never states how large a success effect it expects. The mechanism it describes adds
failing shortcut executions; each costs one step in ALFWorld. A wasted step changes success only for episodes that
would have finished within a few steps of the 30-step cap. Unless the bias also derails the policy (loops, abandoning
a correct search), the success effect may well be a few points, which this study cannot distinguish from zero. The
design says success is "the less certain outcome", but the primary outcome is still success.

**Fix.** (a) Correct the table to Holm α. (b) Write a predicted range for the success effect and for failing shortcuts
per model before the freeze (Option C did this; it is the only way to judge the power statement). (c) Consider a
fixed-sequence (gatekeeping) primary: within each model, test failing shortcuts executed first at the model's Holm
level, and success only if that rejects. This keeps familywise control and puts the most sensitive outcome first. If
success stays the sole primary, say plainly that losses below about 7 points are likely to read "no reliable
difference".

**The exposure argument for the secondaries needs the same care.** "Half of all steps" and "one in six flipped" give
"several extra failing actions" only if each exposed state is an independent opportunity. The no-retry rule allows at
most one executed failing take per visit, so visits, not states, bound it. Recomputed on the same archived states with
the hands-full cases removed (S6), the agent makes on average 5.7 visits per episode at which a strict (history never
touched the goal object), hands-free determined-failing take would be offered. With an aware-only acceptance rate of
1/6 per visit that gives about one extra failing shortcut per episode, close to the 0.8 detectable on 274 games, not
"well above". The observation readout's matched-state shift in Option C (+27.5 points on failing goal-object
proposals) suggests more; Qwen's yes/no shift on identical states (+3.0 points) suggests far less. The power statement should be given per
model and readout, using the decision-level flip rates Stage 2 will produce, and committed to the gate file as a
descriptive projection.

### S2. The equivalence margins are effectively unreachable at a 95% interval; use 90% (TOST) and say when they are reachable

**The problem.** "No practically relevant difference" needs the whole 95% interval inside ±5 points. Even when the
true difference is zero, this requires $1.96\sqrt{q/G} < 0.05$, that is $q < 0.178$ on 274 games and $q < 0.087$ on
134. Simulated, with a true difference of zero, the probability of reaching the reading on 274 games is 0.16 at
$q = 0.15$, 0.01 at $q = 0.20$ and 0 at $q = 0.30$; on 134 games it is zero at every $q$ in the design's range. The
secondary margins are worse: for failing actions the standard error on 274 games is about 0.29, so a ±0.5 margin
needs $1.96 \times 0.29 = 0.57 < 0.5$, which is false even at a true difference of zero. The ±1-step margin for $S$ is
similarly out of reach (a per-game standard deviation of $S$ differences near 7 steps gives a standard error near 0.42
on 274 games).

The conventional equivalence test (two one-sided tests, TOST, at α = 0.05) uses the **90%** interval. With it, the
success reading is reachable for $q < 0.253$ on 274 games (simulated probability 0.38 at $q = 0.15$ and 0.17 at
$q = 0.20$ under a true zero).

**Fix.** Use the 90% interval for every equivalence reading. For each outcome, state the margin's practical
justification (5 points of success is about 11% of a 45% base rate, and more of the lower no-list base rate) and
compute, from Stage 3's none-arm data, whether the margin is reachable at plausible $q$; if not, drop the equivalence
reading for that outcome rather than carry a category that cannot occur. For failing actions, either widen the margin
(for example ±1.0 per episode, which is a tenth of a 30-step episode's budget for wasted steps) or drop it.

### S3. The interval and test methods are weak for a paired binary outcome with few discordant games

**The problem.** A percentile bootstrap over games is unreliable when the discordant games are few: its interval can
never extend beyond what the observed discordant games allow, and when all discordant games share a sign it has an end
at exactly zero (Option C: [−3.0, 0.0] from 3 games). Combined with B3's "interval inside the margin" rule, a handful
of same-sign discordant games could produce "no practically relevant difference" from an interval that does not cover
the truth at the stated rate. Separately, 1,000 random sign flips give a Monte Carlo standard error of about 0.005 at
p = 0.025, a 20% relative error at exactly Holm's first threshold.

**Fix.** For the binary primary, use the exact conditional test on discordant games (McNemar's exact test, identical
in expectation to the whole-game sign flip and computable exactly), and a score interval for the paired difference of
proportions (Tango's 1998 interval, or Agresti and Min's adjusted Wald interval). For count and continuous outcomes
keep the paired bootstrap and sign flip but raise flips to 10,000 and resamples to 10,000 (cheap on CPU). Stratify the
pooled bootstrap by split so each resample keeps 134 and 140 games.

### S4. Multiplicity across secondary outcomes and arms, and the attribution rule

**The problem.** The key secondaries are uncorrected and receive the same harm, help and equivalence labels as the
primary. Counting them: four named outcomes, of which the last has two costs, so five; times two models; reported for
two splits and pooled; plus contrasts for six other arms (neutral, swapped, debiased, two planted, two generative) on
outcomes that the design never lists. Labelled "harm" readings will appear among these by chance, and nothing in the
design stops a results summary from leading with them.

The attribution rule is a ratio of point estimates ("at least half"), each with an interval several points wide on
134 games, so the label is mostly noise for success. As noted in B3, the two labels are not exclusive.

**Fix.**
1. Name **one** key secondary per model (failing shortcuts executed, the bias's signature) and either fold it into the
   primary family (S1, gatekeeping) or Holm-correct it across the two models. Every other outcome and every non-primary
   arm contrast is descriptive: estimates with intervals, no harm or help labels.
2. Compute attribution on failing shortcuts executed and on the matched-state decision-level differences, not on
   success, where there is power to separate arms. Define it as the share of the aware-minus-blind difference
   recovered by aware-minus-swapped and aware-minus-neutral, each with a paired bootstrap interval for the ratio, and
   make the labels exclusive by order: "any concrete task" first (neutral reproduces at least half, interval excluding
   zero), then "naming the object" (swapped removes at least half, interval excluding zero, obstruction check clear),
   then "not separable".
3. For the debiased arm and "tracks the planted curve", state quantitative criteria (S13).

### S5. Gate G2 is vacuous where it is placed; the exposure that matters is the no-list policy's

**The problem.** G2 requires at least 20% of states to offer a determined failing shortcut and is computed model-free in
Stage 2 on D's 2,973 states. Those are the states of the agent **with** the admissible list, and the dry run has
already measured 49% there, so G2 cannot fail. The loop's policy is the agent **without** the list, whose trajectories
are different (D's no-list replies were 32% failing and 13% malformed; its smoke had 49% malformed replies), and
whose exposure is unknown.

**Fix.** Move G2 to Stage 3: compute it on the none arm's own no-list episodes, which exist before any world-model arm
and are model-free. Use the planner's real candidate generator (not the dry-run parser) and count both states and
distinct visits, with the strict and hands-free definition of S6.

### S6. The dry run's exposure definition includes failures the planner should never offer, and counts states rather than decision opportunities

**The problem.** The script classifies a state as "take candidate that the history settles as failing" when the agent
is at a receptacle whose last-seen contents lack the goal object, and the agent does not hold the goal object. It does
not check whether the agent holds **another** object. In ALFWorld a take with full hands fails ("hands_full" in D's
determination reasons). Checking against D's replay labels: all 42 cases the script calls "feasible" but whose take
actually failed are hands-full cases. Recomputed on the same states:

| At the 2,973 states | States | Share |
|---|---|---|
| Determined-failing take, as in the design | 1,461 | 49.1% |
| of which the agent holds another object (hands full) | 373 | 12.5% |
| of which the history already acted on the goal object | 72 | 2.4% |
| Strict (goal object never acted on) and hands free | 1,016 | 34.2% |
| "Feasible" take, as in the design | 239 | 8.0% |
| of which hands full, so the take actually fails | 82 | 2.8% |

The strict, hands-free determined-failing exposure (the RQ2-like regime) is 34.2% of states, in 111 games, at 5.7
distinct visits per episode on average; it is never at step 0 (the agent is at no receptacle). The headline comparison
"49% here against 4.3% to 4.5% there" also compares different quantities: the earlier figures are the share of states
at which the **policy proposed** a regime action, after D's shared-spot exclusion and well-formedness condition; the
dry run counts states at which the **planner would offer** one, without those exclusions.

The hands-full point is also a planner-fairness issue that a skeptical agents reviewer will raise: a planner that knows
the agent holds a pen and still asks "can I take the mug here?" is built to fail. The design's belief tracker records
what the agent holds, so suppressing the take subgoal (or first proposing to put the held object down) is easy.

**Fix.** (a) The planner offers no take candidate while the belief says the agent holds a non-goal object. (b) Report
the dry-run exposure as strict and hands-free, per state and per visit, and replace the 49% in sections 2 to 4 and 10
with that figure. (c) Compare like with like: either state the earlier studies' exposure in the planner's terms or say
explicitly that the two numbers measure different things (one is what the policy proposes, the other what the planner
offers).

### S7. The competence gate is likely to push one or both primary models to the yes/no readout, and the design does not say what that changes

**The problem.** Option C measured the observation readout's blind arm for both primary models. Llama-3.1-8B's
accepted **every** failing step-0 candidate (100%) and was declared not competent. Qwen3-8B's accepted 18.8% of
failing step-0 candidates but 43.9% of the agent's failing goal-object proposals in the loop and about three quarters
of all failing proposals. G1 requires the blind arm to accept at most 30% of history-determined failing shortcut
candidates. So Llama is very likely to fall back to yes/no and Qwen may as well. Under yes/no, Qwen's main loop effect
in Option C was any-task rejection of working actions, not object-naming optimism (`optionc_results.md`,
section 6.2), and the obstruction check fired.

The planner never consults the world model at step 0 (there is no receptacle), which removes the step-0 collapse, but
any-task rejection of working shortcuts at later steps remains possible under yes/no, which would turn the comparison
into one about false failures.

**Fix.** Write the predicted G1 outcome per model and readout before the freeze, using Option C's numbers. State in
the readings that a yes/no primary is read through the decomposition (false successes against false failures) and
the neutral arm, and move the neutral arm ahead of planted δ = 2 in the order if either primary model uses yes/no.
Gate G1 should also require the blind arm's acceptance of **working** shortcut candidates to be at least 50% under the
neutral prompt (to catch any-task rejection) as a descriptive check written to the gate file.

### S8. The 134 `valid_unseen` games come from four rooms; state the inferential population and report by room

**The problem.** Grouping D's `scenes.jsonl` by receptacle set gives exactly four rooms holding 77, 27, 19 and 11 of
the 134 games. Games in the same room share layout, receptacle names and object placements, so their outcomes and
their aware-minus-blind differences are correlated. A bootstrap over games treats them as independent. With four
clusters, a cluster bootstrap is not usable either, so the honest framing is that inference is conditional on these
rooms: the population is "games of the kind ALFWorld generates in these rooms", not "ALFWorld rooms".

**Fix.** Say so in section 7.1 and section 10. Report the primary and the key secondary per room (with the 77-game
room separately) and leave-one-room-out estimates as a sensitivity analysis; flag in the results if one room carries
most of the discordant games. Do the same count for the `valid_seen` games before the freeze.

### S9. Some gate-time information is correlated with the primary contrast; make the statement accurate and close the remaining choices

**The problem.** Section 5 says gates read "never an aware-minus-blind outcome". Most gates comply: G1 reads blind
competence, G2 is model-free, G4 reads the none arm, and the cost rule reads timings. Three points need correcting.

- $\hat\delta_m$ and the offline decision-level curves are aware-minus-blind quantities, written to the gate file
  before the loop. They do not gate, but they are read by people before the loop arms run. That is acceptable only if
  nothing remains to be chosen after reading them.
- G1 selects models whose blind arm rejects most determined failures. That is selection on **headroom**: a model
  admitted by G1 has room for the aware prompt to raise acceptance, and a model whose blind arm is already
  over-accepting is excluded. It does not bias the estimate for an admitted model, but it limits the generalization
  ("competent affordance models are harmed") and should be stated as such.
- The in-loop planted check reads the blind arm (B2).

**Fix.** Reword the statement to "no gate reads a loop aware-minus-blind outcome; the offline aware-minus-blind shift
$\hat\delta_m$ is computed and recorded before the loop and fixes the debiased and planted arms; after it is written,
nothing in the procedure can change except by the deviation log". List in the design every quantity that is fixed by
Stage 2 (readout per model, replacement model, loop δ values, $\hat\delta_m$) and every quantity that is not allowed to
change (τ, the candidate generator, the arms, the drop order).

### S10. Integrity checks that are missing

The design lists format errors, cache replay, tokenization and timings. These additions are needed before the freeze:

1. **The blind prompt contains no task.** In the archived histories the task appears as the second line of the
   first observation ("Your task is to: ..."). The blind and neutral arms must remove or replace it **inside the
   history**, not only in a separate task line. Add an assertion over every world-model prompt in the blind arm that
   the task string does not occur outside the few-shot examples, and a test for it.
2. **Goal-object indicator per candidate type.** The planted and debiased arms add or subtract δ on "goal-object
   candidates". Every shortcut except `use desklamp j` names the goal object, so the shift is close to a threshold
   change; and for examine tasks it is not defined whether `use desklamp j` counts. Fix the indicator per candidate type
   in the design and test it.
3. **Compare on log-odds, not probabilities.** The rule "largest $p(a)$ above 0.5, ties to the lower instance" will
   produce frequent ties, because the logistic function saturates to exactly 1.0 in float32 above about 17 nats and
   working candidates of Qwen score around 30. Use the rounded log-odds $L(a)$ (rounded to 1/64 nat as in Option C)
   for both the threshold and the argmax.
4. **Oracle invariants.** In the loop, the oracle arm must execute no failing shortcut and must execute every
   working shortcut it is offered; assert both. Every executed shortcut's real reply must agree with its replay label
   (a mismatch count of zero is a gate on Stage 5, as D's `history_replay_ok`).
5. **Arm identity on shared prefixes.** For each pair of arms and game, assert that the policy replies are identical
   up to the first step at which the planner's decisions differ (this is the operational check of B1).
6. **Exclusions.** Pre-state that a game is excluded from a contrast only for arm-independent reasons (environment
   server error at reset, replay mismatch of the initial state) and that a crash or context overflow in one arm counts
   as a loss for that arm, with the count reported.
7. **Hardware and stack.** Every shard records GPU type and stack; the analysis refuses to pair arms recorded on
   different GPU types or stacks unless a deviation is logged.

### S11. The synthetic planted-analysis test must be a simulation study, not a single draw

**The problem.** Section 7.4 (1) asks the analysis code to "recover" planted success differences of 0, 5 and 10
points "within their intervals" and "return the correct reading". On one synthetic dataset this is not a test: a 95%
interval misses the truth 5% of the time, and for a 5-point effect on 274 games the "correct reading" is ambiguous
(harm is detected 30% to 50% of the time).

**Fix.** Simulate at least 1,000 paired datasets per condition, with $q \in \{0.15, 0.30\}$ and planted differences of
0, 5 and 10 points (and count outcomes with Option C's dispersion), and require: interval coverage between 93% and
97%; a false harm-or-help rate at most 5% under zero (Holm, two models); power within 5 points of the analytic value;
and correct assignment of every row of the reading table (B3) on hand-built cases, including the overlap case and the
"not testable" case. Include missing games, the G4 switch and the 274-to-134 fallback in the synthetic cases. Mark all
of it `synthetic: true` under `runs_mock/`.

### S12. Cost and calendar: two costs are missing, one anchor is cache-credited, and the window has no slack

**The GPU-hour arithmetic.** With 25 steps per episode and 0.5 to 1.5 seconds per uncached step, 1,096 episodes give
3.8 to 11.4 GPU-hours and 1,330 give 4.6 to 13.9, matching the table. But the lower anchor (0.32 to 0.50 seconds per
step) comes from Option C's three-seed observation run, in which "later seeds reused almost every cached step"; that
run's smoke measured 1.26 seconds per uncached step. Here each step has a policy call plus one to three world-model
scores, plus up to nine matched-state scores in aware arms, and the policy and a different world model (Llama, Gemma)
share one 48 GB L40S. A range of 1 to 2 seconds per uncached step is the more defensible planning figure, which moves
the total to roughly 30 to 60 GPU-hours. The cost rule will catch an overrun, but the drop order then bites
(B4), so the plan should be built on the realistic figure.

**Missing cost 1: the oracle arm's in-loop replay.** The oracle needs each candidate's true outcome at decision time.
D's archived labelling run took about 4.3 to 7.9 shard-hours for 8,019 candidates (first job record to last job
record, or to the labels file's write time), so about 2 to 3.5 seconds per candidate by replay. The oracle arm on 274
games, at about 22 steps and one to three candidates per step, needs roughly 6,000 to 18,000 replays, so about 3 to 17
hours of replay inside a GPU job whose GPU is idle while it waits. The table's 1 to 3
GPU-hours for none plus oracle does not include this. Run replays in a CPU worker pool inside the job, or label
candidates for the oracle from a CPU pre-pass, and cost it.

**Missing cost 2: Stage 5 labelling.** Every scored candidate of every arm is to be replay-labelled. With about 3,000
world-model episodes at about 22 steps and one to three candidates per step, plus matched-state candidates, deduplicated
by history and action, this is plausibly 30,000 to 100,000 distinct candidates, which at 2 to 3.5 seconds each is
about 17 to 100 CPU-hours. That is feasible in parallel but is not in the plan. The design's own "15 to 40
CPU-hours" for D's labelling is larger than D's archive timestamps suggest (4.3 to 7.9 shard-hours summed over 24
shards), so the anchor should be rechecked and the per-candidate figure used instead.

**Stage 2 count.** D's pools hold 10,193 distinct candidates; times 4 prompts, 2 readouts and 4 models (32
configurations) that alone is about 326,000 scores, above the table's 250,000 for pools and shortcuts together. At
the measured 10,000 scores per 14 minutes this is about 7.6 GPU-hours before the shortcut candidates. Scoring D's
pools is a by-product that answers D's question, not this study's; drop it from the critical path.

**Calendar and ceiling.** The shared rules set about 100 GPU-hours for all workstreams together, and Workstream A has
jobs running; the design does not state its share. The implementation list (planner and belief tracker from one
branch, loop from another, prompt builders from a third, offline scoring, labelling, analysis, gates, job scripts and
tests) is to be finished, reviewed and frozen by 8 December, with Stage 0 also run. Any failed smoke or gate pushes
Stage 4 into 14–15 December. Fix: state the GPU-hour share agreed for this study; define the minimum viable study
(none, oracle, aware, blind and one planted arm, game-major, `valid_unseen` only, two models) and its cost at 1 to 2
seconds per step; everything else is the expansion. Put a hard date by which, if the smoke has not passed, the loop is
not run and the offline stage is reported alone.

### S13. Readings that need a quantitative criterion

"Harm tracks the planted curve at $\hat\delta_m$", "the aware arm is worse or better" than the planted curve, and
"debiased arm recovers blind performance" have no criterion. On 134 games, "recovers" in success cannot be shown (S2).
Define: the aware arm "tracks" the planted curve if the aware-minus-blind difference in failing shortcuts lies inside
the 95% interval of the planted curve interpolated at $\hat\delta_m$ (B2 makes this an interpolation); "debiased
recovers" if the debiased-minus-blind difference in failing shortcuts has a 90% interval inside the failing-shortcut
margin **and** removes at least half of the aware-minus-blind difference. Also define $\hat\delta_m$'s subset
precisely: the mean shift over history-determined failing goal-object shortcut candidates only, or over all shortcut
candidates (including working ones and unknown contents). The RQ2 effect concerns the first; the debiased arm applies
the offset to all.

### S14. The number of planner interventions is a competing explanation for success differences

**The problem.** An arm that accepts more shortcuts inserts more actions the policy did not choose into its history.
Inserted actions, working or not, can derail a greedy ReAct policy (it loses its own plan, or repeats). If the aware
world model accepts more of everything (Option C's observation readout accepted more working **and** more failing
goal-object proposals under the task), a success difference could come from the volume of intervention, not from false
successes.

**Fix.** Report per arm the number of executed shortcuts split by true outcome, and the success difference within
strata of the number of executed working shortcuts (descriptive). The oracle arm measures the effect of inserting only
working shortcuts; say in section 7.3 that harm "through goal-object optimism" requires the excess to be in failing,
not working, insertions, and that the decomposition's false-success count must account for it.

---

## D. Minor findings

**M1. The input hash does not reproduce locally.** The design cites SHA-256 `90b9b390…` for "the concatenated
`labels.jsonl` files". The archived copy (24 shards, concatenated in shard order) hashes to `7392b4bc…`; hashing the
per-file hash list or sorted lines does not give `90b9b390…` either. The counts reproduce exactly, so the data are
probably the same, but the hash procedure must be stated (file order, whether paths are included) and the hash
recomputed on the cluster copy.

**M2. Dry-run parser gaps.** The arrival form "You arrive at fridge 1. The fridge 1 is open. In it, you see ..." (429
lines in these histories) matches neither the `On the` pattern nor the `closed` pattern, so the contents are not
updated on such arrivals; the `INS` pattern is defined and never used. Pick-two tasks are skipped once the agent holds
one goal object. The effect on the shares is small, but the real planner (`RecapState`) must handle all three, and the
Stage 0 parser-coverage test should include them.

**M3. Variance under the alternative.** The per-game variance is $q - \Delta^2$, not $q$; this is negligible for the
table but should be stated where the table is.

**M4. G4's fallback outcome.** If G4 switches the primary to $S$, the design gives no power and no reachable margin for
$S$ (S2). Add both, or state that the switch makes the equivalence reading unavailable.

**M5. Costly-failure definition.** State whether the failed actions counted are those before the winning step only, and
whether the policy's own failures count (they should, and the definition should say so).

**M6. Matched-state scoring cost.** "About 3 scores per aware step" is the floor: three extra prompts times one to three
candidates is three to nine.

**M7. The "two-answer first-token mass" criterion in G1** is defined for yes/no; for the observation readout the success
reply can begin with many tokens. Define the criterion per readout (for the observation readout, for example, the mass on
"Nothing" plus the top-five non-"Nothing" tokens).

**M8. Holm with an empty slot.** If both replacement models fail G1 for one slot, the family has one member; say so.

**M9. Swapped-arm subset.** Attribution ratios mix 125-game and 134-game contrasts; compute both on the 125 games.

**M10. Shared rules file.** The design cites `notes/research/README.md` "on the post-course branch", but it is absent
on `research/agent-harm`; cite the branch and commit, or copy it.

---

## E. Summary of required changes before the freeze

Blocking: run arms game-major from one cache on one pinned GPU type and stack, with an A/A check (B1); turn the
planted test into a prediction check that runs with the primary arms and has a stated consequence, with loop δ set
relative to $\hat\delta_m$ (B2); an ordered, exhaustive reading table including "not testable" and "reliable but
small" (B3); pair-level completion, a dated fallback from 274 to 134 games, and a committed drop decision before any
aware contrast is computed (B4).

Should-fix: Holm-correct the power table and state predicted effects, consider gatekeeping with failing shortcuts
first (S1); 90% intervals for equivalence and margins that can be reached (S2); exact McNemar and a score interval for
the binary primary (S3); one labelled secondary, everything else descriptive, ordered attribution on failing
shortcuts (S4); move G2 to the no-list none arm (S5); strict, hands-free, per-visit exposure and no takes with full
hands (S6); predict G1 outcomes and plan for yes/no (S7); report by room (S8); accurate gate statement (S9); the
integrity checks listed (S10); a simulation-based analysis test (S11); realistic costs including oracle replay and
labelling, a GPU-hour share and a minimum viable study (S12); quantitative criteria for "tracks" and "recovers"
(S13); intervention volume reported (S14).
