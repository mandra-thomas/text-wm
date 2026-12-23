# QFL: the question-free closed loop in DepDAG (design, frozen)

Status: version 4 of 2026-12-23, design only, frozen at the annotated tag `research-QFL-design-frozen-2026-12-23` on
branch `research/paperA-QFL`. Nothing is implemented under this tag, nothing has been scored and no QFL job has been
submitted. Every choice is fixed. The design was reviewed twice by independent reviewers, revised after each review, and
the final revision was confirmed by a third, diff-only review before the tag. This note is the complete frozen text: the
reviewed version 4 inherited several sections from versions 2 and 3 by reference, and those sections are written out
here in full. Section 14 lists the clarifications recorded at the freeze (before any data; no design change).

Branch base: `research/paperA-downstream` at commit `0f208e3`, which holds the DS-CL and B1 code and records that QFL
reuses unchanged (`wf/research/ds_pa/`, `wf/research/ds/`, `data/ds_pa/dscl_calib_v1.json`,
`notes/research/DS/10_dscl_design.md`, `notes/research/DS/12_format_audit.md`,
`notes/research/DS/dscl_depdag/metrics.json`).

Files frozen with this note (same folder):

- `QFL_cards.json`, the card parameters of §12, SHA-256 `1473f4b96b9262b0794f04f9b59e87e70356f1912304cc3a30b3f7118928f14d`.
- `QFL_readings_spec.py`, the reading predicates of §5, the decision lists of §11 and the combination rule, as a
  standalone module that the analysis code must reproduce (§12, test 7), SHA-256
  `8cdbbc88e9c998feb7a15222064b3c7574564f353a4d6154246f12c08307cd33`.

Seeds: development 31221001, confirmatory 31221002, analysis 31221003, load smoke 31221004 (§2).

---

## In plain words

DepDAG is a small crafting world with exact rules: to craft an item, the workshop must hold its ingredients, which must
themselves be gathered or crafted first. An agent works through a dependency chain toward a goal item. At each step a
proposer lists candidate actions, a language-model verifier scores whether each candidate would succeed, and the loop
executes the first candidate that the verifier accepts. A good verifier saves interactions by rejecting actions that
would fail.

In the earlier closed-loop study (DS-CL), the verifier was asked a yes/no question ("will this action succeed?"). When the
prompt also stated the agent's true objective, Qwen3.5-9B used 2.68 more interactions per episode than with a goal-blind
prompt: the task line made the verifier worse at its job. One explanation is that the model reads the yes/no question as
"does this advance my task?" rather than as a prediction of the environment. If that were all, the cost would vanish when
the verifier is asked no question at all.

QFL removes the question. The verifier's score becomes the model's own prediction of the workshop's next reply: the
log-odds that the reply begins like "You craft 1 X." rather than "Nothing happens.". A logged-state rescoring (B1) already
showed most of the yes/no cost with this readout on fixed states. QFL asks the closed-loop version on fresh episodes:
does the true task line still raise interactions per episode when the verifier reads outcomes instead of answering a
question? The same episodes also run the yes/no verifier, so the difference between the two readouts (the readout
interaction) is measured directly, and the yes/no arms replicate DS-CL on new episodes. Four models are run, each
reported separately, against two references (the goal-blind prompt and a neutral task line).

---

## 0. What B1 shows (post hoc, descriptive; a reading aid, not a result)

**What B1 is.** B1 rescored the 1,031 logged confirmatory DepDAG states (150 games, 5 candidates each, `depdag_v1`) with
Qwen3.5-9B, replacing the yes/no question by a question-free readout. The prompt ends with the two possible workshop
replies ("You craft 1 X." / "Nothing happens.") and "Next observation:"; the score is the log-odds of the first token of
the success reply against that of "Nothing happens.". Thresholds per prompt condition were fit on the qualification
states at a 10% false-acceptance rate, and the policy pv10 executes the first candidate (in rank order) scoring above its
threshold, else the rank-1 candidate. The frozen primary, against the goal-blind prompt, is $+0.433$ [0.273, 0.593] more
failing executions per episode for the true objective (yes/no on the same states: $+0.507$). At the 20% operating point
it is $+0.033$ [$-0.113$, 0.180].

**What B1's summary statistics show.** Within-state discrimination falls (within-state AUROC 0.883 for blind, 0.847 for
the true objective, difference $-0.043$ [$-0.054$, $-0.033$]); acceptance of failing crafts of the goal item, at each
condition's own threshold, falls from 15.2% to 2.7% (554 candidates); fallback states (all candidates rejected) double,
10.6% to 23.0%. **None of this is specific to the question-free readout.** On the same states the yes/no readout also
lowers goal-item failure acceptance (20.6% to 5.1%) and raises the true-objective threshold by a similar amount (0.97
nats, against 1.02 for the outcome readout).

**How the $+0.433$ is composed.** Three post hoc readings, all from the frozen items, B1's score files and B1's frozen
thresholds (pre-freeze CPU checks), agree that B1 has the yes/no composition, shifted a little from inflation toward
fallback.

*(a) The paper's class rule.* Applying the paper's own class rule (`analyze_hx.classify_change`, validated because it
reproduces the paper's yes/no class table exactly) to both readouts gives the split below, in failing executions per
episode, true objective minus goal-blind, whole-game bootstrap intervals (descriptive).

| Class (paper's rule) | Question-free readout (B1) | Yes/no readout (same states) |
|---|---:|---:|
| Fallback | +0.533 [0.427, 0.653] | +0.453 [0.333, 0.587] |
| Inflation | +0.147 [0.087, 0.207] | +0.220 [0.153, 0.293] |
| Suppression | +0.107 [0.060, 0.160] | +0.187 [0.120, 0.260] |
| Other | −0.353 [−0.460, −0.260] | −0.353 [−0.453, −0.260] |
| Net | +0.433 | +0.507 |

Inflation's interval excludes zero under both readouts. An earlier draft's statement that the increase arrives "entirely"
through fallback was wrong.

*(b) Net of cancelling terms.* A split by selection mode (positively accepted $-0.020$, via fallback $+0.453$) is a net,
not an attribution. Crossing the class of the executed failing action with how it was chosen shows what cancels:

| Executed failing action | Positively accepted | Via fallback |
|---|---:|---:|
| Goal-item craft | −0.307 | +0.233 |
| Goal-chain intermediate | +0.233 | +0.087 |
| Other non-goal | +0.073 | +0.053 |
| Swapped item (craft of the swapped goal item itself) | −0.020 | +0.080 |

Positive acceptance of failing actions other than the goal item rises by about $+0.29$ per episode; fewer accepted
goal-item failures ($-0.31$) offset it. That is inflation, cancelled, not absent.

*(c) Threshold, not score suppression.* In score terms the true objective raises working candidates (mean $+0.52$ nats),
raises failing non-goal candidates more ($+0.89$), and moves failing goal-item crafts by $-0.15$. Matching the same 10%
false-acceptance target therefore forces the true-objective threshold $1.02$ nats higher (0.906 to 1.922). Scored against
the goal-blind threshold, goal-item failure acceptance goes from 15.2% to 13.2% (not to 2.7%) and working-candidate
acceptance rises (56.6% to 67.7%). About 80% of the goal-item drop and all of the working-candidate "suppression" are the
higher threshold; the threshold rises because failing non-goal scores rise more than working ones, which is the loss of
within-state discrimination seen from the other side. With the true line scored against the blind threshold, the logged
cost is $+0.200$ failing executions per episode (yes/no: $+0.333$).

*(d) Privileged restorations on logged states* (margin-space edits as DS-CL). Restoring inflated scores removes $0.180$
of the $0.433$ gap (42%); restoring suppressed candidates removes $0.640$ when the edit covers all feasible candidates
(the DS-CL edit) and $0.567$ when it covers useful ones only. On yes/no the same edits give $0.280$ (which matches the
paper's logged inflation-restoration figure), $0.693$ and $0.593$. The restorations are counterfactual edits, each
applied alone to the logged states; they are not additive shares of the gap, so they need not sum to 0.433 (the
all-feasible suppression edit removes 0.640, more than the whole gap, because it also corrects candidates the blind line
handles no better).

**The paper's in-loop suppression figure ($0.040$).** The project's records describe it as the fixed-trajectory splice of
suppressed useful actions in failing selections per episode ($-0.040$ fails per episode against sham $+0.007$), a
different quantity from DS-CL's margin-space edit; neither definition above reproduces it. QFL neither reproduces nor
cites it. An earlier description of it ("raw log-odds re-decided at the aware threshold") had no record behind it and is
withdrawn.

**Consequences for QFL.** Explanation Q (the cost is the yes/no question read as "does this advance the task?") is
already disfavoured on logged states: B1 keeps 85% of the yes/no logged effect with the same composition. QFL's
information gain is therefore mainly whether the cost survives in the loop, where suppression and fallback change which
states are visited, and on fresh episodes. No sentence of the paper changes on Section 0 alone (§11).

## 1. Question and competing explanations

**Question.** In the sequential DepDAG loop (score candidates, execute, observe the reply, update the history,
regenerate candidates), does the true task line still raise the number of interactions per episode when the verifier's
feasibility estimate comes from the question-free outcome continuation instead of a yes/no question?

**Why it matters.** The paper's one closed-loop cost (Qwen3.5-9B: none 16.60, blind 8.80, true objective 11.48, oracle
5.66; $+2.68$ [2.37, 2.99] interactions, 34.3% of the blind benefit lost) rests on a yes/no question that can be read as
task progress, which the paper's limitations note.

**Competing explanations.**

- (Q) Question reading: predicts outcome-readout true minus blind near zero while the yes/no arms on the same episodes
  reproduce DS-CL, so the readout interaction is negative.
- (C) Content dependence: the objective distorts the predicted transition itself; predicts a positive outcome-readout
  cost of comparable size and an interaction inside the equivalence bounds.
- (F) Fallback architecture: the cost runs through first-acceptable-with-fallback to a goal-first list; predicts a cost
  under A1 that shrinks under argmax (A2) and fallback-to-highest-score (A3).
- (T) Threshold composition: per-condition false-acceptance matching moves the true-objective threshold up (Section 0c);
  predicts a smaller cost when the true line is scored against the blind threshold (common-threshold arm) and dependence
  on the operating point (20% arms).
- (N) Line presence: predicts true minus neutral much smaller than true minus blind.

The support conditions of each explanation are stated in §5 in terms of the exclusive readings.

## 2. Environment, episodes, proposer, identifiers

DepDAG (`dep_env.py`), exact transitions and cost-to-go, six cells (depth 2, 3, 4 times explicit inventory or
history-only), budgets 14/22/32 (`BUDGETS`). Proposer: the DS-CL rule `topdown_chain_candidates` (goal craft first, then
chain crafts top-down, then missing gathers; no oracle access). It was chosen because it is the proposer of the result
tested; the LLM proposer failed its competence gate (DS-CL-LLM).

**Seed-specific identifiers.** A QFL spec builder `qfl_specs(n_per_cell, seed, phase)` names games
`qfl_{phase}_{mode4}_d{d}_{ei:03d}` with `phase` in {`dev`, `conf`}, sets the partition field to `dev` or
`confirmatory` accordingly, and derives the episode seed as the first 8 hex digits of SHA-256 of `"{seed}|{game_id}"`
(as `build_specs`). The load smoke (§7) uses phase `load`, root `qfl_load/` and ids `qfl_load_{mode4}_d{d}_{ei:03d}`.
Outputs go to separate roots per phase (`qfl_dev/`, `qfl_conf/`, `qfl_load/`), and every key (done markers, score cache,
episode records) carries model, readout, phase and seed.

**Seeds and register.** Development 31221001; confirmatory 31221002; analysis (bootstrap, sign-flip and the re-score
subset) 31221003; load smoke 31221004. The date-like seeds of an earlier draft were abandoned because another study uses
20261224 and 20261225. Collision check (22 Dec): a search for `3122100[0-9]` over the project's design folders, run
records and status files, this repository and every study worktree finds the seeds only in QFL files; the two other
matches are digits inside floating-point numbers in two metrics files, not seeds. The four seeds are entered in the
project's seed register before the tag.

**Disjointness (pre-freeze CPU check).** The 1,260 QFL specs (60 development, 1,200 confirmatory) have 1,260 distinct
content hashes, zero id and zero content overlap with DS-CL confirmatory (seed 20261218) and the DS-CL development sets
built with seeds 20261219 and 20261220, and no development–confirmatory overlap. Test (4) repeats this, adds `depdag_v1`
(overlap on goal, depth, mode and initial inventory) and extends the check to the `load` phase and seed 31221004.

## 3. Readout, calibration and the existing frozen thresholds

**Readouts.** For history $h$, action $a$, readout (outcome or yes/no) and prompt line $c$ (blind, true, neutral,
swapped), the outcome prompt is `outcome_messages(st.messages_for(a, c))` and the yes/no prompt is `st.messages_for(a,
c)` unchanged. The outcome prompt keeps the frozen DS-CL prompt, replaces the system prompt's last sentence by "Reply
with the workshop's next observation and nothing else.", and replaces the yes/no question by a list of the two possible
replies ("You craft 1 X." or "You gather 1 X.", and "Nothing happens.") followed by "Next observation:". The outcome
score is

$$L^{\text{out}}_c(h,a) = \log P(\text{first token of the success reply}) - \log P(\text{first token of ``Nothing happens.''}),$$

and the yes/no score is the frozen $\log P(\text{Yes}) - \log P(\text{No})$, both rounded to 1/64 nat.

**Shared readout definition.** This is the reference definition of the question-free readout for the concurrent
closed-loop designs. A separate study under design (CLX) wrote a question-free readout that differs in three ways: it
replaces "Question: … Answer:" by "Next observation:" without listing the two replies, it scores the full success and
failure replies as teacher-forced continuations (two query-equivalents), and its failure string is class-specific rather
than always "Nothing happens.". QFL does not change its readout, which is B1's. A comparison of the two studies is
therefore a comparison between settings and readouts, not a transfer, unless CLX adopts this definition.

**Calibration: DS-CL's rule, a declared departure from the format audit's §5.3.** G1 is the qualifier of
`12_format_audit.md` §5.3. Calibration follows DS-CL's rule, deliberately not §5.3's, so that the calibration source
matches the result tested. §5.3 fits τ "per format and per condition on that condition's qual failing scores" and says
"Do not fit τ on confirmatory labels". QFL instead fits per-model, per-line conservative thresholds at false-acceptance
rates 0.10 and 0.20 on the infeasible candidates of all 210 prior-wave `depdag_v1` games
(`existing_data.threshold_for_rate(..., conservative=True)`), as DS-CL did for its yes/no thresholds
(`data/ds_pa/dscl_calib_v1.json`). Those 210 games include the 150 games that were confirmatory in B1, so QFL's outcome
thresholds use labels that §5.3 kept out. The reason is identification: DS-CL's $+2.68$ was produced with this rule, so
only with this rule is the readout the one thing that changes between DS-CL and QFL's outcome arms. The cost of the
departure is that QFL's outcome thresholds differ slightly from B1's qual-only thresholds (blind 0.844 against 0.906; true
1.875 against 1.922), so QFL's arms are not B1's policy. Loop states are not used for calibration: that would change the
calibration source as well as the readout, so a change in cost could not be pinned on the question, and it would need
task-line scores on development data.

- Yes/no readout: `dscl_calib_v1.json` unchanged (all four models are in it).
- Outcome readout: the same rule applied to outcome scores. The rule is validated on CPU: applied to the archived yes/no
  scores it reproduces every frozen Qwen3.5-9B yes/no threshold exactly (pre-freeze CPU check).
- Qwen3.5-9B: the outcome scores already exist (B1's qualification, development and confirmatory outcome scores; 7,160
  per line, none missing). They give outcome thresholds at 10% of 0.844 (blind), 1.875 (true), 0.875 (neutral) and 2.156
  (swapped), and at 20% of 0.016, 0.969, −0.141 and 1.328.
- The other three models: outcome scores on `depdag_v1` are produced in the qualification phase (§6), and their
  thresholds are frozen with SHA-256 in that model's run folder before that model's first development episode.

The Qwen3.5-9B values above are fixed by this note; the freeze script recomputes them and records the threshold file's
SHA-256 (§14, clarification 3). Realised loop acceptance rates are reported per arm (calibration drift, as DS-CL's first
caveat). Platt maps are not used.

**What has been read.** The aware-minus-blind contrast on the calibration data was read for Qwen3.5-9B: it is B1's result
(§0). The defence is not that the contrast is unseen; it is that the rule is mechanical and has no free parameter
(operating points 0.10 and 0.20 and the conservative tie rule are DS-CL's, fixed before B1). For the three other models
no outcome score exists yet; the seal of §6 applies.

**No task-line score is computed on QFL development episodes.** The only task-line scores before the confirmatory run
are those on `depdag_v1` for calibration (above and §6).

## 4. Conditions (per model, all paired on the same episodes; arm list fixed at the tag)

Policies: A1 (pv) = first candidate with score above its threshold, else the proposer's first (DS-CL pv10); A2 = argmax
of the score, ties by rank; A3 = first acceptable, else highest score. Every scored arm scores both the blind and the true
line at every visited state (cross-scoring, needed for the in-loop mechanism measures and the correction arms; the
per-episode memo shares these queries across arms).

| Group | Arms (22) | Role |
|---|---|---|
| Shared | no verifier; oracle feasibility | anchors |
| Core, outcome, A1 at 10% | blind; true; neutral | primary contrasts |
| Readout, yes/no, A1 at 10% | blind; true; neutral | readout interaction (Q against C); in-loop replication of DS-CL |
| Calibration, outcome | true scored against the blind threshold (common threshold); blind and true at the 20% operating point | explanation T |
| Architecture, outcome | blind, true, neutral under A2; blind and true under A3 | explanation F |
| Attribution, outcome | swapped line, A1 | swapped contrast |
| Diagnostic, privileged, outcome A1 | correct inflated; correct suppressed; correct both; random sham; magnitude-matched sign-flip sham | mechanism attribution, as DS-CL |

The privileged edits work in margin space, $z_c = L_c - \tau_c$, exactly as DS-CL: "correct inflated" sets $z =
z_{\text{blind}}$ for an infeasible candidate with $z_{\text{true}} > 0 \ge z_{\text{blind}}$; "correct suppressed" does
so for any feasible candidate with $z_{\text{true}} \le 0 < z_{\text{blind}}$ (DS-CL definition). They read the
feasibility label and are never called mitigations. Sham randomness is seeded from the QFL game id, so it differs from
DS-CL's by construction. There is no corrector slot: a non-oracle correction would be evaluated in the loop by a later,
separate study, with QFL's frozen code on a new seed and its own family.

**Why the yes/no arms are not a rerun of a completed study.** The study rules forbid rerunning completed studies. The
yes/no arms are not a rerun of DS-CL: they run on fresh episodes (confirmatory seed 31221002, disjoint from DS-CL by
content hash), at a larger N, with QFL's code (`run_episode_qfl`, cross-scoring, score cache), and they are the necessary
paired control for the readout interaction $I$, which cannot be estimated from DS-CL's episodes because the outcome
readout must run on the same episodes. Their result is a replication of DS-CL, read by its own pre-specified family and
replication reading (§5), and reported whatever it is.

## 5. Endpoints, families and reading rules

$J$ = interactions used per episode, censored episodes at the budget, never conditioned on success. All contrasts are
paired by episode: true objective minus a named reference, under A1 at the 10% operating point unless stated. Margin
$M = 0.25$ interactions (DS-CL's smallest effect of interest); half-interaction bound $H = 0.5$; level 0.05 on the
Holm-adjusted p-value within each family of two.

**Three families per model, each Holm over two (its two references).**

The primary family (outcome readout) holds the two contrasts

$$\Delta_B = J(\text{true}^{\text{out}}) - J(\text{blind}^{\text{out}}), \qquad \Delta_N = J(\text{true}^{\text{out}}) - J(\text{neutral}^{\text{out}}).$$

The yes/no family holds the same two contrasts on the yes/no arms of the same episodes, $\Delta^{\text{yn}}_B$ and
$\Delta^{\text{yn}}_N$.

The readout family holds the readout interaction against each reference,

$$I_B = \Delta_B - \Delta^{\text{yn}}_B, \qquad I_N = \Delta_N - \Delta^{\text{yn}}_N.$$

All arms are A1 at 10%, paired by episode. Neutral minus blind is reported beside each family.

**Family structure differs from DS-CL.** DS-CL had one primary test (Qwen3.5-9B) and its three other models in one Holm
family of three. QFL gives every model its own families, so each non-primary model carries its own 5% error rate per
family. This follows the rule that every model is reported separately; it means that "only the readout changes" holds
for the episodes' construction, the proposer, budgets, policy and calibration, but not for error control of the
non-primary models.

**Contrast readings (primary and yes/no families).** For an estimate $d$, its unadjusted 95% bootstrap interval with
upper bound $u$, and its Holm-adjusted p-value $p$, exactly one of five readings holds. Each is defined on its own, so no
precedence is needed:

- "cost present": $p < 0.05$, $d$ at least the margin, and $u$ at least the bound.
- "small cost": $p < 0.05$, $d$ at least the margin, and $u$ below the bound (a cost exists and is below half an
  interaction, under a fifth of DS-CL's $2.68$).
- "benefit": $p < 0.05$ and $d$ at most minus the margin (the true line saves interactions).
- "bounded below half an interaction": $u$ below the bound, and neither of the two significant conditions above holds.
- "not determined": $u$ at least the bound, and neither significant condition holds.

The first three need significance and an estimate beyond the margin in one direction; the last two split the rest by the
upper bound. A significant estimate between minus the margin and plus the margin reads "bounded" or "not determined", as
any non-significant one does. In symbols, with significance $s^{+} = [p < 0.05 \wedge d \ge M]$ and $s^{-} = [p < 0.05
\wedge d \le -M]$, the five readings are $s^{+} \wedge u \ge H$, then $s^{+} \wedge u < H$, then $s^{-}$, then $\neg
s^{+} \wedge \neg s^{-} \wedge u < H$, then $\neg s^{+} \wedge \neg s^{-} \wedge u \ge H$, which partition every outcome.

**Interaction readings (readout family).** For $I$ with interval $[l, u]$ and Holm-adjusted $p$, exactly one of four
readings holds:

- "outcome-readout contrast smaller": $p < 0.05$ and the estimate at most minus the margin.
- "outcome-readout contrast larger": $p < 0.05$ and the estimate at least the margin.
- "readout-invariant": the interval lies strictly inside minus the bound to plus the bound (lower end above $-0.5$, upper
  end below $+0.5$), and neither significant reading holds.
- "not determined": the interval does not lie strictly inside those bounds, and neither significant reading holds.

The two significant readings are named by the sign of the estimate only. They are statements about $I$, not causal
claims: whether a smaller outcome-readout contrast means that the question accounts for part of a cost, or that the cost
depends on the question, depends on the primary and yes/no readings as well, and §11 writes the clause from all three.
An estimate between about $-0.30$ and $-0.25$ that is significant and has its interval inside the bounds reads
"outcome-readout contrast smaller" only; the interval is always reported, so its size is visible.

**Replication reading (yes/no family against DS-CL).** For each model and reference, the difference between QFL's yes/no
estimate and DS-CL's frozen estimate for the same model and reference (`notes/research/DS/dscl_depdag/metrics.json` at
commit `0f208e3`, contrasts `aware_vs_blind` and `aware_vs_neutral`; "aware" is DS-CL's name for the true objective) gets
a 95% interval from the two independent intervals,

$$\widehat{\delta} = \widehat{\Delta}^{\text{yn,QFL}} - \widehat{\Delta}^{\text{DS-CL}}, \qquad \mathrm{SE} = \sqrt{\Big(\tfrac{u_Q - l_Q}{3.92}\Big)^2 + \Big(\tfrac{u_D - l_D}{3.92}\Big)^2},$$

and reads "consistent with DS-CL" if $\widehat{\delta} \pm 1.96\,\mathrm{SE}$ contains zero, "smaller than DS-CL" if it
lies below zero, "larger than DS-CL" if above. Here $l_Q, u_Q$ are the bounds of QFL's yes/no interval and $l_D, u_D$
those of DS-CL's. This uses the interval of the difference rather than the overlap of the two intervals, because two 95%
intervals can overlap when their difference is clearly non-zero; overlap is a test at roughly the 0.6% level. The
reading is described as fresh episodes and later code: a replication, not a rerun. DS-CL's inputs, as archived (4
decimals, N = 180 each):

| Model | True minus goal-blind | True minus neutral |
|---|---|---|
| Qwen3.5-9B | +2.6778 [2.3722, 2.9944] | +2.8722 [2.5387, 3.2278] |
| Mistral-7B-v0.3 | −0.2222 [−0.4889, 0.0612] | −0.1500 [−0.4167, 0.1278] |
| Qwen3-8B | −2.0167 [−2.4167, −1.6222] | +1.0111 [0.6556, 1.3500] |
| Gemma-4-31B-it | +0.0889 [−0.0611, 0.2389] | +0.0944 [−0.0389, 0.2333] |

**Which reference decides.** Both references are reported for every family. Where the two references give different
readings, the neutral reading decides whether a cost is objective content rather than line presence, and the §11
combination rule writes the neutral-reference edit as the claim, with the goal-blind reading beside it, named. **Stated
a priori from the archive, not from QFL data:** for Qwen3-8B the goal-blind prompt is atypical in DS-CL (true minus blind
$-2.02$ [−2.42, −1.62], true minus neutral $+1.01$ [0.66, 1.35], neutral minus blind $-3.03$ [−3.51, −2.57]; the blind
prompt is anomalously poor), so for Qwen3-8B the neutral reading is the one interpreted, whatever the blind reading is.

**Explanations, in terms of the readings, per reference.**

- Q (question reading: the yes/no cost depends on the yes/no question) is supported against a reference if the primary
  contrast reads "bounded" or "benefit", the yes/no contrast reads "cost present" or "small cost", and the interaction
  reads "outcome-readout contrast smaller".
- C (content dependence) is supported if the primary contrast reads "cost present" or "small cost" and the interaction
  reads "readout-invariant" or "outcome-readout contrast larger": a cost persists without the question, at the yes/no
  size or larger. This is the single definition of C; every §11 row labelled "explanation C" uses it.
- N (line presence) is supported if the goal-blind primary reads "cost present" or "small cost" while the neutral primary
  reads "bounded" or "benefit"; this is what "much smaller" in §1 means.
- F and T are read descriptively from the secondary contrasts (below).

**Secondary (descriptive, no family, no claim without a primary, yes/no or readout reading).** Common-threshold contrast
$J(\text{true}^{\text{out}}_{\tau_\text{blind}}) - J(\text{blind}^{\text{out}})$; 20% operating-point contrast; A2 and
A3 contrasts; swapped contrasts; fraction of the blind benefit lost (only when $J(\text{none}) - J(\text{blind}) \ge
0.5$ with lower bound above 0); failed executions, premature goal crafts, all-rejected fallbacks, useful rejections,
success within budget, per cell.

**Mechanisms re-measured in the loop.** Per episode, from the cross-scored blind and true lines: inflated infeasible
acceptances (infeasible, $z_{\text{true}} > 0 \ge z_{\text{blind}}$), split into goal item, goal-chain intermediate and
other; two suppression measures under separate names, "suppressed feasible" (any feasible candidate, the edit's
definition) and "suppressed useful prerequisite" (feasible, cost-reducing, not the goal craft); pivotal crossings (those
that change the executed action under A1); the paper's class split (`classify_change`) of $\Delta_B$ into fallback,
inflation, suppression and other steps. Recovery of each privileged edit is

$$\text{recovery}(\text{edit}) = \frac{J(\text{true}) - J(\text{edit})}{J(\text{true}) - J(\text{blind})},$$

reported only when $\Delta_B$ reads "cost present" (not "small cost": the denominator is then too small for a stable
ratio), beside both shams. Recovery classes for §11: "suppression dominates" (correct suppressed at least 0.5 and correct
inflated below 0.25), "both mechanisms" (correct inflated at least 0.25), "neither" (otherwise).

**Inference.** Whole-episode paired bootstrap 95% intervals ($B = 2000$) and two-sided paired sign-flip p-values ($B =
10000$), seed 31221003, as `analyze_dscl.paired_boot_and_flip`; Holm within each family of two by `analyze_dscl.holm`.

**Numerical conventions (fixed before any data).**

1. *Four decimals.* The predicates of §5 are applied to values as `paired_boot_and_flip` reports them, rounded to 4
   decimals: the estimate and both bounds of each contrast and interaction. QFL's inputs to the replication formula are
   these same 4-decimal values (DS-CL's archived inputs, in the table above, are already 4-decimal). So a bound that
   equals the margin or the half-interaction bound compares the same way whatever the floating-point summation order
   (§7, rerun paragraph). On real data, where $J$ is an integer per episode, this equals exact arithmetic: every
   bootstrap mean is a multiple of $1/N$, and a value within $5\times10^{-5}$ of 0.25 or 0.5 without equalling it would
   need two adjacent order statistics about 40 grid steps apart.
2. *The p-value.* The $p$ in every §5 predicate is the output of the frozen `analyze_dscl.holm` applied, within each
   family of two, to `p_flip_raw` from `paired_boot_and_flip`, as reported (4 decimals). This is what DS-CL did. The
   choice matters only when an adjusted p equals 0.049995 exactly: reported as 0.0500, it is not below 0.05.
3. *Recovery ratios.* Each recovery ratio is computed from the unrounded per-arm episode sums of $J$, then rounded to 4
   decimals, and only then compared with 0.5 and 0.25 as the classes state. It is never computed from 4-decimal rounded
   means. On integer data this equals exact arithmetic.

## 6. Gates (frozen gates reused; a failure is "not assessable", never retried with changed settings)

Each gate is computed from goal-blind scores only, and each existed before this design.

- **G0 tokens.** `score_outcome._g0` (the frozen §5.2/§5.3 token check of the format audit) on loop prompts for the
  outcome readout, and the frozen yes/no G0, at the start of every job.
- **G1 readout qualification = the qualifier of `12_format_audit.md` §5.3, unchanged.** For the outcome readout, each
  model's `blind` outcome scores on the `depdag_v1` qual partition (401 states) must pass `analyze_qual._eval_subset`
  with the DepDAG craft check: pooled AUROC at least 0.65 (Q1), craft-only AUROC at least 0.60 (Q1_craft), out-of-fold
  TPR at the 20% threshold at least 0.30 (Q2), decision utility as coded (Q4). Qwen3.5-9B passed on 17 Dec (archived
  `outcome_qual/qwen3.5-9b/gate.json`: 0.868, 0.904, 0.731, Q4 true). For the yes/no readout the published DepDAG
  qualification on record is used. Only the qualifier is §5.3's; the calibration is DS-CL's (§3, declared departure).
  This gate fits the loop: it is a readout-competence gate on goal-blind scores of the same generator, prompt and
  candidate format, on data disjoint from QFL, and it is the gate that already declared this readout assessable;
  loop-specific competence is G2. No new value is introduced, so knowledge of reference AUROCs cannot set the bar. The
  within-state AUROC (`analyze_dspa`'s game-level within-state AUROC on mixed states) on development loop states is
  reported descriptively, not gated.
- **G2 closed-loop competence = DS-CL's frozen gate** (`10_dscl_design.md` §6): blind A1 must reduce interactions
  relative to no verifier, $J(\text{blind}) - J(\text{none}) < 0$ with 95% upper bound below 0, per readout. Checked on
  the 60 development episodes as the launch criterion for that model's confirmatory run, and evaluated as the binding
  gate on the confirmatory episodes, as in DS-CL.
- **G3 exposure checks (not discriminating).** On blind development trajectories: the share of decision steps with
  feasible and infeasible candidates, with an infeasible goal craft listed beside a feasible candidate, and with a useful
  non-goal candidate. References, from DS-CL development blind yes/no trajectories (Qwen3.5-9B): 0.74, 0.61, 0.88 (other
  models 0.69–0.81, 0.40–0.81, 0.86–0.92; pre-freeze CPU check; the 65.5% and 28.4% of the `dscl_dev_qual` report are
  computed on no-verifier trajectories). Thresholds 0.20, 0.10, 0.20 are sanity checks expected to pass; failure stops
  the model as "not assessable (exposure)".
- **G4 thresholds.** Every frozen threshold is finite.

**What a gate failure removes.** A readout failing G2 makes its arms not assessable; every family using them then reads
"not assessable": the yes/no family, the readout family and the replication reading if the yes/no readout fails; the
primary and readout families if the outcome readout fails. §11 has a row for each.

**Non-Qwen qualification phase: an unsealed replication of B1.** For Mistral-7B-v0.3, Qwen3-8B and Gemma-4-31B-it the
qualification phase scores outcome prompts under blind, true, neutral and swapped lines on all 210 `depdag_v1` games,
which include all 1,031 B1 confirmatory states (28,640 queries). These scores would let anyone compute a B1-style logged
contrast for these models; nothing cryptographic seals it, so it is an unsealed replication of B1, protected by
procedure:

1. Order, as §5.3 requires: score `blind` on the 401 qual states only; evaluate G1; only if G1 passes, score `blind` on
   the remaining games and `true`, `neutral` and `swapped` on all 210 games. A model failing G1 has no task-line outcome
   score and is not assessable (G1).
2. Seal: no contrast between lines (true, neutral or swapped against blind or each other) is computed on these scores
   before that model's QFL frozen analysis runs. The calibration code computes only per-line thresholds from infeasible
   candidates; its output file holds thresholds and counts, no contrast. The qualification job writes no analysis output
   beyond `gate.json` (blind only) and the threshold file. The per-line thresholds differ by line, and this is visible
   when they are frozen (Qwen3.5-9B at 10%: 0.844 blind against 1.875 true, §3); the difference is a property of each
   line's infeasible-candidate score distribution, is not read as a contrast, and enters no reading.
3. Pre-specified descriptive analysis, reported whatever it shows: inside that model's QFL frozen analysis run, B1's
   frozen analysis (`analyze_dspa`, as run for `outcome_fmt_b1` at `0f208e3`) is applied unchanged to the model's
   outcome scores on the 150 B1 confirmatory games, with thresholds computed by B1's §5.3 rule (per condition, on that
   condition's qualification-partition failing scores) from that model's own outcome scores, inside the frozen analysis
   run (B1 fitted thresholds for Qwen3.5-9B only, so none exist for these models). This gives the B1-style logged
   contrast (failing executions per episode, true minus blind, pv10 at 10% and 20%, whole-game bootstrap). It is
   labelled "logged-state replication of B1 (descriptive)", one sentence per model, and enters no QFL family and no §11
   row.

## 7. Models, fixed sample size, reading probabilities, load, queries

**Models (fixed at the tag).** All four DS-CL models run: Qwen3.5-9B (primary), Mistral-7B-v0.3, Qwen3-8B,
Gemma-4-31B-it. Each is its own family; no pooling. Execution order as listed. A model's confirmatory run is launched
when its own G0, G1, G2 (development) and G3 pass, and never depends on another model's confirmatory result. Mistral's
outcome G0 is untested (B1 tested Qwen only). Dropping a listed model after any confirmatory episode exists is a
reported deviation.

**Fixed N, run in full from the start.** No interim, no extension, no subset analysis. The rule: the smallest multiple of
60 episodes (balanced cells) that gives 80% power of the first Holm step at the $+0.25$ margin under Holm over two,
using the larger of the model's two primary planning SDs from the archived DS-CL episodes, with a floor of 180 (DS-CL's
N):

$$N_m = \max\Big(180,\ \Big\lceil \big(3.083\,\sigma_m / 0.25\big)^2 \Big\rceil_{60}\Big), \qquad 3.083 = z_{0.9875} + z_{0.80}.$$

| Model | Planning SD (larger reference) | N (per cell) |
|---|---:|---:|
| Qwen3.5-9B | 2.40 (neutral) | 900 (150) |
| Mistral-7B-v0.3 | 1.85 (blind) | 540 (90) |
| Qwen3-8B | 2.79 (blind) | 1,200 (200) |
| Gemma-4-31B-it | 1.00 (blind) | 180 (30) |

Every model uses the first $N_m/6$ games per cell of the same confirmatory spec list, fixed before any score. The SDs
come from yes/no loops; a larger realised SD lowers power and is reported, never used to re-estimate N.

**Probability of each reading.** The power of the first Holm step at the margin (0.81–0.90 at these N) is the probability
that zero is rejected when the true effect equals the margin. The readings that make claims also require the estimate to
pass the margin, so they have lower probability there. The tables give the probability of every reading, computed by an
extended pre-freeze simulation (test 7): 200 planted-shift datasets per scenario, resampled at each model's N from the
archived DS-CL episodes (pv10 blind, true and neutral; centred, then shifted), with the frozen inference (bootstrap 2000,
sign-flip 10000, Holm over two) and the predicates of §5. Every dataset returned exactly one reading for each of its six
contrasts. The tables keep the values of the version 3 simulation; the version 4 rerun of the same simulation is
reported after the interaction table.

*Primary contrasts (the yes/no family uses the same readings; its planted values are below).* Each cell gives the
probability of "cost present" / "small cost" / "bounded" when the true effect, against both references, equals the
column value; "benefit" and "not determined" had probability at most 0.01 in every cell. Goal-blind reference first,
neutral second.

| Model (N) | Reference | 0 | 0.25 | 0.30 | 0.40 | 2.3 |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (900) | goal-blind | 0.00 / 0.00 / 1.00 | 0.04 / 0.51 / 0.45 | 0.21 / 0.56 / 0.23 | 0.69 / 0.32 / 0.00 | 1.00 / 0.00 / 0.00 |
| Qwen3.5-9B (900) | neutral | 0.00 / 0.00 / 0.99 | 0.12 / 0.37 / 0.51 | 0.27 / 0.46 / 0.27 | 0.77 / 0.23 / 0.01 | 1.00 / 0.00 / 0.00 |
| Mistral-7B-v0.3 (540) | goal-blind | 0.00 / 0.00 / 1.00 | 0.09 / 0.41 / 0.50 | 0.33 / 0.42 / 0.26 | 0.73 / 0.23 / 0.04 | 1.00 / 0.00 / 0.00 |
| Mistral-7B-v0.3 (540) | neutral | 0.00 / 0.00 / 1.00 | 0.08 / 0.37 / 0.55 | 0.28 / 0.47 / 0.25 | 0.74 / 0.23 / 0.03 | 1.00 / 0.00 / 0.00 |
| Qwen3-8B (1200) | goal-blind | 0.00 / 0.00 / 1.00 | 0.10 / 0.41 / 0.49 | 0.28 / 0.45 / 0.28 | 0.78 / 0.20 / 0.03 | 1.00 / 0.00 / 0.00 |
| Qwen3-8B (1200) | neutral | 0.00 / 0.00 / 1.00 | 0.09 / 0.46 / 0.46 | 0.20 / 0.55 / 0.26 | 0.71 / 0.26 / 0.03 | 1.00 / 0.00 / 0.00 |
| Gemma-4-31B-it (180) | goal-blind | 0.00 / 0.00 / 1.00 | 0.11 / 0.41 / 0.48 | 0.24 / 0.49 / 0.26 | 0.73 / 0.24 / 0.03 | 1.00 / 0.00 / 0.00 |
| Gemma-4-31B-it (180) | neutral | 0.00 / 0.00 / 1.00 | 0.06 / 0.48 / 0.47 | 0.20 / 0.56 / 0.23 | 0.65 / 0.32 / 0.04 | 1.00 / 0.00 / 0.00 |

At a true cost equal to the margin, a cost reading (present or small) has probability 0.45–0.55; at 0.30 it is
0.73–0.77; at 0.40 at least 0.96. With no true cost, "bounded" has probability at least 0.99 for every model and
reference. "Small cost" is common for true effects of 0.25–0.30.

*Readout interaction.* Probability of "outcome-readout contrast smaller" / "readout-invariant" / "outcome-readout contrast
larger" at the true interaction in the column (yes/no contrast planted at 2.68); "not determined" had probability at
most 0.01.

| Model | Reference | 0 | −0.25 | +0.25 | −0.40 | +0.40 | −2.68 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | goal-blind | 0.00 / 0.99 / 0.01 | 0.51 / 0.49 / 0.00 | 0.00 / 0.51 / 0.49 | 0.93 / 0.07 / 0.00 | 0.00 / 0.09 / 0.92 | 1.00 / 0.00 / 0.00 |
| Qwen3.5-9B | neutral | 0.01 / 0.96 / 0.03 | 0.48 / 0.52 / 0.00 | 0.00 / 0.54 / 0.47 | 0.92 / 0.09 / 0.00 | 0.00 / 0.09 / 0.91 | 1.00 / 0.00 / 0.00 |
| Mistral-7B-v0.3 | goal-blind | 0.00 / 0.99 / 0.01 | 0.48 / 0.52 / 0.00 | 0.00 / 0.53 / 0.47 | 0.92 / 0.08 / 0.00 | 0.00 / 0.06 / 0.94 | 1.00 / 0.00 / 0.00 |
| Mistral-7B-v0.3 | neutral | 0.01 / 0.98 / 0.01 | 0.50 / 0.50 / 0.00 | 0.00 / 0.47 / 0.53 | 0.92 / 0.09 / 0.00 | 0.00 / 0.08 / 0.92 | 1.00 / 0.00 / 0.00 |
| Qwen3-8B | goal-blind | 0.03 / 0.96 / 0.01 | 0.49 / 0.51 / 0.00 | 0.00 / 0.49 / 0.51 | 0.88 / 0.12 / 0.00 | 0.00 / 0.09 / 0.92 | 1.00 / 0.00 / 0.00 |
| Qwen3-8B | neutral | 0.01 / 0.99 / 0.01 | 0.54 / 0.47 / 0.00 | 0.00 / 0.49 / 0.51 | 0.94 / 0.07 / 0.00 | 0.00 / 0.10 / 0.90 | 1.00 / 0.00 / 0.00 |
| Gemma-4-31B-it | goal-blind | 0.01 / 0.97 / 0.01 | 0.50 / 0.50 / 0.00 | 0.00 / 0.54 / 0.47 | 0.90 / 0.10 / 0.00 | 0.00 / 0.08 / 0.92 | 1.00 / 0.00 / 0.00 |
| Gemma-4-31B-it | neutral | 0.01 / 0.98 / 0.01 | 0.49 / 0.51 / 0.00 | 0.00 / 0.48 / 0.52 | 0.94 / 0.07 / 0.00 | 0.00 / 0.05 / 0.95 | 1.00 / 0.00 / 0.00 |

At a true interaction of 0.40 in either direction the matching significant reading has probability 0.88–0.95, at 0.25
about one half, and with no interaction "readout-invariant" has probability 0.96–0.99. These use independent readouts,
with the SD of the interaction $\sqrt{2}$ times the primary SD. An archival proxy (the SD of the difference between the
pv10 and argmax versions of the same contrast on the same DS-CL episodes: Qwen3.5-9B 2.59 and 2.74, correlation near
zero) is below the $\sqrt{2}$ value (3.00 and 3.39) for Qwen3.5-9B, so these probabilities are conservative there.

*Rerun for version 4 (pre-freeze CPU check, numpy 2.3.5).* The version 3 simulation was rerun with the same seed
(31221003) and 200 datasets per scenario through the version 4 reading module and compared with the stored version 3
values. Every dataset again returned exactly one reading per contrast. After renaming the interaction readings, every
interaction, yes/no, replication and mock-SD value equals the stored value exactly, for all four models. One primary cell
differs: Mistral-7B-v0.3 against goal-blind at a true effect of 0.30, where one dataset of 200 moves from "cost present"
to "small cost" (0.32 / 0.425 / 0.255 in the rerun against 0.325 / 0.42 / 0.255). The check's exact-equality assertion
therefore failed; its output was written before the assertion and is kept. The cause is a tie on the half-interaction
bound: a dump of that cell shows significant datasets with upper bounds of 0.4999999999999998, 0.5000000000000001 and
0.5000000000000004, so whether a bound is at least 0.5 depends on the floating-point summation order of the bootstrap
product. An independent rerun on numpy 2.4.6 moved four Gemma cells for the same reason, while this rerun reproduced
Gemma exactly. An independent exact-arithmetic replay of the simulation (every simulated value is an integer plus a known
rational constant) confirmed the diagnosis: the moved dataset has an exact bound of 0.5, so the stored version 3 value is
the exact-arithmetic value for that cell. Over 10,400 replayed datasets, 126 had an exact tie at the margin or the
half-interaction bound; raw floats disagreed with exact arithmetic in 24 readings and 4-decimal rounding in 2 (both from
a 4-decimal planted constant that places simulated data off the $1/N$ grid, which real data do not have). The tables keep
the version 3 values (the rerun cell rounds to 0.32 / 0.42–0.43 / 0.26); no probability moves by more than 0.005 and no
conclusion changes. In the confirmatory analysis such ties are resolved by the numerical conventions of §5, and test (7)
compares reading probabilities within Monte Carlo error (§12).

*Yes/no family and replication (Qwen3.5-9B).* If the in-loop yes/no cost equals DS-CL's, it reads "cost present" with
probability 1.00 and the replication reads "consistent with DS-CL" with probability 1.00 (both references); if it is half
of DS-CL's, it still reads "cost present" (1.00) and the replication reads "smaller than DS-CL" (1.00); if it is zero, it
reads "bounded" (1.00). For Mistral and Gemma, DS-CL found about zero (against goal-blind $-0.22$ and $+0.09$), so the
replication reading compares two near-zero estimates: a true QFL yes/no effect of zero reads "consistent with DS-CL" with
probability 0.83–0.99, which is the correct outcome at a true zero, not evidence of low power. For Qwen3-8B the planted
DS-CL pattern (−2.02 against blind, +1.01 against neutral) reads "benefit" against blind and "cost present" against
neutral with probability 1.00, the case §11's symmetric rule covers.

**Why N does not change.** The rule sizes N for 80% power of the first Holm step at the margin, and that power is
unchanged. A reading that requires the estimate to reach the margin has a probability of about one half when the true
effect equals the margin, for any N, because the estimate is then centred on the margin. So no N gives a 0.8 chance of a
cost reading (cost present or small cost) at the margin itself; about 1.5 times N would move the effect at which that
chance reaches 0.8 from about 0.31–0.32 to about 0.30–0.31, not to 0.25. The 0.8 point lies near the margin plus 0.84
standard errors, about 0.31 interactions at these N.

"Cost present" alone behaves differently, because it also needs the upper bound to reach half an interaction. At a true
effect equal to the margin its probability is 0.04–0.12 (simulation, table above; normal approximation 0.06–0.13). Its
0.8 point is about 0.41–0.42 interactions at the design N and rises to about 0.43–0.44 at 1.5 times N, because the upper
bound shrinks toward the estimate; a larger N lowers the probability of "cost present" at the margin (0.01–0.03 at 1.5
times N). These figures are a normal approximation with standard error equal to the archived paired SD over $\sqrt{N}$
(pre-freeze CPU check). N is fixed at the values above.

**Development smoke.** G0 for both readouts, 5 development episodes and pace, about 3k queries per model; it measures
pace before the confirmatory jobs.

**Load smoke and walltime.** The 5-episode development smoke cannot measure confirmatory load: development has no task
line, while about 93% of confirmatory queries are task-line arms or cross-scoring, and the mock's true-objective arm is
shorter than DS-CL's (7.88 against 11.48 steps). A load smoke therefore runs per model, on its card (§12), after G0–G3
pass and before the confirmatory jobs: 12 episodes from seed 31221004 (two per cell, because depth drives load and five
episodes cannot cover six cells), running all 22 arms with the production code. It writes only per-episode totals: new
queries summed over all arms for each readout, wall-clock seconds, and peak GPU memory. No per-arm record, trace or
score cache is written, so no contrast can be computed from it; the episodes are never analysed or pooled. Walltime rule:
the per-episode planning load is

$$q_{90} = \max(1{,}421,\ \text{largest load-smoke per-episode total}) \text{ queries},$$

where the load-smoke total is summed over all arms and both readouts (1,421 is the simulation's 90th percentile 1,146
times the 1.24 archive correction, 1,421.04). A shard holds at most

$$\Big\lfloor \frac{0.8\,T}{1.3\, q_{90}\, s} \Big\rfloor$$

episodes, with $T$ the job's walltime and $s$ the load smoke's measured seconds per query. Jobs remain resumable per
episode, so an underestimate costs a requeue, not data.

**Queries per episode.** A CPU simulation runs the real environment and rule proposer with a mock scorer drawing scores
from the empirical class-conditional distributions of each readout and line, with DS-CL's per-episode memo keyed by
history, action, readout and line. Validated on DS-CL's 13 conditions, it gives 189 new queries per episode against the
archived 234.6 (the mock lacks within-state correlated shifts, so its trajectories are shorter); the 1.24 ratio is
applied. For the 22 QFL arms the simulation gives about 490–495 per episode (outcome 360, yes/no 136; 90th percentile
1,146; reruns vary by about 1% because the mock's sham draws use Python's salted string hash, a flaw of the check script
only), hence a planning value of 650 per confirmatory episode after the 1.24 correction and rounding up. Development:
about 62 per episode (no task line). Planned queries per model (confirmatory, plus 28,640 outcome qualification and
calibration queries on `depdag_v1` for the three non-Qwen models): Qwen3.5-9B 592k, Mistral-7B-v0.3 386k, Qwen3-8B 815k,
Gemma-4-31B-it 152k (about 3.5 times the per-query time of the 9B model); total 1.95M, plus about 8k load-smoke queries
per model.

## 8. Score logging and replay

QFL logs every new query as one row of a per-shard score cache: model, readout, line, phase, seed, game id, SHA-256 of
the rendered history, action, prompt SHA, $L$ and raw $L$, and also the GPU name (`torch.cuda.get_device_name`), node
hostname and Slurm job id. Episode traces log, at every decision step, the candidates, feasibility, scores of every line
the arm used, thresholds and chosen index. Four tests and records make equivalence, determinism and provenance
checkable:

1. **Archive replay (pre-freeze, CPU).** A replay model built from the archived DS-CL Qwen3.5-9B traces runs
   `run_episode_qfl` in yes/no mode, with cross-scoring disabled, for the ten DS-CL conditions whose traces carry scores
   (none, oracle, the four pv10 lines, the four argmax lines), and must reproduce every archived episode record (steps,
   failures, fallbacks, chosen actions). Cross-scoring is disabled because the archived traces hold only the condition's
   own line, so cross-scoring would cause cache misses; test (2) covers the production path with cross-scoring.
   Coverage is complete: every multi-candidate step of the eight scored conditions carries scores (for example blind
   1,169 of 1,169, true 1,659 of 1,659); single-candidate steps need none.
2. **Differential mock test (pre-freeze, CPU)** for the arms the archive cannot replay (the three correction arms log no
   scores, and `closed_loop_depdag.py` at the branch base differs from DS-CL's tag D3 by 167 lines): with the same
   deterministic mock scorer, `run_episode_qfl` and the frozen `run_episode_all_conditions` must give identical episode
   records for all 13 DS-CL conditions and both shams on 60 episodes; plus a code diff of the correction logic against
   tag D3.
3. **Self-replay (post-run, CPU) and same-card re-score (GPU).** Replaying each model's confirmatory run from its own
   score cache with no model must reproduce every episode record exactly (a cache miss fails the test). The 200-query
   re-score subset per model and readout (chosen by SHA-256 of the key with seed 31221003) is re-scored in the last
   confirmatory job, on the model's card (preferred or switched by the rule of §12, so always the type of its loop
   scores), with `Float32Head.score_full` (batch 1, uncached, `logits_to_keep=1`), so the computation has the same shape
   and kernels as the original. Expected agreement: identical to the 1/64-nat grid on essentially all rows; the
   criterion is agreement within 1/64 nat on at least 99% of rows, and the realised agreement is reported. On another
   card type it would not be reachable (a numerical consistency diagnosis in a concurrent study found median 0.03 nat
   differences between equal computations on about 5% of prompts, up to about 1 nat for Qwen3-8B), which is why each
   model's card type is fixed. A failure is a reported limit, not a reason to rerun.
4. **Threshold-source provenance (descriptive).** Qwen3.5-9B's outcome thresholds come from B1's scores, made on A40
   cards on 17 Dec (rows from a 21 Dec resume on L40S cards are not used); DS-CL's yes/no thresholds
   (`dscl_calib_v1.json`) record no card type, so the yes/no arms carry a card mismatch of unknown size whatever the
   card. The first Qwen3.5-9B QFL job re-scores 200 B1 qual-state outcome queries (chosen as in item 3) on the loop card
   and reports agreement with B1's archived scores. If the loop card is A40 this is a same-card reproduction; if the
   switch rule of §12 moved Qwen3.5-9B to H200 it is the declared measure of threshold-source drift. Either way it is
   reported beside realised acceptance per arm. Cross-card drift between threshold-source scores and loop scores is
   reported as a source of realised-acceptance drift; it is expected to be largest for Qwen3-8B. Not a gate.

**Prefix cache off, asserted.** At the start of every job, after model load and after each G0 call, and before every
`score_group` call, the job asserts `wm.use_prefix_cache is False` for both readouts and exits non-zero before writing
any row if it is not. The frozen yes/no G0 (`ds/models.py`) sets the flag to True when its cache check passes; QFL
resets it to False after G0 exactly as `closed_loop_depdag.py` does, then asserts. Run metadata records
`prefix_cache_enabled: false`. With the cache off, every query is one uncached batch-1 pass, so no QFL gate compares
differently shaped computations, and the numerical failure class of cached-against-uncached consistency checks does not
apply.

## 9. Identification limits (stated in every report)

- The rule proposer is goal-first, so the fallback action is often a premature goal craft; QFL tests the architecture of
  DS-CL (A2 and A3 show how much depends on it).
- Per-condition false-acceptance matching pins aggregate false acceptance, so any cost has to arrive through composition
  and fallback (Section 0c); the common-threshold and 20% arms show how much the result depends on that choice, and the
  primary holds at the 10% operating point only.
- Thresholds come from logged prior-wave states, as in DS-CL, so realised loop acceptance drifts. Thresholds and loop
  scores may also come from different cards (Qwen3.5-9B: B1's A40 scores, against an H200 loop if the switch rule of §12
  applies; yes/no: DS-CL, card unrecorded), so realised acceptance may drift for that reason too; it is reported per
  arm, beside the re-score agreement of §8 item 4.
- History leakage: executed histories reveal the goal chain in blind and neutral arms, which attenuates $\Delta_B$.
- The blind prompt is one line shorter (hence the neutral reference).
- First-token scores are likelihoods of two fixed strings, not semantic outcome probabilities.
- One environment and a rule proposer: this is not natural exposure.

## 10. How QFL differs from CLX component B

CLX component B ports the rule proposer to real TextCraft recipes with a yes/no primary. QFL stays in DepDAG with the
result's environment, proposer, budgets, architecture and calibration source, changes only the readout, and runs the
yes/no arms on the same episodes. The two share no episodes, thresholds or endpoints. QFL hosts no plug-in corrector.
The shared readout definition is in §3.

## 11. Outcomes and the paper sentences they decide

Each edit to the paper is a function of the frozen readings of §5, prepared separately from the data and applied only
from the frozen analysis. The edit table is a set of decision lists, one per paper location. Locations are named by the
keys of `QFL_readings_spec.py`:

| Key | Location in the paper |
|---|---|
| S6 | the closed-loop results sentence on question-free crafting |
| S6.I | the clause appended to that sentence on the readout interaction |
| YN | the in-loop yes/no figure in the closed-loop results |
| L381 | the limitations caveat that the crafting cost may be a task-progress reading of the question |
| ABS | the abstract's closed-loop clause |
| ABSFIG | the abstract's closed-loop figure (30%, 2.68) |
| INTRO68 | the introduction's mechanism sentence |
| L319 | the results sentences on recovery by the privileged corrections |

Two further locations carry descriptive or unconditional edits: L382 (the limitations sentence on B1's status) and L384
(the limitations sentence on the fallback architecture).

Each list is evaluated once per reference (goal-blind, neutral) on that reference's readings: $R$ (primary), $I$
(readout interaction), $Y$ (yes/no), Rep (replication), plus the goal-blind primary reading $R_B$ and the recovery class
for the blind-referenced recovery. Exactly one row of each list holds for every combination of readings, including "not
assessable" (checked by enumeration of all 3,168 consistent combinations in the pre-freeze CPU checks; no violation,
every row reachable). Rows are for Qwen3.5-9B unless stated.

**Claim consistency.** Every row carries, beside the condition under which it fires, a statement of what its text claims
about the readings (`QFL_readings_spec.py`, ASSERTS). A pre-freeze check asserts that whenever a row fires, its claims
hold: 0 rows fire with a false claim, at every location. The check discriminates. Applied to version 3's interaction
clause, which fired on $I$ alone, it finds 30 contradictory combinations of primary, interaction and yes/no reading under
the reviewer's criterion, 36 under the stricter criterion that "part" also claims that a cost remains without the
question, and 720 full combinations. It also found that version 3's L381 "reword" row fired in 6 such cells without a
yes/no cost; the frozen row adds that condition. A further check shows that the cases are numerically reachable at the
design's N (normal approximation, standard error equal to the archived paired SD over $\sqrt{N}$, interaction $\sqrt{2}$
times that, Holm factor 1 and 2): 30 primary–interaction–yes/no cells are reachable for each of the eight
model–reference pairs, and 6 of them gave a version 3 contradiction in every pair (for example primary bounded,
interaction larger, yes/no bounded gave "the cost is larger without the question"); under the frozen rows, none does.
For example, primary $-0.10$, yes/no $+0.20$ with upper bound 0.36 and interaction $-0.30$ gave version 3 both "did not
replicate" and "the question accounts for part of the yes/no cost"; the frozen rows give "did not replicate" and the
neutral numeric clause.

**Combination rule.** If both references select the same row at a location, that row is the edit. If they select
different rows, the neutral-reference row is the claim (the neutral reading decides objective content), the goal-blind
row is reported beside it with its reference named, and each reading the location uses that differs between the
references is stated for each reference, named. The readings each location uses are: S6, the primary; S6.I, L381, ABS
and INTRO68, the primary, interaction and yes/no readings; YN and ABSFIG, the yes/no and replication readings; L319, none
per reference (it uses the goal-blind primary and recovery class, which both references share). If the primary readings
differ, one direction sentence is added, chosen from the four below (exactly one holds for every pair of different
primary readings; checked over all 30 ordered pairs). If the primary readings agree but another reading differs, no
direction sentence is added; the differing reading is stated for each reference, named. A gate fails per readout, not
per reference, so "not assessable" is always shared by both references.

A pre-freeze check covers the rule over all 197,136 pairs of reference combinations that share gate status, at all
eight locations: every pair gives a well-defined text, and whenever rows differ some reading the location uses differs.
Under version 3's rule, pairs with equal primary readings but different rows had no defined text (28,160 at YN, 31,158 at
S6.I, 21,888 at ABS, 21,824 at ABSFIG, 14,328 at L381 and 1,656 at INTRO68).

| Primary readings differ by reference | Direction sentence |
|---|---|
| Blind reads a cost (cost present or small), neutral reads no cost (bounded or benefit) | Part of the goal-blind contrast is line presence (explanation N) |
| Neutral reads a cost, blind reads no cost | The goal-blind prompt performs worse than the neutral line for this model; the objective is read against neutral (known a priori for Qwen3-8B, §5) |
| Both read a cost, or both read no cost, at different sizes | The size differs by reference; both are reported |
| Either is not determined or not assessable | Only the determined reading is stated, with its reference |

**Unconditional (L382).** The limitations sentence that reports B1 as stopped before completion is replaced by B1's
completed result from its run record: +0.433 [0.273, 0.593] at 10% and +0.033 [−0.113, 0.180] at 20%.

**S6, the question-free crafting sentence** (by $R$; the clause S6.I is appended by $R$, $I$ and $Y$ together):

| $R$ | Sentence |
|---|---|
| cost present | The cost reappears without the question |
| small cost | The cost reappears without the question, below half an interaction (under a fifth of DS-CL's 2.68) |
| bounded | No cost of half an interaction or more without the question |
| benefit | Without the question, the true objective saves interactions |
| not determined | Not determined without the question |
| not assessable | Not assessable (gate) |

**S6.I, the appended clause,** is chosen from seven rows; exactly one holds for every combination, and each row's cost
claims are consistent with $R$ and $Y$:

| Readings | Appended clause |
|---|---|
| $I$ smaller, $Y$ cost present or small, $R$ cost present or small | The question accounts for part of the yes/no cost; a cost remains without it (interaction and interval given) |
| Q supported ($I$ smaller, $Y$ cost present or small, $R$ bounded or benefit) | The yes/no cost depends on the yes/no question (explanation Q; interaction and interval given) |
| $I$ larger, $R$ cost present or small | The cost is larger without the question (interaction and interval given) |
| $I$ readout-invariant | The outcome-readout and yes/no contrasts differ by less than half an interaction (interaction and interval given) |
| $I$ not determined | The difference between the readouts is not determined (interaction and interval given) |
| $I$ smaller while $Y$ is not a cost or $R$ is not determined; or $I$ larger while $R$ is not a cost | The outcome-minus-yes/no difference is [$I$, interval] (no cost claim) |
| $I$ not assessable | (no clause) |

Here "smaller" and "larger" are the interaction readings "outcome-readout contrast smaller" and "outcome-readout contrast
larger".

**YN, the in-loop yes/no figure** (by $Y$ and Rep):

| Readings | Edit |
|---|---|
| $Y$ cost present or small, Rep consistent | Add: replicated on fresh episodes (QFL, N = 900, estimate and interval); 2.68 kept |
| $Y$ cost present or small, Rep smaller or larger | The results give both runs, naming each (DS-CL, N = 180; QFL, N = 900, fresh episodes, later code) |
| $Y$ bounded or benefit | The in-loop yes/no cost did not replicate on fresh episodes (QFL value given); both runs reported |
| $Y$ not determined | Replication not determined (QFL value given); DS-CL figure kept with this noted |
| $Y$ not assessable | Yes/no arms not assessable (gate); no change |

**L381, the task-progress caveat for crafting:**

| Readings | Edit |
|---|---|
| C supported ($R$ cost present or small, $I$ readout-invariant or larger) | Drop the task-progress caveat for crafting (explanation C) |
| $R$ cost present or small, $I$ smaller, $Y$ cost present or small | Reword: part of the crafting cost is the question; a cost remains without it |
| Q supported ($R$ bounded or benefit, $Y$ cost present or small, $I$ smaller) | The crafting cost is not shown without the question; it depends on the yes/no question (explanation Q) |
| Any other combination | Caveat unchanged |

**ABS, the abstract's closed-loop clause:**

| Readings | Edit |
|---|---|
| $Y$ bounded, benefit or not determined | The closed-loop cost was found in one run (DS-CL) and was not replicated, or not determined, in a second (QFL) |
| Q supported | The 30% figure depends on the yes/no question (explanation Q) |
| $Y$ cost present or small and C supported ($R$ cost present or small, $I$ readout-invariant or larger) | The cost holds with or without the question (outcome-readout figure given; explanation C) |
| $Y$ cost present or small, $R$ cost present or small, $I$ smaller | Give the outcome-readout figure beside the yes/no figure |
| Any other combination, or $Y$ not assessable | Unchanged |

**ABSFIG, the abstract figure (30%, 2.68):** kept if $Y$ is a cost and Rep consistent; both runs' figures if $Y$ is a
cost and Rep smaller or larger; otherwise set by the abstract clause above.

**INTRO68, the mechanism sentence:** revised to "depends on the yes/no question" if Q is supported; otherwise, if $R_B$
is "cost present" and the recovery class is "both mechanisms", "both mechanisms matter in the loop"; otherwise
unchanged.

**L319, recovery (only when $R_B$ is "cost present"):** QFL's recovery figures are reported by DS-CL's margin-space
definitions, named as such, beside the paper's figures. "Suppression dominates": add "in the loop, on fresh episodes,
without the question, correcting suppressed candidates recovers [figure], correcting inflated ones [figure]". "Both
mechanisms": the same sentence, plus the INTRO68 edit above. "Neither": figures reported, no mechanism sentence changes.
Whether the paper's 0.040 suppression figure stays is decided outside QFL; it is not a QFL quantity (§0). If $R_B$ is not
"cost present", no recovery sentence.

**Descriptive rows.** L384: if the A2 and A3 estimates are below +0.25 while $R_B$ is a cost, the cost is a property of
first-acceptable-with-fallback. If the common-threshold estimate is below half the A1 estimate (while $R_B$ is a cost),
the cost depends on per-condition threshold matching.

**Model rows.** Qwen3.5-9B not assessable (any gate): limitations, "not assessable (gate)"; no claim changes. Another
model not assessable: one sentence per model. Another model assessable: one sentence per model giving its three
families' readings per reference, its replication reading and its B1-style logged replication (§6), never pooled;
Qwen3-8B's sentence interprets the neutral reference (§5).

**Withdrawn edit.** An earlier draft's edit calling the abstract's ALFWorld verifier sentence "independent of QFL" stays
withdrawn: that sentence describes the ALFWorld decision verifiers (goal-related means that the action names the task's
object), not the crafting states. Whether the abstract keeps the ALFWorld composition and the crafting cost in separate
clauses is a readability question outside QFL.

## 12. Implementable specification (new study, own freeze; reuses frozen code unchanged)

**Branch and tags.** Branch `research/paperA-QFL` from `research/paperA-downstream` at `0f208e3`. New code only under
`wf/research/qfl/` (and the Slurm script below); nothing under `wf/research/ds_pa/` or `wf/research/ds/` is edited. This
design tag holds the design, the card parameters, the reading specification, the seeds, the model list and the per-model
N. The code, the Qwen3.5-9B outcome threshold file (SHA-256) and the passing CPU tests are recorded at a later
implementation tag on this branch, before any QFL job (§14, clarification 3). Non-Qwen outcome thresholds are produced
by frozen code in the qualification phase and recorded with SHA-256 in that model's run folder before its development
phase (no further design tag). Post-freeze bug fixes follow the re-tag rule: allowed only before any data, with a logged
deviation, reported afterwards.

**Reused unchanged:** `dep_env.EnvState`, `EpisodeSpec`, `make_episode`; `closed_loop_depdag.BUDGETS`,
`topdown_chain_candidates`, `_check_leakage`, `build_specs` (as the model for `qfl_specs`), `run_episode_all_conditions`
(as the differential-test reference); `outcome_prompt.outcome_messages`; `score_outcome._g0`;
`ds.models.DSRModel.score_group`, `Float32Head.score_full`, `round_grid`, `ROSTER`; `existing_data.threshold_for_rate`;
`analyze_qual._eval_subset`; `analyze_hx.classify_change`; `analyze_dscl.paired_boot_and_flip` and `analyze_dscl.holm`;
`analyze_dspa` (the B1 analysis of §6 item 3); `data/ds_pa/dscl_calib_v1.json`. The software stack stays pinned as B1;
the card types are as below.

**New files:** `qfl/specs.py` (`qfl_specs`, seeds); `qfl/loop.py` (`run_episode_qfl(spec, wm_by_readout, taus, arms,
cache)`, derived from `run_episode_all_conditions`, with a readout-switched message builder, A3, the common-threshold and
20% arms, cross-scoring, score cache and replay model); `qfl/calib.py` (DS-CL-rule thresholds from `depdag_v1` scores,
SHA file); `qfl/gates.py` (G0–G4); `qfl/analyze.py` (§5 families and readings, §11 decision lists and combination rule);
`pace/research/QFL_run.sbatch`.

**Phases.** `pace/research/QFL_run.sbatch` phases: `qual` (non-Qwen; ordered and sealed as §6), `dev`, `load` (§7),
`conf`. All resumable per episode, with done markers and keys carrying model, readout, phase and seed.

**Cards.** Each model has a preferred card type and a pre-declared alternative. The exact device strings and Slurm
constraints are in `QFL_cards.json` (frozen with this note; SHA-256 in the header). Device strings were verified from
archived run records; constraints from the cluster's `sinfo` (read-only, 22 Dec about 23:50 EST). The choice of type uses
no data.

| Model | Preferred type (device string) | Alternative (device string) | Partition and constraint |
|---|---|---|---|
| Qwen3.5-9B | A40, "NVIDIA A40": the card of its threshold-source scores (B1, 17 Dec, nodes atl1-1-01-005-9-0 and -11-0) | H200, "NVIDIA H200" | preferred `-p ice-gpu,coc-gpu --constraint=gpu-a40`; alternative `-p ice-gpu --constraint=gpu-h200` |
| Mistral-7B-v0.3 | H200, "NVIDIA H200" | H100, "NVIDIA H100 80GB HBM3" | preferred `-p ice-gpu --constraint=gpu-h200`; alternative `-p ice-gpu --constraint=gpu-h100` |
| Qwen3-8B | H200, "NVIDIA H200" | H100, "NVIDIA H100 80GB HBM3" | as Mistral-7B-v0.3 |
| Gemma-4-31B-it | H100, "NVIDIA H100 80GB HBM3" | H200, "NVIDIA H200" | preferred `-p ice-gpu --constraint=gpu-h100`; alternative `-p ice-gpu --constraint=gpu-h200` |

**Switch rule (every model; fixed at the tag).** Before a model's first QFL job (qualification for the non-Qwen models,
development for Qwen3.5-9B), `card_choice.json` is written in that model's run folder, naming the preferred type. If that
first job has not started within 48 hours after it was queued, it is cancelled (it has written no rows),
`card_choice.json` is rewritten once to the alternative before any other job of that model is queued, and every job of
that model runs on the alternative. Once a job of the model has started on a card type, that type is fixed for every
later job of the model (qualification, calibration, development, load smoke, confirmatory, re-score); later queue delay
is not a reason to switch. Every job asserts at start that `torch.cuda.get_device_name` equals the device string in
`card_choice.json` and exits before writing any row if not. Non-Qwen models' outcome thresholds are therefore scored on
the same card as their loop.

**What the pin buys, and the Qwen3.5-9B switch.** For Qwen3.5-9B, A40 is the card of its threshold-source scores, so
the preferred card gives source and loop on the same type. Under a switch to H200, B1's frozen thresholds are kept;
refitting thresholds on the new card was rejected, because it would re-score B1's data and change frozen thresholds. §8
item 4 then becomes the declared measure of threshold-source drift. For Mistral-7B-v0.3 and Qwen3-8B the pin buys
nothing beyond source and loop on the same card, because their thresholds are scored in their own qualification phase on
their own card, so they use the largest pool. Gemma-4-31B-it needs an 80 GB card.

**Not used.** A100: the feature `gpu-a100` matches two SKUs with different device strings (feature `A100-80GB`: "NVIDIA
A100 80GB PCIe", nodes atl1-1-01-005-13-0 and -15-0; feature `A100-40GB`: "NVIDIA A100-PCIE-40GB", nodes
atl1-1-03-007-33-0 and -35-0), so the device assertion would fail or two SKUs would mix. L40S ("NVIDIA L40S"): not used.

**Cluster snapshot (read-only, 22 Dec about 23:30–23:50 EST).** A40: 4 cards (two nodes, two cards each), all in use at
the time and shared with another study; A100: 4 + 4; L40S: 32; H100: 48; H200: 48. Qwen3.5-9B's confirmatory run needs
about 26 hours of A40 time at B1's 0.125 s per query (900 episodes × 650 queries × 0.125 s × 1.3) and about 42 at a 0.20
s per query ceiling, on a pool of four cards, which is why it has an alternative and a switch rule. Gemma: an earlier
out-of-memory error in another study was a batch of 50 through the 262k-vocabulary head on an H100; QFL scores batch 1
with `logits_to_keep=1`, so memory is the weights plus one sequence (the smoke records peak memory). Every job excludes
node atl1-1-03-004-21-0 (ECC error, 21 Dec).

**Tests (CPU, before any QFL job; recorded at the implementation tag).**

1. Archive replay of the ten DS-CL conditions, with cross-scoring disabled (§8 item 1).
2. Differential mock test for all 13 DS-CL conditions and both shams on 60 episodes, plus the code diff of the
   correction logic against tag D3 (§8 item 2).
3. Outcome prompts pass all `outcome_messages` assertions and `_check_leakage` for every line on 100 random states and on
   all states that A1 visits under a mock model; the blind prompt contains no task line.
4. Spec builder: ids, partition labels and content hashes disjoint from DS-CL confirmatory and development sets and from
   `depdag_v1`, including the `load` phase and seed 31221004 (§2).
5. Calibration: the rule reproduces `dscl_calib_v1.json` exactly on the archived yes/no scores, and reproduces the
   Qwen3.5-9B outcome thresholds of §3 exactly.
6. Mock end-to-end run of all phases (`qual`, `dev`, `load`, `conf`) with checkpoint resume and self-replay; the load
   phase writes totals only.
7. Analysis on mock data with planted shifts recovers the shift. `analyze.py`'s readings must equal the predicates of
   `QFL_readings_spec.py` on the planted datasets and on the exclusivity grid, fed the same reported values that
   `analyze.py` uses (4-decimal estimates and bounds, and the frozen `holm` output on `p_flip_raw`; §5, numerical
   conventions); every dataset must return exactly one reading per contrast; its §11 rows (FIRES and ASSERTS) must equal
   the decision lists of `QFL_readings_spec.py` on all 3,168 combinations, and its combination rule must equal
   `compose()` on all 197,136 reference pairs at all eight locations; and the reading probabilities of §7 must be
   reproduced within Monte Carlo error (not exactly: readings at a bound tie depend on summation order, §7), at each
   model's N, 200 datasets, for $\Delta_B$, $\Delta_N$, $I_B$ and $I_N$.
8. A mock job with `use_prefix_cache` set to True, or with a mismatched device name, must exit before writing any row.

## 13. Points closed at the freeze

- N is not enlarged (§7 explains why a larger N would not change the probability of a cost reading at the margin itself,
  and would lower that of "cost present" there).
- Gemma-4-31B-it is kept and run, although DS-CL found no cost for it.
- The seeds 31221001–31221004 are registered (§2).
- The card parameters are frozen in `QFL_cards.json` (§12).
- The difference between QFL's question-free readout and the one written for CLX (§3) is a matter for CLX; QFL does not
  change.

## 14. Clarifications recorded at the freeze (before any data; no design change)

1. **The p-value the predicates receive** (§5, numerical conventions, item 2). The reviewed text named the estimate and
   bounds as reported to 4 decimals but did not name which p-value form the predicates use. Pinned to the conservative
   route that the frozen code already defines and that DS-CL used: the frozen `analyze_dscl.holm` applied within each
   family of two to `p_flip_raw`, reported to 4 decimals. The two possible forms differ only when an adjusted p equals
   0.049995, reachable only for interaction readings and only at an exact sign-flip count (probability of order
   $10^{-3}$); the §7 simulations used unrounded Holm, which differs far inside Monte Carlo error.
2. **Tie convention for the recovery ratios** (§5, numerical conventions, item 3). The recovery classes compare ratios of
   integer episode sums with 0.5 and 0.25, which can be hit exactly; the ratio is computed from unrounded sums and
   rounded to 4 decimals before the comparison, which equals exact arithmetic on integer data. The issue was descriptive
   (it decides one paper sentence and enters no family).
3. **Tag structure.** Version 2 planned one tag holding design, code and thresholds, under different branch and tag
   names. As for the project's other recent designs, the design is frozen first, at this tag; the code, the tests and the
   Qwen3.5-9B threshold file with its SHA-256 follow at an implementation tag before any QFL job. The Qwen3.5-9B
   threshold values are already fixed in §3, so the freeze script can only reproduce them (test 5); a mismatch is a bug
   handled under the re-tag rule, never a change of values.
4. **Names and paths.** The bootstrap and sign-flip function is `analyze_dscl.paired_boot_and_flip` (an earlier version
   named `analyze_dscl.boot_and_flip`, which exists only in `analyze_dspa`). Test (7) checks against
   `QFL_readings_spec.py`, the frozen copy of the version 4 reading module, whose code is unchanged and whose docstring
   and comments were edited only to remove references to private files.
