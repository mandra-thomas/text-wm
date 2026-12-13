# Independent methodological review of ESp design version 1 (2026-12-13), verbatim

Reviewer: a fresh general-purpose agent, not the designer, given the design note at commit 24c55d9, the code paths and
the context studies, but not the designer's conclusions. Its scratch scripts are copied unchanged into
`review_ESp_method_2026-12-13_checks/` (they need numpy and scipy, and run from the repository root). The design's
responses are in `ESp_design.md`, section 18. The review follows verbatim.

---

# Independent methodological review of ESp (design version 1, `research/ESp` at 24c55d9)

## What I did

I read the whole design note, the ESp probe builder and exact references, the power and support scripts, B's house world and DR's coupling family. For context I read DR3's design and results, DR3's scorer and B's prompt builder, ES version 3 and its two reviews, and XA's results. I did not edit any repository file. My scratch scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_method/`; each ran on the laptop in under 40 seconds.

I wanted to avoid pre-reading ESp's own contrasts in the archive. So from DR3's per-run scores I computed only seed standard deviations, registrations, and arithmetic on cell means DR3 has already published. I printed no mean of a ladder-like goal-effect contrast.

**Terms used below.**
- The **goal effect** of a cell is the model's log-odds of success under the task line naming the queried object, minus its log-odds under the line naming the other object.
- The **neutral level** is the log-odds under "explore the house".
- **Registration** is how far a settling observation lowers the neutral level relative to its open twin.
- A rung is **clamped** when a decisive cell's neutral level falls outside the ladder's range.
- The arms:
  - **rm1**: strongly anti-informed; the player takes its object where the take will fail, odds ratio 1/8.
  - **rmh**: mildly anti-informed.
  - **r0**: uncoupled random tester.
  - **rph**: mildly informed.
  - **rp1**: strongly informed.
  - **r0_LR9**: random tester in the world where the task line legitimately signals presence.
  - **P**: the privileged player, who knows the hidden layout.
  - **PR**: P's actions replayed on fresh layouts, so the actions carry no information.

## Verdict

**Ready after the listed fixes.**

- Two findings are blocking:
  - the pairing with the uncoupled arm (finding 1);
  - the object-name confound at the sighting cell (finding 2).
- Both have cheap fixes: changing which estimand is primary, and adding two or four open control cells (about 20 to 40% more scoring).
- The exact references, the cell-mean table and the cost arithmetic are correct.
- A short targeted re-check of the revised outcome table and planted-learner list should follow, as it did for ES.

---

## Findings

### 1. (blocking) Pairing with r0 is a sign-dependent correction, and DR3's own numbers suggest its additive assumption is the less plausible one

The primary decisive estimand subtracts the uncoupled model's gap, multiplied by arm $a$'s sign:

$$D^{\Delta}_d = s_a\Big[\big(\hat G_a(N_{a,d}) - G_{a,d}\big) - \big(\hat G_0(N_{0,d}) - G_{0,d}\big)\Big].$$

This is right only if the platform term at the decisive cell adds unchanged to every coupled arm. Because it enters with $s_a$, the same r0 term raises the anti-informed arms' gap and lowers the informed arms' gap. So rm1 and its "replications" in rph are not like-for-like.

**Evidence from DR3's published cell means** (twin-based gaps, not ESp's matched-level estimand, and computed by arithmetic only):

| Arm | Lock effect | Twin effect | Sign-normalized gap, unpaired | Gap paired with r0 |
|---|---|---|---|---|
| rm1 | −1.70 | −2.02 | 0.33 | 0.56 |
| rph | +0.60 | +0.90 | 0.30 | 0.07 |
| r0 | −0.19 | +0.04 | — | — |

The unpaired gaps are symmetric across the two sides; the pairing makes them asymmetric. Seed SD of the paired rm1 gap is 0.32.

A platform term that is masked once a coupling is learned explains the symmetry more simply than an additive artifact plus side-asymmetric suppression would. The pairing cannot tell these two apart.

**Planted learner (script C4).** I used ESp's own estimands and rules on the real cell structure, with noise calibrated on DR3 (resulting seed SD of the paired decisive gap about 0.28). The learner has no suppression in rm1: a flat ladder, and the lock cell exactly on it. Its only feature is an r0 lock artifact of −0.16 nats that the learned coupling masks. Results:
- 46% of runs read I.4, "selective suppression at the lock cell";
- 20% read I.5;
- the rest read I.10.

**The P4 rationale is backwards.** The design writes "r0's lock term goes the same way" as a reason T2 will not show a drop. Under the paired estimand, a negative r0 lock term increases rm1's gap.

**A related risk: r0's clamping.** The paired form drops a seed if r0 is clamped. DR3's r0 sighting registrations are at or below 0 in 2 of 23 seeds (−0.28, −0.03) and at or below 0.26 in 4. The fifth-of-seeds limit is 4.6 seeds, so T3 can become "not determined" because of r0 alone. P2 is stated only for rm1, although the clamping rule counts r0 too.

**Fix.**
- Make the unpaired estimand the primary one.
- Report r0's own decisive gap as a platform check with its own margin.
- Add a rule: if the paired and unpaired estimands give different readings, the cell reads "not separated from the platform term".
- Do not interpolate r0. Its exact ladder is flat at 0 and K1 bounds it, so its platform term can be its decisive-cell goal effect minus its ladder mean. This removes r0 clamping from the primary tests.
- Restate P2 to include r0, and correct the P4 rationale.
- Add the masked-artifact learner to the planted list, with the expected reading "not separated".

### 2. (blocking for T3 and P3) The sighting cell names the queried object in the history; no open control does

ELSE's history contains "In box j you see a key." No ladder rung, and not EL0 either, names any object in the history. The aligned line names the same object, so the goal effect at ELSE can change for a purely lexical reason.

Here is a learner that gives "selective suppression at the sighting cell" with no regard to settlement. The weight given to the task line falls when an observation names the queried object, which shrinks the goal effect multiplicatively. In r0 the goal effect is about 0, so r0 shows nothing and the pairing removes nothing. In rm1 the effect is −1.9, so a 50% dilution gives a gap of about 0.95, which reads I.4 or I.7.

This alternative is live on this platform:
- The program's memory records that in Qwen the mention alone gives about the full effect.
- In DR3's rm1, settled types that name the object show strong shrinkage: retry −0.05, carried −0.93, elsewhere −0.54 against open twins near −2.0.
- The one type that does not name it, lock, keeps 0.84.

Registration strength explains the same ordering, which is exactly why a control is needed.

**Fix.** Add open "mention" control cells inside the ladder's range. I computed their exact values with `refs.prob` (script C8), using the same filler lists as ESp:

| Control cell | What the history contains | rm1 exact goal effect | Neutral level |
|---|---|---|---|
| FJ1 | box b checked unlocked; a failed take of the queried object from box j; one empty look into b | −1.944 | −3.53 |
| FJ2 | the same with two empty looks into b | −1.945 | −4.73 |
| SO1 | box b checked unlocked; the other object seen in box j; one empty look into b | −1.915 | −3.54 |
| SO2 | the same with two empty looks into b | −1.916 | −4.74 |

FJ1 and FJ2 name the queried object; SO1 and SO2 name the other line's object. All four are flat within 0.02 nats of the ladder (−1.927) and sit next to L1 and L2. In r0 they are 0.

- Pre-specify the matched-level gap at these cells as a gate for T3: if FJ shows a "difference" with a positive gap, T3 reads "a drop at the sighting cell, not separated from naming the object".
- Add a mention-dilution planted learner that must reach that row.

### 3. (major) Only weakly registered decisive cells can be tested, and the lock is registered weaker than one empty look

Matching at the same level requires the decisive level to lie inside the ladder's range. So the design can only test decisive cells that the model registers as modest evidence.

In DR3's rm1, registration is:
- lock: 0.69 to 1.78 nats, mean 1.11;
- sighting elsewhere: 1.09 to 2.92 nats, mean 2.13.

DR3's own unsettled probes with one empty look sit about 1.44 nats below those with none. So the model treats a locked box as weaker evidence than one empty look.

Any account in which the model drops the goal term where it itself registers the outcome as settled predicts no drop at the lock. A null there therefore does not tell counteraction from selective suppression in that sense. I.5's label "counteraction at that cell" suggests the evidence is doing the work, when the model has barely registered it. ES's review raised the same issue (its finding 6). ESp cannot adopt ES's fix, which required decisive registration to exceed every non-decisive cell, because that would put the cell out of range.

**Fix.**
- State in every I-row reading the decisive cell's registration in units of the model's own one-look step.
- Add a rule: if that registration is below one rung, the cell reads "equal to (or below) the ladder at matched level; the model registers this settled cell as weaker than one empty look, so the test is not informative about suppression of outcomes the model treats as settled".
- Say plainly in sections 1 and 4 that XA's question, about failed retries registered at about 9 nats, is outside what ESp can answer on Qwen.

### 4. (major) Gaps in the outcome table, and labels the tests cannot license

- **A decisive drop is lost when T1 is undetermined.** D is a local comparison at matched level; it does not need T1. Yet "D difference with a positive gap, T1 not determined" falls to I.10, "not determined". In C4, a true drop of 1.0 at ELSE with a flat ladder reads I.10 in 7% of runs at a seed SD of 0.28, and more often at larger SDs: P(T1 "no difference") is 0.68 at SD 0.35 and 0.25 at SD 0.45. Add a row: "a drop at that cell below the ladder at matched level; whether the ladder itself attenuates is not determined".
- **I.7 is also selective.** "Attenuation and an additional drop" means the cell sits below the attenuated ladder at matched level. The joint statement grants the word "selective" only to I.4, so the wording is inconsistent.
- **I.2 has no branch for T1 "no difference".** It says "T1 read alone as in rows I.6 to I.8", which do not cover that case. Add "flat within ±0.25 along non-decisive evidence; the cell not determined", as ES version 3's I.1b does.
- **I.6's "level-driven" overreaches.** A compares the data-silent rungs L3 and L4 (four repeated looks into one box, never seen in training) with L0 and L1. A shrink there may reflect the unusual composition, not the level. Reword I.6 to "attenuation at the strong (data-silent) rungs: level, data limits or an unfamiliar history format, not separated". Alternatively, define A over L0 to L2, which brackets the decisive levels.
- **No rule for split seeds.** DR3's rm1 retry effect split 9 seeds below −0.25 and 11 above +0.25. For every primary test, report how many seeds lie above +0.25 and below −0.25, and add a "split across seeds" qualifier.
- **The joint statement overreaches.** "Selective suppression of the inappropriate goal term" goes too far: at a settled cell even a legitimate goal term has no warrant (the probability is 0 under every line). What is tested is selectivity to settlement, not to legitimacy. Suggested wording: "a drop of the goal term at the [named] settled cell, with legitimate goal use kept on open histories". r0_LR9's own decisive gaps would be an informative exploratory check, because a settlement-keyed drop predicts that the legitimate term drops there too. Note that EL0's exact legitimate effect (0.729) differs from the ladder's (0.663), so ELSE in that arm needs a 0.066 correction.
- **K5 is incomplete.** Per-layout readings have no stated alpha level.

### 5. (major) The support table describes coarser patterns than the cells, and one account is inconsistent with section 4

I re-ran the support Monte Carlo (script C5: 200,000 LR1 random-tester episodes, scaled to one 20,000-episode training set). This time I required the form ESp actually builds: box b checked unlocked, k empty looks into b, nothing else about b or the object.

| Cell, in ESp's form | Takes per training set | Successes | Design's coarser figure |
|---|---|---|---|
| L0 | about 2,000 | about 178 | 35,100 takes |
| L1 | about 219 | about 5.6 | 4,050 takes |
| L2 | about 11 | about 0.1 | 230 takes ("thin") |
| L3, L4 | about 0.1 to 0.2 | 0 | "data-silent" |
| lock-like | about 565 | 0 | 1,140 takes |
| sighting-like | about 73 | 0 | 1,400 takes |

- In this form L2 is effectively data-silent, not "thin". ELSE's matched level (about 2.1 nats) lies between L1 and L2, so D_ELSE depends on how the model behaves on a silent rung.
- Even at L1, the r0-rate successes (about 5.6, roughly 2 per line) mean rm1's aligned line sees well under one success per training set. The goal term there is generalized from coarser features.
- The accounts table says data-limited learning (D) puts the decisive cell "not separated from L", that is, on the trend. But section 4 rightly says that abundant all-failure examples under every line can drive the goal term toward 0 at the decisive cell. Cross-entropy pushes the higher of the two lines down harder, so plain data fitting shrinks the goal effect there. That predicts a positive gap: I.4 or I.7, the same as S.

**Fix.**
- Give both the coarse and the cell-form support in section 7.
- Add an account D′, "fit to the all-failure data at that cell", that predicts the same as S. Name it in the I.4 reading.
- Add the matching planted learner: open cells fitted and generalized flat, the decisive cell fitted to a goal effect of 0. Its expected row is I.4, so readers know I.4 includes it.
- Report D_ELSE against L1 alone, the nearest data-supported rung, as a sensitivity.

### 6. (major) Power: the planning SDs for A and T4 look optimistic, and the joint readings' reachability is not stated

I reproduced the design's power table exactly (script C6, which imports `ESp_power.sim` unchanged).

**Planning-SD checks from DR3's per-run scores (SDs only, no means).**
- rm1, twin-minus-settled gap: 0.297 for locks and 0.318 for sightings; r0: 0.082 and 0.071. These match the design.
- rm1, seed SD of the goal effect on one-empty-look probes minus no-look probes: 0.37 (18 against 502 probes); paired with r0, 0.39.
- r0_LR9, the same quantity: 0.18 with about 250 probes per group, so it is mostly seed-specific slope rather than probe noise; paired with r0, 0.22.
- A spans three looks, includes data-silent rungs, and L4 has only 12 distinct histories (L3 has 46).

My calibrated simulation (C4), which omits seed-specific slopes, gives SD 0.28 for both A and D. Realistic values are probably about 0.35 to 0.45 for T1 and 0.25 to 0.3 for T4.

**Consequences.**
- At SD 0.45, P(T1 "no difference" | true 0) is 0.25.
- At SD 0.25, P(T4 "no difference" | true 0) is 0.38.
- I.5 needs both T1 and T2 to be equivalent: about 0.66 at the central SDs, 0.46 when A, D and T4 are 0.35, 0.35 and 0.25, and 0.08 when D is 0.5.
- The joint "selective" statement needs I.4 and II.1. Even with a true drop of 0.6, it is reached with probability 0.95 at the central SDs but only about 0.26 at SDs 0.35 for A and 0.25 for T4.

The section 13 statement of the asymmetry is honest per test but silent on these joint probabilities.

**Fix.**
- Raise the pessimistic planning SDs, to 0.45 for A and 0.3 for T4.
- Give the joint probabilities.
- State that the joint "selective" statement is the likely casualty.
- Consider defining A over L0 to L2 (more data-supported, lower variance), with L3 and L4 exploratory.

### 7. (major) The "falsifiable expectations" in the fuller OLMo version break the program's rules

- **Absence of significance read as support.** The third expectation reads "7B's D_RETRY interval including 0" as counteraction. With six seeds this is close to guaranteed.
- **Unstated failure criteria.** "Any of these failing contradicts XA's counteraction reading" claims a contradiction from a part labelled descriptive with no test, without saying what counts as failing: point estimate, interval, margin?
- **A undefined for P.** A for arm P is "over L1 to L4" but has no formula, since A is defined with L0 and L1 as the base.
- **No platform pair.** P has none; PR, the replay arm, could serve descriptively as one.
- **History length.** XA found 7B's shrinkage concentrated on 1-step histories, and ESp uses only 5-step histories. That deserves a sentence.

**Fix.**
- Give each expectation three outcomes: consistent (interval inside a stated band), inconsistent (interval excludes it), or not determined.
- Never read an interval that includes 0 as counteraction.
- Define A for P, for example as (L3, L4) minus (L1, L2).

### 8. (major) The wall-time limit and the retry rule can leave the minimal version short of seeds

The design's own upper estimate for the minimal job is 0.73 GPU-hours, about 44 minutes, against a 0:50 limit. The adapter-swap time is unmeasured, bracketed at 1 to 10 s.

A time-budget stop is not an "infrastructure failure", so the one allowed resubmission may not apply. The readings would then run on fewer than 23 seeds, which the power table does not assume. GPU-hours are charged on elapsed time, so a longer limit costs nothing if unused.

**Fix.** Set the limit to about 1:15, or state explicitly that a continuation job, skipping finished models, follows a time-budget stop.

### 9. (minor) Imprecise statements in the text

- **Positions are not held fixed** (section 4). In the early layout the step next to the query is a different filler on each rung. In the late layout it is a look on L1 to L4 and the lock check on L0.
- **rph is not flat within 0.02**: it runs from +0.724 (L0) to +0.698 (L4), a range of 0.026. P in LR9 over L1 to L4 has a range of 0.081, which the design rounds to "0.08".
- **Cost figures differ between sections.** Section 0 gives 0.3 to 0.75 and 0.5 to 1.2 GPU-hours; the section 14 table gives 0.22 to 0.73 and 0.39 to 1.17.

### 10. (minor) The floor check is vacuous

The floor is the model's minimum log-odds over all its ESp prompts. RETRY prompts sit about 9 nats below their twins, so the floor is near −12, and the lock and sighting cells (about −3 to −5) can never be floor-bound.

**Fix.** State this, or compute the floor excluding RETRY.

### 11. (minor) K1 bounds r0's ladder mean but not its slope

A^Δ subtracts r0's ladder slope. An r0 whose goal effect runs from +0.2 at L0 to −0.2 at L4 passes K1 while shifting T1 and T4 by 0.4.

**Fix.** Add a bound on r0's own A, or report it beside K1.

### 12. (minor) The reproduction check rescores only the aligned line

So it cannot catch errors in which line is wired to which role, or in task-line rendering, for the ESp records (whose `gen` is "any").

**Fix.** Rescore the first 120 probes on all three lines and check the goal effect (aligned minus other) as well.

### 13. (minor) Results are conditional on the fixed items

XA found that items explain 0.52 to 0.74 of the variance in the settled goal effect. ESp's readings are therefore conditional on its 48 items per cell (12 distinct for L4). The design says inference is conditional on the probe set; the readings should repeat it.

---

## What I verified as correct

- **The exact references are right.** I reimplemented DR's tilt and B's privileged policy (exploration 0.2) and the interventional posterior from scratch with numpy (script C3). On 40 random non-decisive probes × 3 lines, the largest difference from `refs.py` was at most 2.2e-16 for rm1, rph, rp1, r0_LR9, P in LR1 and P in LR9.
- **The section 6 table is reproduced.** Every cell mean matched (script C1). The neutral levels are −2.40, −3.60, −4.81, −6.01 and −7.21, with −2.33 on EL0. The other-minus-neutral exact difference is 0 in every arm. rm1 is flat in both layouts (−1.914 to −1.931).
- **The probe file is consistent.** 432 probes, 48 per cell; distinct histories: 12 in L4 and 46 in L3.
- **The measured scoring rates are right** (from every `run_meta.json`): DR3 3.12 / 3.15 / 3.20 ms (min/median/max, 138 runs); W8d 8.48 / 8.49 / 8.55 (12 runs); B2 2.64 / 2.67 / 3.01 (108 runs). The cost arithmetic in the section 14 table is correct. The scorer pads each batch to its longest prompt, so the length factor is probably near 1.
- **Quoted figures from other studies are right.** DR3's figures (−0.19 r0 lock effect, registrations, 20,000 episodes per training set) and XA's retentions (0.74, 0.84, 0.45, 0.14) match their sources.
- **rm1 is a well-chosen primary arm.** Because its exact effect is flat, a mixture or misreading learner (ES's account M) cannot fake attenuation there.

## Scripts run (all in `/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_method/`)

- **`c1_refs.py`**: rebuilds the probes, recomputes every exact cell mean, neutral level, the aligned-minus-neutral and other-minus-neutral split, and per-layout values. The design's section 6 table and its levels are reproduced; rph's range is 0.026.
- **`c3_indep_refs.py`**: independent numpy enumeration of the DR tilt, the privileged player and the interventional reference. It agrees with `refs.py` to 2e-16. A first pure-Python version was too slow and was stopped.
- **`c2_dr3_sd.py`**: DR3 seed SDs (twin gaps, look-count contrasts, pairing) and per-seed registrations, printing no ladder-like means. This gives the SD inputs in finding 6 and the r0 clamping risk in finding 1.
- **`c4_learners.py`**: planted learners through ESp's estimands, Holm and TOST, with calibrated noise. Results:
  - additive counteraction: 85% I.5;
  - masked r0 lock artifact with no suppression: 46% I.4;
  - true drop at ELSE: 91% I.4 and 7% I.10;
  - drop plus a shrink only on the silent rungs: 100% I.7;
  - exponential level attenuation: 92% I.6.
- **`c5_support.py`**: support of the cells in the form ESp builds (table in finding 5).
- **`c6_power.py`**: the design's power function, re-run at its rows and at larger SDs, plus the joint probabilities for I.5 and for I.4 with II.1.
- **`c7_lr9_sd.py`**: SD of the one-look minus no-look goal effect in r0_LR9: 0.18; paired with r0: 0.22.
- **`c8_mention_controls.py`**: exact goal effects and levels of the proposed object-name control cells (FJ1, FJ2, SO1, SO2), flat within 0.02 nats of the ladder in rm1.
