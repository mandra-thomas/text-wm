# Independent review of MXK before the freeze (branch research/mechanism-shortcut, 6f1a806), 2026-12-15

**Verdict: NO-GO as it stands.** Items, crossing, held-out status, eligibility and scoring are sound. The reading rules are not: a purely direct push of unequal size is read as "mixed" or "reverse" in up to 100% of simulated studies, and a
purely state-mediated effect is read as "mixed" in up to 100%. Both are fixable in `analyse.py` and section 7 without touching items, prompts or scoring.

No model was run, nothing was written on the cluster, no goal-conditioned score and nothing in MX/runs/eval was opened. My simulators: `rev_sim.py`, `rev2_sim.py`, `rev_elig.py`, `rev_l.py` in the scratchpad (same folder as this file).

## 1. Derivation

Let the goal effects net of J be Delta(goal, asked action); in = +1, top = -1.

| Mechanism | M* | I* | D* |
|---|---|---|---|
| direct push, size d_in for a matching "in" goal, d_top for a matching "top" goal | (d_in - d_top)/4, **0 only if equal** | (d_in + d_top)/4 | (d_in + d_top)/4 - (r/o)(d_in - d_top)/4 |
| penalty on the action not named, p_in under an "in" goal, p_top under a "top" goal | (p_top - p_in)/4 | (p_in + p_top)/4 | not 0 |
| state-mediated, linear in L, same strength lambda everywhere | lambda o | lambda r | 0 |
| same, strength lambda_c differs by condition | mean(lambda_c o_c) | mean(lambda_c r_c) | **not 0** if r_c/o_c differs by condition |
| same, strength differs by true state or goal type only | mean lambda times o | mean lambda times r | 0 (fine) |
| same, but the mixing is in probability, not in log-odds | not proportional to o | not proportional to r | **not 0 on L**, 0 on P |
| partial rule use | in r; handled by the correction under the linear model only | | |
| preposition priming, H-word naming, any extra line, push towards Yes | 0 | 0 | 0 |

Signs and the factor in (r/o)M* are right under the linear model. The fourth contrast that the 2 x 2 allows (does any H goal move "in" more than "top") is never formed, and that is the one that tells unequal direct pushes from a state route.

**Simulation** with the frozen `stars`, `correction`, `holm` and `reading`, on the real goal-free cell values of each eligible model's practice scores (96 worlds resampled, noise 0.4 nats). Share of studies; "repaired" is the rule in B1 and B2 below.

| Truth | Model | Frozen reading | Repaired reading |
|---|---|---|---|
| direct only, 1.0 nat for "in", 0.5 for "top" | all four | mixed 100% | direct only 97%, state + direct 3% |
| direct only, 0.5 for "in", 1.0 for "top" | all four | reverse 100% | direct only 97-100% |
| direct only, 10% of probability moved to "works" | Qwen3-8B | reverse 100% | direct only 100% |
| same | Mistral / Llama / OLMo | mixed 42% / reverse 27% / mixed or reverse 4% | direct only 100% |
| state only, 15% mixture in probability | Qwen3-8B / Mistral | mixed 98% / mixed 55% | state only 95% / 93% |
| state only, strength 0.05 in S and 0.4 in k1 | Qwen3-8B / Llama | mixed 100% / mixed 13% | state only 100% / 100% |
| state only, linear, equal strength | all four | state-mediated 95-97% | state only 98-100% |
| both routes | all four | mixed 100% | state + direct 98-100% |
| nothing | all four | "neither" 91-95% (400 studies each) | none named 99-100% |

The author's planted readers use only equal pushes, one strength and linear mixing, so section 10 could not show this.

## 2. Findings

### BLOCKING

**B1. M* does not identify the state route.** `analyse.py:63-72, 148-178`; design sections 4 and 7.
M* is called "an 'in' goal raises both actions and a 'top' goal lowers both", but it is an average that is also above 0 when only the matching cells move and the push is larger for "in", and below 0 when it is larger for "top". Equal pushes on the log-odds scale are not to be expected, since the two actions start at very different levels
(Qwen3-8B, S, practice: "in" +13.2 / -3.4, "top" +0.2 / -6.6). Failure: "state-mediated", "mixed" or "reverse" is reported for a purely direct effect.
*Smallest fix:* split M* into its two halves per world, net of J. Matching half: (goal in on "in" minus goal top on "top")/2. Cross half: (goal in on "top" minus goal top on "in")/2. M* is their mean. Name the state route only if M* passes Holm **and both halves exclude 0 in the sign of M***; likewise "reverse".
If only the matching half does, write "unequal matching pushes; a state route is not shown". Report both halves always; add unequal pushes and unequal penalties to `simulate.CASES`. Residual limit to state: unequal pushes together with unequal penalties in the right directions can still imitate both halves.

**B2. D* above 0 does not identify a direct part.** `analyse.py:90-103, 157-168`; design sections 4, 7, 8.
D* is 0 under mediation only if strength does not vary with r/o over conditions and mixing is linear in L. In practice r/o is 0.42 (S) and 0.70 (k1) for Qwen3-8B and 0.51 and 0.69 for Llama, and goal strength should be lower where the state is stated beside the question. Failure: "mixed: both patterns shown" for pure mediation.
Section 8 mentions the assumption but the fixed words do not.
*Smallest fix:* (i) compute D* within each condition with that condition's o and r, then average; (ii) name a direct part only if I* passes Holm and D*'s interval is above 0 on **both** L and P. Linear mixing gives 0 on L, probability mixing gives 0 on P, so each form is caught by one scale. If above 0 on L only: "beyond the linear
state-mediated share on log-odds only; no direct part is named". Add both planted cases. Cost: less power for a direct part where P is compressed, which must be said.

### MAJOR

**M1. The floor and ceiling flag misses most saturation.** `analyse.py:184-185, 117-121, 132-145`; section 6.
P averages two questions, so when both answers are pinned in the same direction ("No" to carried out and "No" to refused) P is near 0.5 and looks free. Practice, chosen format and conditions: Qwen3-8B flagged 25%, but at least one question outside 0.02-0.98 in 98% of items and both in 51%. Mistral 18% against 67% and 14%. OLMo-2 0% against 39%.
Failure: probability reading "usable" and the "unsaturated" sensitivity keeps saturated items, in the model with the strongest push towards No.
*Fix:* define saturation on the single-question probabilities (at least one outside; also show both outside) in the flag, the directional rows and the sensitivity. The sensitivity may then have too few worlds for Qwen3-8B; report that.

**M2. A negative D* deletes a shown state route.** `analyse.py:160-162`.
With M* above 0 and D* below 0 the words are only "the named action is lowered beyond ...". Two rows of the section 7 table apply and one is dropped, on an uncorrected 95% interval. *Fix:* always print the M* sentence and add the D* sentence.

**M3. Choice (c): a disagreement in D* voids the state route.** `analyse.py:195, 216, 153`.
D* cannot be 0 on both scales at once when answers are nonlinear, so sign disagreement in D* says nothing about M* (my runs: 4-5% for Qwen3-8B under pure mediation). *Fix:* disagreement in M* blocks only the state words, in I* or D* only the direct words. B2 (ii) already contains the second.

**M4. "It can delay no other job" is checked once, at submission.** `MXK_launch.py:118-119, 146-147`; `MXK_submit.sh:41-48`; section 9.
If MXK is pending and another session submits a job that the 1,920-minute limit holds back, MXK (90 minutes) still fits and starts first; `--nice` does not help, because Slurm skips limit-blocked jobs. I ran `step` in this situation: it does nothing. Such arrivals are likely (the caretaker and several sessions submit continually; 8 GPU jobs are pending now, 2 of them held by this limit).
*Fix:* when MXK is PENDING, re-evaluate `no_delay` on every tick and `scontrol hold` / `release` it (a held job must not count as cancelled by hand); repeat the check as the first lines of `MXK_job.sbatch`, before any scoring, and make a refusal there not count as a run. State the rest plainly: a job submitted after MXK starts can wait for up to 90 GPU-minutes of the budget.

**M5. Analysis is not certain, and no copy off the cluster is planned.** `MXK_job.sbatch:36`; `MXK_launch.py:130-143`.
The job analyses only if every model ended with 0. With one model failed or a clean stop after about 20:24 on 16 December, three finished models stay unanalysed (confirmed by running `step`); after a hand cancel nothing is analysed until no start is possible. Scores are safe and can be read later, but only if copied before access ends.
*Fix:* run `analyse` at the end of the job whatever `rc` is (seconds; unfinished models are already labelled "unfinished", and the launcher already ignores a partial analysis), and add to section 9 who copies `MXK/runs` and by when.

### MINOR

- **m1. 50-job limit not guarded.** `MXK_launch.py:101-107`, `MXK_launch.sbatch:17`. `MaxSubmitJobsPU` is 50; MXK holds 2 slots permanently (launcher and successor) and up to 3. The account is at 22 now. Fix: do not submit if 45 or more are listed, and submit the successor late in the run.
- **m2. "Direct" on "top" is half the push.** `analyse.py:95-99, 305`. A push d gives "direct" d/2 and "common to both goal types" d/2, so in the cancelling case the printed parts are -0.48, +0.24, +0.24. Fix: rename to "differential half" and say so in the line.
- **m3. False sentence.** `analyse.py:170`. "I* is not rejected" is also printed when I* is rejected below 0. Fix: separate words; also give I* below 0 its own sentence, it has none now.
- **m4. Multiplicity wording.** `analyse.py:274-281`. Holm is per model. With no effect at all, 5-9% of studies per model get some other word than "neither", so roughly 20-30% that at least one of four models does. Print this next to the counts. B1 and B2 reduce it to about 1% or less per model.
- **m5. Count line hides words.** `analyse.py:279` counts only the first reading, so a compressed "scales disagree" loses its log-odds words in the summary.
- **m6. Lock.** `items.py:34-35`: `holm` and `sig` come from `wf/research/mx/analysis.py`, which is not in MXK's hashes. The tag and clean-tree check cover the job, not a later analysis on a laptop. Add the file to `ANALYSIS_FILES`.
- **m7. Section 2 and "every goal effect is an error"** are right for H. Add that J's state is never given, so J lines are a preposition control and not a test of an assumed state of J.
- **m8. Answer mass** (Yes + No) is not checked in stage 2. Practice medians are 1.00 for all four models, so report it only.

## 3. Choices made where the design was silent

- **(a) Opposite signs, P compressed, no route named, log-odds words beside it:** it contradicts section 6 ("cannot count against the log-odds reading"), but is stricter, symmetric and shows both. Acceptable once section 6 is amended to say so, M1 is fixed, and it is applied per route (M3).
- **(b) D* above 0 with I* not rejected reads "undetermined":** accept. It is conservative. Correct the wording (m3).
- **(c) "Scales disagree" also covers D*:** reject in this form (M3).

## 4. What I checked and found sound

- **Items.** All 4,608 action-question prompts ("carried out", rules format): I recovered the state and the truth from the prompt text alone, 0 mismatches. All 6,144 comparisons with MX's prompts where they should coincide: 0 differences (rules format; the examples format is covered by the author's sample). I read four full prompts of both formats. State, asked action
  and goal are fully crossed; the goal cannot change the posterior over state or outcome; object names are disjoint from practice. No line contains "open" or "closed".
- **Held-out status.** The practice files hold the explore line only. The four models failed MX's practice gate, and MX's code scores nothing for such models. I did not open MX/runs/eval to confirm.
- **Eligibility.** All twelve model-by-format records match my own computation (file hashes, belief accuracy, state effects; t intervals agree with the listed bootstrap). Order: Mistral-7B (rules, S), OLMo-2 (rules, S + k1), Qwen3-8B (rules, S + k1), Llama-3.1-8B (examples, S + k1). Qwen3.5-9B is refused in both formats ("top": +0.07, -0.18 to 0.33).
  The rule uses no goal line. It selects models in which the two routes make different predictions, not a direction of the goal effect; selection on noise (Llama, "top": +0.46, 0.22 to 0.70) is checked again in stage 2.
- **Statistics.** Holm, world-level t, bootstrap over worlds with o and r re-estimated, power 0.31: correct. The error rates of M* and I* are nominal when there is no effect; the trouble is under real effects (B1, B2).
- **Run.** Goal lines only after the stage 2 gate; resume and torn lines; refusal of another card, format, hash or prompt; exit codes; at most one resume and the 2.5 h cap; `--deadline`; the successor chain ends after a final status; the launcher never cancels or changes another job. Live `squeue` output parses (pending jobs show `gres/gpu=1`; arrays are
  expanded by `-r`; unlimited limits count as infinite; a `squeue` failure does nothing). QOS limit confirmed: `gres/gpu=1920` running minutes, 50 submitted jobs. The author's 34 tests pass.
- With about 3,900 pending GPU-minutes now, the no-delay rule will probably not hold for many hours; "not run" is a realistic outcome and is reported properly.

## 5. GO or NO-GO

**NO-GO.** It becomes **GO** when B1, B2 and M1 to M5 are in, `frozen.json` is rewritten, section 10 is regenerated with unequal pushes, unequal penalties, strength by condition and probability mixing, and wrong routes appear in about 5% or fewer of those studies (unequal pushes combined with unequal penalties excepted, as a stated limit). A short check of the diff is enough;
no second full review. M4 and M5 concern only the launcher and may follow in parallel, but must be in before submission.

What would change my mind without the changes: an argument, before any goal line is scored, that a direct push must have the same size in log-odds for both actions and that an assumed state acts equally strongly in S and k1. I see none. Alternatively the study could be frozen as purely descriptive, with the four cells and no named routes.

---

# Confirming review of the diff 6f1a806..36634ba, 2026-12-15

**NO-GO at 36634ba, for two wording errors in `analyse.py` only. GO once items 1 and 2 are in, `MXK_simulation.json` and `frozen.json` are rewritten and the tests pass; no further review needed. Item 3 must be in before the launcher starts, but is outside the frozen code.**

1. **False fixed sentence** (`analyse.py:232-233`, old code, missed in the first review). "The goal-type effect of the H lines belongs to the preposition (not larger than with the J lines)" is printed whenever M* is rejected *below* 0, because the test is `m <= 0` and the comparison is signed. It appeared in 100% of my studies with a direct push larger for "top", a penalty larger under "in", or a true reverse pattern, all with no J effect, and in 100% for all four models on the author's own planted cases. It contradicts the route sentence beside it. Fix: condition `sign(MH) and m != sign(MH)`; comparison `sign(MH) * MH["est"] <= sign(MH) * MJ["est"]`. I tried it: the sentence is gone in those cases and still appears under preposition priming of either sign.
2. **Question (4): no.** The report says "no direct part is named (the probability scale is compressed ...)", but nowhere that such a model *cannot* have one named whatever its size, nor that this is not evidence against one; the count line says only "not named". The design (line 132) has the first half, not the second. Fix in `reading`, whenever `compressed`: "In this model no direct part can be named, however large, because the probability scale is compressed; this is not evidence against one, and the log-odds-only words are not evidence for one (a purely state-mediated effect that mixes in probability gives them too)". Same sentence in section 8.
3. **The launcher can die silently** (`MXK_launch.py`, `main`: `write_status` inside the `except`; `successor`). A full disk or file-system error there ends the process (reproduced); so do a memory kill or no free slot during the whole last hour. `--requeue` covers node failures only. STATUS then stays "IN PROGRESS", a held GPU job stays held, and `mac_watch_mxk.sh` does not look at the age. Fix: in `pass()`, notify when MXK is not over and the "checked" time is more than 1 hour behind ICE time.

**(1) Findings.** B1, B2, M1 to M5 and m1 to m8 are resolved, by the right logic. Own generator (other base values, strengths that vary between worlds, pushes in one question only, probit mixing; 25 mechanisms, unsaturated and pinned to "No", 100 studies each; 800 for eight of them): unequal pushes or penalties name a state route in 2-5%; pure mediation names a direct part in 0.5-3% (800 studies); no effect 1%; both routes found in 100% when unsaturated. My own recomputation of M*, halves, I*, D* by condition agrees to 1e-15. 63 tests pass.
**(2) Launcher and job.** Hold and release reach only the id of PAS-MXK-main; a hold by a person is left alone. The start check excludes its own job by name. Exit 75 is no run, capped at 6. Two launchers cannot run together (singleton, also after a requeue). The study cannot run twice (name check, two-run cap, 150 minutes, DONE markers). Provisional and final outputs cannot block each other. The 45-job guard is right. Live `squeue` output parses.
**Requeue:** nothing calls `scontrol requeue`; Slurm does it after a node failure. `JobRequeue=1`, limit 5, so it should be allowed, but no requeued job of the account exists since 20 November and a Lua submit plugin is active: unconfirmed. After launch check `scontrol show job <id>` for `Requeue=1`.
**(3) Hashes.** Items, lines, prompts (both formats) and eligibility are unchanged; only `code_sha` and `analysis_sha` changed, `frozen.json` is current, and the simulation file carries the same `analysis_sha`.
**Mac watcher stop rule:** correct. It needs a verified copy begun when the copied status was already over, plus the four CL2 logs, or 18 December 06:00.

Optional: (a) `check_start` exits 1, not 75, if `squeue` hangs for 300 s, which uses up one of two runs; catch exceptions and return 75. (b) State as a limit that an assumed state acting more strongly when "in" is asked than when "top" is asked is named as a direct part (100% in my runs at 0.3 against 0.1).
