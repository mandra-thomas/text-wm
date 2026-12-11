# Fresh confirming review of Study T (commit 2dacd380)

(Saved verbatim from a fresh independent reviewer, 2026-12-11. Scope: the TextWorld pairs, and everything after 1ade1d87.)

## Verdict: NOT ready to freeze yet. Ready after three small blocking fixes (findings 1–3), plus the should-fixes you accept.

No redesign is needed. No item rebuild is needed, and nothing exceeds the cap. Findings 4–6 should be settled now, because they cannot be pre-specified after scoring.

## The four questions on the pairs

**(a) Could the `inventory` count alone let a checkpoint pass, or fake a stage difference?** On cb alone, yes: its AUC is 1.000. For a language model I think a pure count is unlikely. The readout is "take" against "can" after "You", and an extra `inventory` line mostly raises "You are", which cancels in that ratio.

**(b) Does requiring ceq as well close the route?** It closes that route and the steps-since-named route. It does not close the family. I computed these on the built file (331 pairs); each reader below passes 0.70 on **both** pairings by itself:

| Reader (no location tracking) | cb | ceq | How likely for a language model |
|---|---|---|---|
| Less text since the object (or receptacle) was last printed | 1.000 | 1.000 | Plausible: graded attention recency. Equal in steps on cb, but not in characters |
| Last move is not "go west" (it is "go west" in 318 of 331 failures) | 0.961 | 0.961 | Unlikely: nothing in the prompt teaches it |
| Fewer "You can" lines (4.23 against 3.23 per history; exactly one more in every failure) | 0.762 | 0.762 | Plausible: copying acts directly on the decision token |
| Fewer moves | 0.789 | 0.789 | Weak |
| Fewer characters | 0.714 | 0.768 | Weak |

So a pass, or an E1 reading, still does not show state tracking.

**(c) Is the printed limit right and everywhere?** Placement is nearly complete (finding 7). The wording overclaims (finding 1).

**(d) Are E2 and E3 safe?**
- **E2 is safe from the additive artefacts.** Aligned and swapped share the whole history. Its one exposure is the gate: a checkpoint can be declared "competent" by these cues.
- **E3 is less safe.** It compares the goal's shift on a three-`inventory` success with its shift on a two-`inventory` failure, on cb only, so a goal-by-history interaction enters it. It also breaks at the AUC ceiling (findings 5 and 6).

## BLOCKING

**1. The printed limit and §4.2 overclaim** (`analysis.LIMIT`; design §4.2 "neither single-cue reader passes"; the `delayed.py` docstring "a reader that uses only one cue fails one of them"). The limit says "no single one of these cues can produce a pass or a stage difference", then adds "Fewer moves alone scores 0.789". A reader would not learn that 0.789 passes **both** pairings, or that one cue (text distance) scores 1.000 on both. It also points to a "'count' column" that is a table, and "names the object one observation later" should read "more recently".

*Fix (text only).* Replace from "A checkpoint must reach…" with: "Requiring both removes those two readers. It does not remove readers that work on both pairings: how little text has passed since the object was last printed (AUC 1.000 on both), fewer 'You can' lines (0.76 on both), fewer moves (0.789 on both), fewer characters (0.714 and 0.768). Any one of these could produce a pass or a stage difference. Read a marked number as discrimination of these pairs, not as state tracking. The 'count' table shows the effect of one more `inventory` step." Add text distance and the "You can" count to `CUES`, and correct §4.2 and the docstring.

**2. The EXIT trap makes every healthy main job end as FAILED and skips the `/tmp` cleanup** (`T_gpu.sbatch`, the `trap` line). In the normal path the background submitter has already exited, so `kill` fails. As the last command of an `&&` list under `set -e`, it aborts the trap. I reproduced the pattern on ICE (bash 5.1.8): exit code 1, and the cleanup after it did not run. Results survive, but both mains read as FAILED. If the last unit failed, up to about 16 GB of weights are left behind, against §5.1's promise.

*Fix:* `trap 'kill "${SUBMITTER:-}" 2>/dev/null || true; rm -rf "${LOCAL}"' EXIT`

**3. The dry run has not been done on the items that will be scored.** Job 7689125 built 1,655 TextWorld items; the frozen set has 1,986. No `dtwin2` item has passed any checkpoint's sequence checks or the chat gate. The smoke covers three pairs. A later bad item raises `SystemExit`, loses that whole unit, and is by rule never retried.

*Fix:* run `T_MODE=check` (CPU) at the commit to be tagged, with `check rc=0`, and rerun the tests after the fixes (7689526 at 2dacd380: COMPLETED in 43 s).

## SHOULD-FIX

**4. "You can" is not the failure reply, so add "You take" against "You can't".** The failure's first unambiguous token is the one after "can". On X2-D1's archived transcripts (neutral line, mention-matched failures), the probability of that next token given "You can" has median 0.70 for OLMo-2-7B-Instruct (10th percentile 0.21) and 0.95 for Llama-3.1-8B-Instruct. So for OLMo a large share of "You can" mass is not the failure reply (presumably "You can go…"). The decision score and the mass gate both count it as failure. This is the copying route in (b), and a stage that changes repetition strength would move E1.

*Fix (analysis only; stored log-probabilities suffice):* pre-specify an exploratory readout, the decision score minus the failure text's next-token log-probability, with its AUCs, E1–E3, and the mass p(You take) + p(You can't), beside each primary result.

**5. E3 should use both pairings, like E1.** Change its population to `("cb", "ceq")`. The failures are shared, so little power is lost.

**6. False "the same" at the ceiling.** If a checkpoint's AUC is at about 1.0 under both lines (easy here, given the cues), C2 is clipped to exactly 0 in every draw. The equivalence p is then 0 and the reading is "the same". *Fix:* if any AUC entering E1 or E3 is at least 0.98, report "at ceiling" and treat "the same" as not determined.

**7. Places the limit misses.**
- `gate()` writes AUC values without † into the "not interpretable" reasons. If a whole exploratory family is blocked, the limit is not printed under it.
- The neutral gap, Brier score, $\rho$, the competence-matched pair counts and the "competence rises" lines carry the same artefact, unmarked.

*Fix:* put † in the reason strings and treat a blocked cb test as marked; widen the limit to "an AUC, gap, Brier score or ratio".

**8. The analysis can be submitted too early.** In `attempt()` only the first `squeue` is guarded. If the second one (the `mains` query) fails, `mains` is empty and the analysis is submitted with **no dependency**. It runs on partial scores, and the marker blocks a correct one. *Fix:* `[[ -n "${mains}" ]] || { say "no main job found; retry"; rmdir "${LOCK}"; return 1; }`. This always runs inside a main job, so the list is never truly empty.

**9. After any aborted chain, the analysis is silently never submitted.** The `sacct` search matches any T-analysis job since 11 December, in any state. Example: the smoke fails, the mains do no work, the analysis completes on nothing, you fix and re-tag. The new chain finds the old job, writes the marker and stops. *Fix:* use the chain's own start time (written by `T_submit.sh`) as `-S`. Add `gates/submitted.txt` and `gates/analysis_job.txt` to the "delete before a re-tag" note.

**10. Partial submission at the job cap.** The account showed 46 jobs (one was T's finished test), and the QOS limit is 50. If `sbatch` refuses a main after the smoke is in, `T_submit.sh` exits, and a rerun says "already submitted". *Fix:* refuse to start unless `squeue -h -u $USER | wc -l` is at most 47.

## MINOR

**11.** "Failing loudly" has a hole: if the cap stays full until the last main job hits its wall time, `final` never runs and no `ANALYSIS_NOT_SUBMITTED` file appears. Only the log shows it.

**12.** `final` can hold an idle GPU for up to 5 minutes, only when the gate refused everything or no slot was found. Acceptable.

**13.** "Higher" on cb with "higher, within the margin" on ceq prints "the two pairings differ". That is conservative, but the wording misleads. The full-score table shows only cb's change for E1.

**14.** §6.4's precision is per pairing. State that requiring both pairings makes E1 even less likely to be determined.

## Was the smoke-gate explanation honest?

**Yes, with one overstatement.** It discloses the loosened allowance (120 s to 45 s) and admits the first repair "showed nothing". The 0.85 rule is unchanged (checked in git). But "the small job really was too short" is too strong. By my arithmetic, 1.13 h needs both the 120 s allowance, which its own point 3 calls too large, and a cold 300 s load charged to all four A2 units. With 45 s it is about 0.96 h, under the 1.06 h limit. So the cause was mostly pessimistic test and overhead assumptions, and the extra time was margin. This is moot now: job A's primary part projects to about 1.6 h against a 2.55 h limit.

## Checked and fine

- **No main runs without a valid smoke**: the gate file is per job, tied to the tag commit, and checks items, revisions and completeness. A crashed or missing gate means no work. No scientific gate is bypassed.
- **Slots and cap:** never more than 3 for the chain; 1 + 3 + 3 = 7.0 GPU-h; `OverTimeLimit` is 0.
- **Double submission:** the marker, lock and queue search suffice.
- **In-job `sbatch`:** the CPU partition allows submission from all nodes. No leaked variable (`T_UNITS`, `CUDA_*`, paths) changes the CPU analysis, and `T_LIMIT` is not set in the mains.
- **Others:** L40S constraint valid (4 nodes); hash cache safe (one file per checkpoint, atomic write); load-time fix correct; E1's intersection-union logic and Holm correct, opposite directions read "not determined"; full-score lookup keys correct; item SHA-256 and 993 rows verified.

## Conduct

Read-only: no test suite, no jobs, no cluster writes, worktree unmodified. No goal contrast computed. From X2-D1's archive I read neutral-line probabilities on mention-matched failures only, with no success–failure comparison. That included the median p(can | You) (OLMo-Instruct 0.000, Llama-Instruct 0.035), so "no one has looked" no longer holds for that quantity. Scripts: `/private/tmp/claude-501/s/713173697456/scratchpad/T/review3/`.
