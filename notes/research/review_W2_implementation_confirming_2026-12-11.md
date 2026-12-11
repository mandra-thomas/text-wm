# W2 confirming implementation review (research/W2-format-acq, c07343e)

**Verdict: I would freeze it after one small code fix (B1).** The control's loss carries no outcome target. I sent this same review to agent ac3d4a067c815bdee by SendMessage; this copy corrects one sentence about the loss check.

I reviewed a2ceb38, then d7b95b3 and c07343e (whose only code change is report wording). Tests and runs used the dev copy, the working tree just before d7b95b3, and `git archive` of the head.

## BUG (fix before the freeze)

**B1. A slow 7B load can fail the smoke gate, which is never retried.** `W2_smoke_readout.py:75-77`.
- `load_s` is the maximum over all smoke runs, including `F7`, and is charged to every 1B run. A2's 7B P and R runs spent 270 to 348 s from process start to writing `run_meta.json`.
- The gate needs 8 runs per 2.475 h, so it fails above 0.309 h per 1B run. My H100 estimate is 0.23 to 0.26 h with a 70 s load, but 0.28 to 0.31 h with 250 s. No H100 rate has been measured.
- Fix: exclude `F7` from the 1B `load_s`, and use `F7`'s own for the anchor.

## SHOULD-FIX

- **S1. Six seeds are unlikely even after B1.** At 0.24 h, 10 runs fit per job: N and X get six seeds, Y and F get four, where section 6.4 says power is poor. All 24 need 0.206 h or less. Raising both screening limits to 3.25 h allows 0.244 h. Limits then sum to 12.25 h, which needs a matching ledger reservation.
- **S2. Micro-batch size now changes F's loss.** `opening_loss` (`run.py:207-218`) averages within a micro-batch, so section 9 ("not the computed loss") and section 8's smaller-micro-batch retry are wrong for F. State that training micro-batches are never changed.
- **S3. The space in `--export=ALL,JOB=anchor,GATES="data smoke"` is untested.** Use the brief's form: variables before the command, then `--export=ALL`.
- **S4. The anchor's `nothing_rate` is recorded but never reported.** `anchor_7b` does not read it, so an "always You" 7B control would look valid. Print it.

## The four questions on the control

**1. `opening_loss` is correct and contains no outcome target.**
- It uses only the first-token logits, their count and fixed shares, so its value is identical whichever way replies opened.
- On a tiny OLMo-2 it matches a manual calculation (5784.908 for both). With `openings=None` it equals `wmscore.obs_nll` exactly. Scoring one sequence at a time gives 5784.914, which is expected because the loss averages within each micro-batch.
- It is numerically safe: float32 log-softmax and logsumexp, with gradients bounded by n times the share. My test started at p("Nothing") about 1e-5, with finite losses.
- Per-micro-batch averaging leaks nothing: true failure rates vary across micro-batches (0.06 to 0.28), but the target is one constant.
- Few replies are not a practical problem: across seed 1's 876 micro-batches the count runs from 41 to 171, median 134.
- One indirect path remains, through shared weights: later wording is trained only where the action worked. Section 4.1 already discloses it. Say "no outcome target", not "no outcome signal".

**2. The content mask is exact.** With the real tokenizer, all 11,945 distinct observations in the P pool (21,790 trajectories) either cut at the end of "you see" or keep the whole text when it is absent. Every failure opens "Nothing" and no success does. `W2_check`'s own test would miss a short overshoot, which is harmless given this.

**3. Normalizer and inputs are fine.** `w_step` counts wording tokens, so failures affect it only as one scale per whole step. Seed 1's input ids, 174-step plan and opening shares equal the natural arm's.

**4. Inclusion and leak check work.** Every `run_arm`, including 7B, writes `nothing_rate` to `DONE.json`. The base does not, and nothing reads it there.

## First-round findings

B1, B2, B4, B5, B6 and B7 are fixed. B3 is fixed in design, subject to the new B1. S1 to S9 are resolved, except that S6's fix introduced the new B1.

## What I ran

- **End to end on CPU** (tiny random OLMo-2, real data, the real `run.py`): base, kill and resume with identical losses, reload, F, X, Y and 3-step `F7`, then the readout, which returned 0.
- **`W2_analysis.py`** on synthetic scores in the real layout, with unequal step counts and missing or unfinished runs: returned 0, all 11 checkpoint labels kept, no key collisions.
- **`anchor_7b`** on A2's real files: gives 6.66 (P seed 1) and 0.03 (backbone).
- **Unit tests:** 14 pass.

Not tested: H100 rates and memory, and any Slurm submission.

## MINOR

- `ARM_NAMES` still says "outcome-blind loss".
- Rerunning `chain` after a partial submission resubmits stage 0.
- H100 and H200 nodes are nearly full, and two pending B-7B jobs are ahead in the queue.
