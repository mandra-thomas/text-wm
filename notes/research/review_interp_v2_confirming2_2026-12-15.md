# Third (short confirming) review of IV2, commit 5dad0d5 (branch research/interp-v2)

*Saved verbatim from the third independent reviewer's report (2026-12-15). Responses: section 16 of `interp_v2_design.md`.*

*Independent review, 2026-12-15. It checks the six findings (3 blocking, 3 major) of `review_interp_v2_confirming_2026-12-15.md` against the code and design at 5dad0d5. I made no change to any repository file. Nothing ran on a GPU or on ICE, and I read no ICE result.*

**Verdict: ready after fixes.** All six earlier findings are fixed in the code and the design. The fixes introduce no new blocking or major problem. The remaining fixes are all minor (listed below). They are cheap, and none needs another review, but the F2 string fix touches `analysis.py`, so it needs a re-hash before the freeze tag. When I reran the earlier reviewer's random-weight tiny model, it now produces no explanation verdict: every SB and LS test reads "not assessable" with a specific reason.

## Status of the six earlier findings

| # | Finding | Status | Evidence |
|---|---|---|---|
| 1 (blocking) | The sign-flip placebo carries the true direction | **Fixed** | `wf/research/iv2/stages.py:425-433`. Cluster differences are centred on their mean, then a balanced set of signs is randomly permuted. `tests/research/test_iv2.py:401` asserts a cosine below 0.1 with a planted direction of reliability above 0.9 (64 clusters, 512 dimensions). The same function serves the LS and SB placebo families (`stages.py:466`). |
| 2 (blocking) | F2, F10 and F5/F6 give verdicts with no effect or no working intervention | **Fixed** | F2 is gated on the goal's level-0 effect (`analysis.py:386-389`). F5 and F6 are gated on the action-roles steering reproducing at least 0.2 of the goal effect on the LS goal pairs (95% lower bound). This uses a new stage-2 row on the swapped prompt (`stages.py:844-846`, `analysis.py:445-488`). F10 is gated on both reference gaps at k1, on a push that works, and on state_pre's reliability (`analysis.py:564-575`). F8 to F11 are gated on the SB goal effect on failures (`analysis.py:585-592`). Rerun on the tiny model: all eleven tests read "not assessable", and every explanation reads open, descriptive or not mapped. |
| 3 (blocking) | Readings fire on significance without a minimum size | **Fixed** | In `read()` (`analysis.py:614-690`), equivalence is checked before significance. Directional readings need the 95% interval beyond ±0.25 nats for F2, F5, F6 and F9, beyond ±0.25 gap units for F10, and beyond ±0.15 separations for F11 (`beyond`, line 614). F11 must also beat a 20-refit label-permuted probe null (`stages.py:556-592`, `analysis.py:686`). The F2 verdict quotes the card's fraction of the goal effect (`analysis.py:953`). |
| 4 (major) | F10 tests routing, on a different population from F8, and maps "more" to open | **Fixed** (population only partly) | The primary push is now at hist_end along state_pre, on k8 pairs, over k1 reference gaps (`stages.py:476-486`, `stages.py:743-747`, `analysis.py:564`). The action-roles push and pooling over all k are secondaries. "More" now maps to "disfavoured" (`analysis.py:943-946`). F10 still pools all k8 pairs, whereas F8 uses only the k8 pairs the model does not register behaviourally. The earlier review explicitly allowed this choice. |
| 5 (major) | F3's nulls and site gate are on the wrong estimand | **Fixed** | `did()` (`analysis.py:421-436`) computes the random-direction and placebo shares and the full-site share with F3's own difference-in-differences ratio, and `removal_gate` uses them. |
| 6 (major) | No planted tests for the SB family or the mapping | **Fixed** | `test_iv2.py:410` checks that the random tiny model gives no explanation verdict. Lines 472, 485 and 495 add planted SB tests: failed inference with residual distortion; a dead push with belief distortion; and an F11 shift with an unbeaten null reading "small", plus F10 "as much" mapping to disfavoured. Planted LS tests cover a void F2 and void F5/F6. |

The minor notes from the earlier review are also handled. The F3 joint cosine rule is in place (`analysis.py:637-640` and `analysis.py:978`). `frozen.json` now hashes every IV2 module. The suite has 19 tests: 18 pass, and 1 is skipped because the real tokenizer is not available locally.

## New findings

None is blocking and none is major.

1. **(minor) The F2 fraction is appended even when F2 is gated, which turns the verdict vocabulary into free text.** On the tiny model the semantic-priming row reads "open (card reproduces 1.26 of the goal effect, 95% -9.20 to 1.26)". That fraction comes from a ratio whose denominator is a near-zero goal effect, so it means nothing. The verdict is also no longer one of the fixed strings, so any downstream check of the form `verdict == "open"` would fail; the test uses `startswith`.
   - **Fix:** in `analysis.py:952-957`, add the fraction only when F2 is not gated. Better still, put it in the row's basis or in a separate field and keep the verdict a fixed string.

2. **(minor) Some text still describes the old F10.** Section 12 (`interp_v2_design.md:593`) says "F10 is the use test, and only at the action". The mapping's basis string (`analysis.py:947`) says "the same state push at the action". Both should now say pre-action (hist_end).
   - **Fix:** edit both strings. Section 12 should also state the remaining interpretive limit. A single-token push at hist_end tests whether each readout depends on the hist_end state code. A readout can still read the state from the deciding-event tokens directly, so "less" means "the outcome does not follow the hist_end code as much as the state question does". It does not mean the outcome uses no state at all.

3. **(minor) F10 and F8 are still on different populations.** F8 reads only the behaviourally unregistered k8 pairs. F10 pools every k8 pair, and the failed-inference verdict combines the two.
   - **Fix:** report F10 restricted to F8's unregistered k8 pairs as a further secondary next to the primary. This needs no new forward pass, because the ctrl and ctrl_fca rows already exist for every k8 world.

4. **(minor) The F11 permutation null shares the uncentred structure that finding 1 fixed for the placebo.** Swapping labels within a world and condition is equivalent to sign-flipping each pair's difference without centring it, so each permuted probe keeps a random fraction of the real state direction. I simulated this on CPU (128 dimensions, 120 worlds × 4 conditions, the repository's `fit_probe` with shrinkage 0.5, 12 repetitions × 20 refits). The null behaves acceptably:
   - A pure non-state shift along a low-variance, task-line-like axis beat the null in 0% of runs.
   - A state shift of 0.3 within-class SD beat it in 100% of runs.
   - The null's 95th-percentile threshold rose with the true shift, from 0.05 to 0.18 at 1 SD. So the null errs conservative: it does not produce false "moves" readings.
   - With only 20 refits, the 95th percentile is interpolated between the two largest values, which makes the threshold noisy.
   - **Fix (optional):** use 100 or more refits, which is cheap because each is a dual n-by-n solve, and state in the probe table that the null is conservative.

5. **(minor) The F5 "content-specific" reading has a relative margin only.** It allows a yes-shift part Y up to half the content part L. With L of 2 nats, a significant Y of 0.9 nats reads "content-specific". This matches design 7.3, so it is not a defect, but the report should print Y next to the reading.

6. **(minor) Some new reading paths have no planted test.** Nothing tests F10 "more" mapping to disfavoured, an F11 estimate whose interval straddles the 0.15 margin, F2 "reproduce" (which needs the ratio interval inside 0.8 to 1.25), or F3's difference-in-differences nulls voiding F3.
   - **Fix:** add one planted case each. They are cheap and would catch a regression later.

## What I checked and found correct

- **SB ordering.** `estimate_set` still takes its site roles only from `SITE_ROLES`, so loading hist_end vectors for SB does not add hist_end to the edit site. hist_end is captured at ℓ\* (`stages.py:252`), and every SB prompt defines its span (`stimuli.py:198`).
- **Push signs.** state_pre is oriented success minus failure, and `pre_push` with the sign opposite to the truth pushes the failure member toward open. The O and FCA prompts share the hist_end residual because their prefixes are identical.
- **Plumbing and F10 arithmetic.** The `state_pre` and `f11_null` summary keys match what the analysis reads. In the F10 bootstrap, the k8 shifts and k1 gaps are resampled over the same world clusters. An empty push correctly fails the working-push gate rather than reading "more".
- **Cost and smoke.** The cost table and the smoke row count were updated: LS 557 rows, SB 36, central 2.9 GPU-h with an upper bound of 4.3.
- **Predictions.** Predictions 12 and 13 match the new F10 and F11.

## What I ran

- `python3 -m wf.research.iv2.frozen --check` at 5dad0d5 exits 0. All hashes match: the predictions, all six IV2 modules, and the three stimulus files.
- `tests/research/test_iv2.py` with the provided venv (torch 2.2.2, transformers 4.51.3), from a scratch directory: 18 passed and 1 skipped (the real-tokenizer test), in 42 seconds. The file holds 19 test functions, matching the commit message.
- A scratch pytest file that reuses the suite's end-to-end fixture (random 4-layer Qwen3). It printed every reading, every explanation verdict, the state_pre summary, the F11 null summary and the size of the `flip:state_pre` edit. Every test was "not assessable" with a specific reason, and every explanation was open, descriptive or not mapped. state_pre's reliability is NaN with 2 training worlds, which the F10 gate correctly treats as failing.
- A CPU simulation of the F11 label-permuted null (`/private/tmp/claude-501/s/713173697456/scratchpad/iv2/sim_f11.py`, 26 seconds); results are in finding 4.

No repository file was modified (`git status` is clean).
