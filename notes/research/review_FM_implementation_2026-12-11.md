<!-- Independent implementation review of FM at commit bd61103, verbatim. Response: FM_design.md section 13.3. -->

# FM implementation review (commit bd61103)

**Verdict: do not freeze yet.** There are two BLOCKING findings. The first stops the unattended chain at the smoke with certainty; the second stops it with substantial probability. Neither produces wrong numbers. I found no bug that would corrupt a score or a primary reading.

How I tested: the 28 tests pass in a scratch copy. I also rendered all 662 real X2 items, ran the real Qwen3-8B and OLMo-2 tokenizers at the pinned revisions (transformers 5.27, not ICE's 5.23), built 11 blocked twins on the engine, and ran synthetic stage-1 and stage-2 analyses. Nothing was run on a GPU or on ICE, and the gated Llama and Mistral tokenizers were not tested.

## BLOCKING

**1. Qwen's Q1 cell always fails the tokenization gate, so the smoke fails and nothing runs.** `score.py:163-172`, via `template_checks` (`score.py:87-105`).
- Q1 renders with `enable_thinking=True`, so its prompt ends at a bare `<|im_start|>assistant\n`.
- Qwen's template always writes the empty think block into the final assistant message. `template_reply` therefore returns `['<think>', '\n\n', '</think>', '\n\n', 'Yes']`, not `['Yes']`.
- Reproduced with the real tokenizer: Q1 gives 60 problems on 10 items × 3 lines × 2 words. S1, S4, F2 and F3 give 0 for both Qwen and OLMo.
- Consequence: Qwen's stage-1 invocation raises SystemExit before scoring anything, its S1–S4 units are missing, the gate exits 1, and every dependent job is held.
- The dry run (`fm_token_check.py`) calls the same function and would have caught this. Section 13 of the design records no run of it.
- **Fix:** for `not fmt.think` cells, strip exactly that four-token think block from the template's reply before comparing. Accept only `think block + [Yes]` (or `[No]`), so the check is not simply skipped. Add a test, and run the dry run on ICE under `serve2` before tagging.

**2. The gate's time projection leaves almost no margin, so it can fail on healthy hardware.** `gate.py:72-94`, `design.py:98-102`.
- With the 120 s load floor and 993 items, the highest seconds-per-unit that passes is 0.0671 for `main1`, 0.0648 for `expand` and about 0.064 for `main2` ((29.75 min − 240 s) / 23,832 units).
- X2's full runs measured 0.0563 (Llama) to 0.0590 (Qwen) seconds per forward pass. FM adds a redundant `_encode` per chat record (`score.py:193`) or extra tokenizer calls per plain record. I estimate 3–5 ms.
- The smoke spreads first-forward warm-up over only 360–405 units per model, in two processes. In X2's and X2N's smokes, the first model in a job took about 0.5 to 7 s longer than expected (X2 tx Qwen 14.2 s against about 7; X2N Qwen 13.5 against 9.6). On Qwen that adds roughly 0.001 to 0.017 s per unit.
- My estimate for `expand` is 58–60 min against the 59.5 allowed; for `main1`, 32–36 against 34.0. Either one over fails the whole gate. This is a projection, not a measurement.
- **Fix, all of:**
  - run one untimed forward pass before `t0`, counted in `load_and_checks_s`;
  - drop the redundant `_encode` (see 10);
  - lower `LOAD_S_DEFAULT` to 60 (X2's measured range is 10–59 s);
  - raise the limits, e.g. main1 45, main2 37, expand 80, smoke 15 = 177 min = 2.95 GPU-h, still under the 3 h cap.

## SHOULD-FIX

**3. A failed job leaves its dependents queued forever.** `fm_submit.sh:16-27`. After a failed smoke, five jobs sit as DependencyNeverSatisfied (unless ICE sets `kill_invalid_depend`) and use the shared 50-job queue limit. **Fix:** add `--kill-on-invalid-dep=yes` to every dependent sbatch.

**4. If either main job exits non-zero, no analysis, report or STOPPED note is written.** `fm_submit.sh:22,26` with `fm_cpu.sbatch:31-52`.
- `analyse1` is `afterok` on both main jobs, so `STOPPED_incomplete.md` can never be written in the case it exists for. One model failing in `main2` also loses all reporting on Qwen and OLMo, the only models expected in the claim set.
- **Fix:** make `analyse1` `afterany:M1:M2`, since its completeness check already guards the decision. On incompleteness, write STOPPED, write a descriptive report labelled incomplete, cancel the expansion jobs and exit 1. `analyse()` already excludes incomplete cells.

**5. The freeze guard and the scorer disagree about notes-only commits.** `fm_gpu.sbatch:42-45` allows a descendant that changes only `notes/`, but `x1._run_meta` (`x1.py:485`) refuses to resume when `commit` differs, and both stages share `runs/<model>`. A deviation-log commit pulled into the ICE checkout between stages would kill `expand` or a retry. **Fix:** record the tag commit as `commit` (put HEAD in another field), or require HEAD to equal the tag and document that.

**6. The expansion cancel fails silently.** `fm_cpu.sbatch:62-64`. If `chain.json` is absent (submission died part-way), the `python` inside the `for` list fails without tripping `set -e`. `expand` then exits 0 with no work, and `analyse2` runs and writes a misleading STOPPED note over a legitimate "no expansion" outcome. **Fix:** have `pace/fm_cpu.sbatch` stage 2 check `expand.json` first and exit 0 quietly if `expand` is not true. Also write `chain.json` after each sbatch.

**7. Attribution does not check that the two stages' claim sets match, or the interaction's sign.** `analysis.py:430-456`. With equal claim sets the sign is forced algebraically for a "raises" or "lowers" screening reading. It is not forced if a model drops out at stage 2, or for a "model-dependent" screening reading, where the pooled sign can be near zero. **Fix:** record both claim sets, return "not determined (claim set changed)" if they differ, require the interaction to have the opposite sign to the screening contrast, and report per-model values for "model-dependent".

**8. The identity tolerance (0.05 nats) is below one bfloat16 step.** `gate.py:30`. X2's stored yes/no scores sit on a 0.125-nat grid (0.0625 for OLMo), so the gate demands exact equality. X2's smoke and full run agree exactly on 240 records per model, but both ran on the same host, so cross-host equality is untested. **Fix:** decide deliberately: either keep exact equality and say so, or allow one step (0.125). Also require `n_compared` to equal the expected 30, not just be above 0.

**9. Nothing enforces or records the tokenizer dry run.** It is the only pre-GPU check of Llama's and Mistral's plain-cell `" Yes"`/`" No"` tokens. `statistics.mean(lens)` also crashes instead of reporting if every plain prompt fails. **Fix:** commit its JSON to section 13 before tagging.

## MINOR

10. `score.py:193`: `_encode` is called a second time per chat record just to count tokens. Count once per item, or drop it.
11. `score.py:28` and `gate.py:55` accept an A40, but the sbatch is L40S-only and mixed types would be refused at resume. Remove A40.
12. `_strip` (`analysis.py:409`) returns numpy NaN without converting it to null. Check finiteness after `.item()`.
13. `x1._read_jsonl` rewrites a file that has a malformed line, and the identity check points it at X2's own scores. Use a read-only reader there.
14. `fm_cpu.sbatch` has no freeze guard. At least record the tag and a clean-tree flag in the metrics.
15. `_run_meta` overwrites stage 1's `cells`, `stage` and host with stage 2's. Scores are unaffected.
16. A re-tag after a failed smoke will be refused until `smoke/` is cleared. Document that.
17. A stale `STOPPED_incomplete.md` survives a successful retry. Delete it on success.
18. CPU jobs pass no `-q`. Confirm with `sbatch --test-only`.

## Test gaps

- No test of `template_checks`, which would have caught finding 1.
- No in-repo test of X2 byte-identity on real items, although `render.py:24` and design 3.4 say one exists. My run passed, so this is a coverage gap, not a defect.
- No CLI test of `gate.py` (a slow rate, a wrong commit, missing units).
- No test of scorer resume, or of stage 2 after stage 1 in one directory.
- No report render with an empty claim set (I ran it; it works).

## Verified correct

- S1 prompts equal X2's `yn_*` messages for all 662 items and 3 lines, and the information check passes in every cell.
- `neutral` maps to `yn_absent`; messages and template settings match X2's. Both use torch 2.14.1 and transformers 5.23.0.
- Plain cells: `" Yes"`/`" No"` are one token in context for Qwen (7414/2308) and OLMo (7566/2360); document start is 151643 and 100257.
- `template_kwargs` is reset per cell, work is ordered by cell, and `score_one_token_pair` does not cache, so Q1 cannot leak.
- Resume keys, hash and format checks, and the smoke/runs separation.
- Contrast scaling (2/K), aliases, shared bootstrap draws, Holm, label branches, empty claim sets and missing blocked twins at both stages.
- Blocked twins: 11 of 11 sampled built cleanly, with the expected history in the one I printed. The full 331-pair build had not finished.
- `VAR=... sbatch --export=ALL` with colon-separated models is safe from comma cutting; gate-absent and gate-failed paths do no work; `scancel` runs while `expand` is still held.
- Smoke wall time: about 6–8 min expected against 15.

