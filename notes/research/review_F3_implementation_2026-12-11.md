# Independent implementation review of F3 (2026-12-11), verbatim

Reviewer: a fresh agent given the design note and code paths only, at commit ee10171, before the freeze and before any F3
score. The text below is the reviewer's, unedited. Responses: `F3_belief_design.md` section 12.

---

# F3 implementation review (commit ee10171)

**What I ran.**
- The test file: 22 passed in 128 s.
- Prompt checks on all 1,316 F3 items for both models.
- The sbatch guards, run in a scratch clone with a scratch-only tag and stubbed cluster paths.
- The chain in mock mode: smoke, gate, the two chat-arm mains, and analysis at 2,000 draws. The plain arm's main was left out on purpose, as the incomplete case. The mock scores were overwritten with X2's stored success scores and planted belief scores.
- Planted-effect simulations on X2's real items.
- A mutation test of the suite.

**What I could not check.** No real tokenizer, model, GPU or Slurm configuration was available. The worktree is unchanged (clean, no F3 tag). All scratch files are in `/private/tmp/claude-501/s/713173697456/scratchpad/f3_implreview/`.

## BLOCKING

**1. The cost gate uses the wrong wall time, and the corrected gate will be tight.**
`wf/research/f3/gate.py:21` sets `MAIN_WALL_H = 85 / 60` ("-t 1:25:00"). The design note (section 8) and `F3_submit_chain.sh:17` both use 68 minutes.

- *Evidence.* I rewrote the smoke timings to project 75 minutes per arm and ran the gate. It returned `"pass": true, "problems": []`. Every main would then be killed at 68 minutes, with 0.27 GPU-h left under the cap to finish three arms.
- *The margin after correction.* The 53.5-minute scoring estimate uses X2's average rate. F3's prompts are longer than X2's average, because twins and mention-matched failures have longer histories: unit-weighted mean characters are 1.077 times X2's in TextWorld and 1.029 times in ALFWorld. Scaling by that gives about 56 to 59 minutes for Qwen and 53 to 55 for OLMo, plus about 2 for loading and checks. The 59 assumes 10 ms of per-record overhead. Qwen therefore lands near 58 to 61 minutes against a corrected threshold of 61.2 (90% of 68), so the gate could stop the chain on cost alone.
- *Fix.* Take the wall time from one place (an argument the chain also passes to `sbatch -t`) and test it. Then rebalance: the smoke should need about 8 minutes, so `-t 0:15` plus three mains at `-t 1:14` is 3.95 GPU-h, with a threshold of 66.6 minutes. That leaves almost no retry allowance, so section 9 needs rewording.

**2. E2's cross-fitting lets the generic yes-shift back in, and a rational model can read "residual remains".**
`analysis.py:365-374`. Each half subtracts one wording's belief shift divided by that wording's own gap. A single wording's shift still contains the line-dependent yes-shift, with opposite sign in the two halves. The two terms cancel only if both wordings have the same gap. The design says averaging removes this shift, but for E2 it does not.

- *Evidence.* I planted a fully rational model on X2's real items, with the reversed wording's scale at half the positive wording's and a yes-shift on the aligned line. E1 correctly stayed "belief-consistent" throughout. E2, with 300 draws, unadjusted labels and one seed:

| Item set | Yes-shift (nats) | Reversed/positive scale | E2 (95% interval) | Label |
|---|---|---|---|---|
| TextWorld | 0 | 0.5 | 0.001 (−0.016 to 0.015) | no residual |
| TextWorld | 1 | 0.5 | 0.083 (0.067 to 0.099) | no residual |
| TextWorld | 2 | 0.5 | 0.184 (0.163 to 0.203) | **residual remains (false)** |
| TextWorld | 2 | 0.7 | 0.066 (0.052 to 0.079) | no residual |
| TextWorld | 2 | 1.0 | 0.003 (−0.009 to 0.014) | no residual |
| ALFWorld | 2 | 0.5 | 0.207 (0.186 to 0.229) | **residual remains (false)** |

  The planted belief gap was about 10 nats, so 2 nats is not extreme. How large the real yes-shift and the real scale difference will be is unknown before data.
- *Why tests miss it.* `synth_rows` gives both wordings the same scale, and `test_generic_yes_shift_removed` never checks E2.
- *Fix.* Divide both halves by one common gap (the mean of the two wordings' gaps). In the same simulation, averaged over three seeds, this cut the bias from 0.176 to 0.024. Add three safeguards: make E2 "not readable" unless both per-wording belief gaps have 95% lower bounds above 0 (currently unchecked); report `R_halves` and the naive E2, and qualify E2 when its label disagrees with the naive one; add this planted world as a test and update section 5.3.

## SHOULD-FIX

**3. The X2 reproduction check can be skipped or pass on partial data, and it can modify X2's files.**
`analysis.py:561-583, 614-624`. Section 9 requires reproduction on every item and line, otherwise "not assessable (implementation)".
- With X2's score file removed, an OLMo cell came back `assessable` with `{'available': False}`.
- With a truncated file, 265 of 1,986 records matched and the check passed.
- The truncated file was also rewritten on disk, because `x1._read_jsonl` repairs files in place. That could alter X2's frozen results.
- *Fix.* For chat arms, require the file and an exact match count (items × 3 lines), and use a read-only loader.

**4. If the gate job itself fails, no report is produced.**
`F3_submit_chain.sh:17`. Mains use `afterok` on the gate. If the gate job crashes or times out, the mains can never start. Unless the cluster cancels such jobs, the analysis (`afterany` on the mains) waits forever. I could not check ICE's setting.
- *Fix.* Add `--kill-on-invalid-dep=yes` to the mains, or use `afterany`, since each main already checks `gate.json`.

**5. One degenerate cell crashes the whole analysis.**
`analysis.py:343`. A gap of exactly zero raises `ZeroDivisionError`; this happened in my first mock run and again in a small reproduction. It is unlikely with real scores, but files are written only at the end, so every cell's result is lost.
- *Fix.* Return NaN when a gap is zero, wrap each cell in try/except with a status of "analysis error", and write each cell as it finishes.

**6. The analysis does not verify which run or code it is reading.**
- `F3_cpu.sbatch` has no freeze guard. With a dirty tree, and again with committed changes to `analysis.py` after the tag, it went past the point where the GPU script refuses.
- `analysis.py` never reads `run_meta.json`, so commit, revision, GPU, `synthetic` and `limit` go unchecked.
- *Fix.* Copy the GPU script's guards, and make each cell require matching metadata.

**7. The tests miss most deliberate breakages.**
I broke the code 12 ways and ran the suite without the four real-item and resume tests. One was caught (belief shift on the wrong gap). Missed:
- E2 not cross-fitted; E2 using a different gap
- game rule ignoring in/open/hands; dropped-probe rule removed
- gap-above-zero check removed; Holm removed; "below belief" unreachable
- analysis ignoring the gate; reproduction always passing; cost gate disabled
- plain-arm Yes and No swapped

The last matters most: the plain scoring path has no test at all. Section 10's claim that tests "plant every reading branch" is also too strong, since E2 "below belief" and "not readable" are never planted.
- *Fix.* Add tests for these, including a fake tokenizer and model for the plain path.

**8. The literal-rule bracket is wrong when the success readout is less extreme than the beliefs.**
Section 5.2 covers only κ > 1. X2's stored scores already show OLMo's success gap is 0.44 nats in TextWorld and 0.53 in ALFWorld (Qwen: 21.1 and 7.7). With OLMo's TextWorld shift of 0.30 nats, a perfectly rational model with a 2-nat belief gap gives a literal E1 of about −3.5, "less than belief implies". A belief-consistent OLMo result would probably always be tagged "calibration-dependent".
- *Fix.* State both directions in section 5.2, and say before the freeze how this qualifier is read for OLMo.

**9. The report omits things the design promises.** (`report.py`, from reading the code and the generated report)
- Not-assessable cells appear in the numbers tables with no marker.
- `share_beyond_belief` ("most", "part") is computed but never printed.
- The positive-wording-only reading for competence failures is not labelled as such.
- Provenance is said to hold the freeze tag but does not.
- Rows for incomplete cells in the gates table have one cell too many.

## MINOR

10. **Retries can be refused.** `_run_meta` rejects a different commit. A retry from a notes-only descendant fails, and after any re-tag the old `smoke/` folder blocks the new smoke. Document this, or put the tag commit in the path.
11. **Plain answer ids.** The note says ids 7414 and 2308 are "checked", but `score.py:58-64` checks only that each is one token. A fake tokenizer giving the same id for both was accepted. Assert the values.
12. **Location-probe claim.** Section 3 says the probe never names the task's target "(test)". In ALFWorld, H's type appears in both task lines for 194 of 654 items; the test uses synthetic items only. The weaker claim (nothing from the part that varies) still holds.
13. **Environment leak.** `--export=ALL` passes a leftover `F3_LIMIT` to the mains, which then skip the gate and run as smokes (confirmed). Add `unset F3_LIMIT F3_GATE F3_MODE F3_ARMS` to the chain script.
14. **Mislabelled field.** `yn_mass_min_by_probe` (`gate.py:55-59`) holds medians.
15. **Duplicates.** One identical duplicate record excludes a whole cell.
16. **Spearman ties.** `_spearman` breaks ties by index in both variables, which can bias it upward slightly; X2's shifts have up to 219 ties in 331. Use average ranks.
17. **Holm family.** It includes "no shift to explain" and "not readable" cells. This is conservative; say so in section 6.
18. **One arm stops all.** Low answer mass in `qwen_plain` alone would stop all three arms. Confirm that is intended.

## Checked and correct

- **Prompts.** The positive success prompt equals X2's on every item, line and model. Only the final question changes.
- **Counts and hashes.** 22,296 and 24,252 units; 143 put-form pairs; the probe SHA matches the frozen file.
- **Plain format.** `plain_text` matches the qwen-audit function.
- **Formulas.** E1, gaps, game rule, near-certain rule, readings, margins and competence thresholds match the note.
- **Guards.** Absent, failing, wrong-arm or stale gate: exit 0 with no work. Dirty tree, off-tag smoke or changed code: exit 2. Notes-only descendants accepted. The `gate.json` keys and types match what the mains check.
- **X2 paths and resume.** The paths match X2's layout, all 1,986 and 1,962 stored records match per model, and partial lines resume correctly.
- **Export.** No comma-splitting problem.
- **Analysis time.** Under 2 minutes locally for four cells, against a 45-minute limit.

One point for the methods reviewer: in X2's stored scores the success shift is already 1.31 (Qwen) and 1.55 (OLMo) gap units in ALFWorld. To avoid "beyond belief", beliefs would have to shift by roughly a whole twin-failure gap or more.

## Verdict

**Not ready to freeze.** Findings 1 and 2 must be fixed first: the first lets the chain overrun its budget, and the second can produce a false confirmatory label. Findings 3 to 9 should also go in before the tag, because changing them later needs a deviation entry. The prompts, scoring path, resume logic and job guards are otherwise sound as far as I could test without a GPU or real tokenizers.
