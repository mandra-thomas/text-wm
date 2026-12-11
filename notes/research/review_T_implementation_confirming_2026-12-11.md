# Study T: confirming implementation check

(Saved verbatim from the same independent implementation reviewer, 2026-12-11.)

You asked about `60864e8`, but the branch moved while I checked. **This verdict applies to `1ade1d8`.** Read-only; I killed nothing, started no build, and did not write to `twcache` or `T/build`.

## Verdict

**Ready after one fix (N1, one line).** All of B1–B3 and S1–S6 are fixed. At `60864e8` two things would have stopped you: B3 was listed as "Fixed" but `fetch.py` was unchanged, and the smoke gate would probably have refused every main job. You have since fixed both, except for N1.

## Findings

**N1. BLOCKING (one line): the smoke gate charges the OLMo-2-7B base's load time to every unit.**
- **Where:** `scripts/research/T_smoke_gate.py:100-101`. `unit_name(ck, None, "aformat")` returns `"a2-base"` for any checkpoint (for `tulu-sft` the set is `{"a2-base", "tulu-sft"}`), so every unit inherits a2-base's load time.
- **Why it matters:** that load is slow. Past logs show 2.4–4.9 min for the weights on a cold node (7 of 8 first loads; about 4 s once cached). It comes first in the smoke, so it is usually cold.
- **Effect**, from running the real gate script on synthetic smoke files. I used X2-D1's and C's rates, assumed a 300 s base load, and took 2.1x slower for an A40. Values are projected primary hours against the 85% limit:

| Case | olmo7b (limit 1.91) | tulu (limit 1.91) | small (limit 1.27) |
|---|---|---|---|
| L40S, as coded | 1.15 | 1.17 | **1.46, refused** |
| L40S, fixed | 0.92 | 0.85 | 1.14 |
| A40, as coded | 1.87 | 1.89 | **1.99, refused** |
| A40, fixed | 1.64 | 1.57 | **1.68, refused** |

- As coded, the `small` job (all of 1B and A2) is refused even on an L40S, and on an A40 both primary families pass by only 0.02–0.04 h.
- **Fix:** replace the set with
  `{unit_name(ck, adapter, fmt)} | ({ck, "a2-base"} if ck == K.A2_BACKBONE else {ck})`
- My earlier advice (the longest load seen, plus 120 s per unit) made this worse.

**N2. SHOULD-FIX (your decision): A40s.**
- In C's logs an A40 took 0.090 s per sequence against 0.041 on an L40S, about 2.2x, though on different item subsets.
- If the **smoke** lands on an A40, `small` is refused even with N1 fixed. If a **main** job does, most chat units are lost.
- A mix inside one lineage also adds GPU noise to the stage changes; the report already flags this.
- Pinning `--constraint=gpu-l40s` avoids all three, at the cost of a longer queue (4 nodes instead of 6).

**N3. MINOR: cue control.** On the built file, "more inventory steps" separates successes from failures perfectly (AUC 1.000). It is new in your cue table. "Fewer moves" is 0.789 and "fewer characters" 0.714. This follows from the 3-against-2 design, so it is a methodological point; section 4.2 should state it.

**N4. MINOR: cap.** Wall times now sum to exactly 7.0 GPU-h. The gate allows this, but leaves no room for a resubmission, so the "one resubmission" rule needs a coordinator release.

**N5. MINOR: re-freeze.** If you re-tag after any smoke has run, delete `T_ROOT/smoke` first. `_meta` refuses to resume under a different tag commit.

## Earlier findings

- **B1:** fixed. The A format builds all 981 ALFWorld items.
- **B2:** fixed. All 9 A2 tests and the chat families are scored in a full-layout run.
- **B3:** fixed in `1ade1d8`. In your running check job 7689125, the downloaded `olmo1b-dpo` now passes the tokenizer fetch and build. **That job had not finished when I looked; wait for `check rc=0` before tagging.**
- **S1:** fixed; the ALFWorld values match mine.
- **S2:** fixed apart from N1. The new per-unit gate and primary-only stop rule are sound, and much safer unattended.
- **S3, S5, S6:** fixed by reading.
- **S4:** fixed. File committed, SHA-256 set.

## New paths checked

- **Built pairs** (the ICE file, SHA-256 `7ebffd13…`): 331 of 331, all five items per pair, and no pair whose delayed items, twin and mention-matched failure disagree on task lines, action, objects, game or mention status. History normalization and item hashes pass. `tx_build` passes on all 662 with the OLMo-2-7B base and Tülu SFT tokenizers, decision index 1 throughout.
- **`dmfail` as a failure:** correct in the transcript (name-token check applied), chat and analysis. Chat tokenization was checked on 40 stand-in items for each of OLMo-2-7B SFT and Tülu SFT.
- **`format_items`:** 1,655 and 981 transcript items, 1,324 chat, 981 A format. Scorer, gate and analysis agree.
- **Resume key:** correct. HEAD is recorded but not compared.
- **Chain:** dependencies and unit strings are right, `T_gpu.sbatch` parses, and a failed gate still lets the analysis run.
- **Analysis:** ran end to end on synthetic scores. I could not time it reliably (laptop load was over 300). A rough CPU estimate is 1.7 h for B = 4000, so 4 h should hold; raising it costs no GPU time.
- **Tests:** 15 passed, but the branch changed during that run and it predates `test_smoke_gate_per_unit`. **Rerun the suite at the commit you tag.** That test uses one load time everywhere, so it cannot catch N1.
