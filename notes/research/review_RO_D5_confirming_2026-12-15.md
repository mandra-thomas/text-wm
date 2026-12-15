# Confirming review of RO-D5 (commit 1ae4977, diff against 44a40b2), 2026-12-15

*Saved verbatim from one fresh independent confirming review (read-only agent). Fixes to its new issues are logged in
`RO_deviations.md` (RO-D5, "after the confirming review").*

**What I checked:** `tests/test_ro.py` gives 25 passed and 1 skipped (the slow test, not run), in 100 s. I ran the preflight in a scratch clone against a fake passed gate and certificate, using the intended sequence: smoke at commit 1ae4977, then a commit under notes/ only, then a `design-frozen` tag. It returned "preflight ok". I compared the D1 parser (from 44a40b2) with the D5 parser on all 212 real smoke generations. I also checked how often the greedy-argmax check would apply, using the smoke's teacher-forced replies at critical steps, and drew an n=60 certification sheet from the smoke pool.

## Per finding

- **B1: fixed.** The preflight requires all of these: a `design-frozen` tag, a clean tree, a passed gate that records a single commit, that commit as an ancestor of HEAD, changes since then only under notes/, and a passed `cert/cert.json`. `RO_local.sh main` and `RO_submit.sh smoke_gate()` both enforce it. It does not wrongly refuse the intended workflow, and the D1 gate cannot open a main run because it records no commit. A small loophole remains (new issue 3).
- **M1: fixed.** The label-loss identity is computed correctly. The labels mask the prompt with −100, Hugging Face's mean loss is multiplied by the candidate length, and the result is compared with the production score within 1e-3 nats. The greedy-argmax check can no longer pass vacuously: it fails if it checks nothing. In the smoke outputs, 6 of the first 8 critical steps begin with a candidate for Qwen, Llama and OLMo, and 4 of 8 for Mistral. I saw no tokenizer merge such as ".\n" after a candidate's final period that would fail the check spuriously: every candidate-initial reply was followed by EOS, a space, or (Mistral, which has no merged ".\n" token) a separate newline.
- **M2: partly fixed.** The instructions, the extra_text field and the strata are all in place, but one rule contradicts the parser (new issue 1).
- **M3: fixed.** Only 5 of the 212 smoke generations change kind or usability under D5:
  - Mistral "…The observation text would be:" (pick-up becomes "other");
  - two OLMo pick-ups followed by a two-object carry line (pick-up becomes "other");
  - two identical Mistral views ending "(You moved one cell forward, but there is a wall…)", which become unusable only because of "but".

  No Qwen or Llama reply changes, so the rule does not wipe out common legitimate replies. extra_text and hedged are stored, and the sensitivity reading and the events-by-form count are correct.
- **m1, m2, m3, m4, m5, m6: fixed** (documented; the "-2 steps left" form is now unread; a two-object carry line is treated consistently; torch is asserted; the loop continues past a time-guard exit). §8.4's power table and §9.1's batched self-check text are still stale; the deviation note covers both.
- **m7: partly fixed.** See new issue 2.
- **m8: no change needed.**

## New issues

1. **MAJOR. Rule for extra_text on hedged replies.** The parser returns hedged replies as `kind="other"` but leaves `extra_text=True` (`parse_babyai.py:157-159`, early return). The instructions say extra_text is "always false for views and 'other'" (`certify.py`, INSTRUCTIONS). The sheet draws the hedged stratum on purpose. On the smoke pool, the n=60 sheet contains 3 such replies. A labeller who follows the instructions disagrees on all 3, which puts the extra_text field at 57/60 = 0.95, exactly the threshold, so one more disagreement fails certification. **Fix:** in the hedged branch set `"extra_text": False`, or change the instruction to "true whenever text follows the first sentence, including hedged replies". Add a test.
2. **MINOR. Smoke cost per score now overstated** (`smoke.py:~105`). `sec_per_score` is computed after the greedy-argmax block, so it includes 8 single-prompt generations and the argmax forward passes. Since `cost.py` multiplies this value, scoring cost comes out at very roughly twice its true value (conservative, but larger than the m7 error it replaced). **Fix:** record the elapsed time before the argmax block.
3. **MINOR. Preflight loopholes** (`preflight.py:46`). Rename detection lets a code file moved into notes/ appear as notes-only; I reproduced this with `git mv wf/research/ro/lm.py notes/`, which passes. The preflight also does not refuse a gate with `synthetic: true` (a mock smoke) or a gate that does not cover the plan's models. **Fix:** use `git diff --no-renames --name-only`, refuse if any `per_model[*].synthetic` is true, and require the plan's models to be a subset of `gate["models"]`.
4. **MINOR. Parser and instructions differ on edge cases.** A carry line after a pick-up must match the picked object exactly, so "You now hold the red ball in your hand." and "You carry the red ball with you." become "other", while a labeller would call them agreeing. `_HEDGE` also has "or not" and "unclear", and `_PICK` accepts a comma continuation; none of these is in the instructions. None of them occurs in the smoke. **Fix:** strip "in your hand(s)" and "with you" before the comparison, and list the extra words and the comma form in the instructions.

## Verdict

Yes, ready for a smoke at a new deviation tag once issue 1 is fixed (a two-line change plus a test). Issues 2 to 4 can be fixed in the same commit and do not block.
