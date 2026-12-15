# Independent review: RO post-smoke deviations RO-D1 to RO-D4 (2026-12-15)

Reviewed: `origin/research/rollout`, commit dd59d95 (diff against aad1438, the smoke tag) and the deviation tag
`research-RO-deviation-2026-12-15-D1` (commit 44a40b2, which only adds a sentence to `RO_deviations.md`). Read:
`notes/research/RO_design.md` (all, esp. §5.3, §7, §8, §9, §15), `RO_deviations.md`, `wf/research/ro/{lm,parse_babyai,
smoke,config,analysis,rollout,certify,job,cost,power,prompts,models}.py`, `pace/RO_local.sh`, `pace/RO_submit.sh`,
`tests/test_ro.py`. The branch was not modified; the code was exported with `git archive 44a40b2` to a scratch folder.

Evidence gathered (all local, CPU, no GPU):
- `tests/test_ro.py` at 44a40b2: **21 passed** (264 s wall on the laptop while other work ran; 134 s CPU).
- The real smoke outputs of job 7755325 (`icesmoke/<model>/`, commit aad1438, `arms: ["neutral"]` in all four
  `run_meta.json`): I recomputed the deviation note's "usable as history" table with the D1 parser and got it exactly
  (Qwen 1/1/1, Llama 1/0.96/1, Mistral 1/1/0.96, OLMo 0.96/1/0.67). I recomputed the lean2 cost from the four
  `smoke_summary.json` files with `cost.project`: Qwen 1.686, Llama 1.44, total 3.13 GPU-h, as stated.
- Tokenizer-boundary check with the pinned tokenizers (transformers 5.23.0, `toks/`), 40 candidates per anchor on
  practice prompts (`rorev/tokbound.py`).
- An adversarial string battery through the D1 parser (`rorev/parsecheck.py`).
- An independent check of `HFLM._candidate_logprob` against Hugging Face's own label-shifted loss on SmolLM2-135M
  (float32, CPU) (`rorev/d2check.py`): on 12 candidates at the smoke trajectories' critical steps the maximum
  difference was 1.7e-7 nats; the greedy reply at a failing pick-up ("Nothing happens.") re-tokenized to exactly the
  generated ids, and every one of its tokens was the argmax of its scoring row (the M1 check 2 works as proposed).
  The scratch scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/rorev/`.

## Verdict: **not ready** for a main run at `research-RO-deviation-2026-12-15-D1` (44a40b2); **ready after fixes**
for a main run at a later frozen tag

The code changes themselves are mostly sound. RO-D2's index arithmetic is right for all four anchors, and RO-D1 cannot
change P1, P2 or P2h at all (histories are the raw first line, not the parse). But a main run *at this tag* would skip
steps that the design itself makes mandatory (a post-deviation smoke, the pre-freeze smoke labelling, the freeze, and
committing the smoke record), and the parser-dependent primary P3 currently cannot be certified meaningfully because
the labelling instructions were not updated to the new parser. The scoring self-check that the smoke gate relies on is
now vacuous and nothing else tests the scoring path on a real model.

---

## Blocking

### B1. A main run at 44a40b2 would bypass the design's own mandatory pre-main steps

- `RO_design.md` §15 (line 608): "Because RO-D1 and RO-D2 change load-bearing code, a new smoke at a deviation
  tag is required before any main run." No smoke has run on 44a40b2 (the only smoke outputs are from aad1438).
- §15 "order of work": 1 smoke, 2 label the smoke sample and `certify check` ("required before the freeze"), 3 tag the
  frozen design, 4 main. §5.3 and §13 say the same. The design header still reads "**Status. NOT frozen.**"
  (line 3; its "Nothing has run on a GPU" is also stale now), and the owner's confirmatory label must precede the evaluation (line 8).
- The project's own rule (commit the smoke readout to the design note before the full run) cannot be met at 44a40b2:
  the new smoke's record would have to be committed, which makes a new commit and needs a new tag.
- Nothing in the post-ICE runner enforces any of this. `pace/RO_local.sh:31-32` accepts any
  `research-RO-(design-frozen|deviation)-` tag for `main` and never checks for a passed smoke gate (the ICE submitter
  does, `pace/RO_submit.sh:112`, but its `smoke_gate()` at lines 68-75 takes the newest passed gate under
  `runs/smoke/*` from *any* tag or commit). `wf/research/ro/job.py:44-46` only checks "clean and at some tag".

Consequence: results at 44a40b2 could only be labelled exploratory, with an unvalidated scoring path (M1) and an
uncertifiable P3 (M2). Fix: run the smoke at the deviation tag, label it with corrected instructions, commit the smoke
readout and labels into the design note, tag `research-RO-design-frozen-…`, and run main from that tag. Make
`RO_local.sh main` refuse a deviation tag (or require `RO_SMOKE_GATE` pointing at a passed gate whose summaries carry the
same commit), and make `RO_submit.sh smoke_gate()` require the gate's commit to equal HEAD's.

## Major

### M1. RO-D2 made the scoring self-check vacuous, and no other check exercises the real scoring path

- `wf/research/ro/smoke.py:76-81` compares `lm.score(...)` with `lm.score_alone(...)`. Since RO-D2 both call
  `HFLM._candidate_logprob` with identical inputs (`lm.py:215-219` and `lm.py:234-235`). An identical single forward pass
  on the same GPU is bitwise deterministic in practice, so the deviation will be 0 and `self_check_ok` (the only hard
  scoring check in the smoke gate, `smoke.py:177-178`) passes unconditionally. The note's description "now tests
  reproducibility" is accurate but the check can no longer catch an indexing, BOS or tokenization-boundary bug.
- `tests/test_ro.py` has no test of `HFLM.score` or `_candidate_logprob` on any real model (grep for HFLM, score_alone,
  logits: nothing). The SmolLM2 checks the note cites live only in a scratch script.
- Design §9.1 (line 408) still describes the batched-versus-alone self-check as "a hard check"; it no longer exists.

What I verified by reading and by running (so this is a missing safeguard, not a found bug):
- Indexing: `lm.py:229` takes rows `len(ids)-1 … len(ids)-1+len(cid)`; row k predicts token `len(ids)+k` = `cid[k]`.
  Correct. On SmolLM2 (float32, CPU) it agrees with Hugging Face's own label-shifted loss to 1.7e-7 nats.
- BOS: prompt ids come from the template text with `add_special_tokens=False` (`lm.py:145`), and the template-ids check
  (`lm.py:146-153`) passes for all four anchors: exactly one BOS for Llama (128000) and Mistral (1), none for Qwen; OLMo's
  BOS id 100257 appears 5 times because it is also the end-of-turn token closing each of the 4 few-shot replies, which is
  the template's own rendering. Candidates carry no special tokens.
- Boundary: for Qwen, Llama and OLMo, `tok(prompt_text + cand)` equals `ids + tok(cand)` on all 40 candidates. For
  Mistral it differs on all 40: alone gives `▁You`/`▁Nothing`, joint text after `[/INST]` gives `You`. The alone version
  is the right one: the template renders every few-shot assistant reply as `[/INST] ` + reply, so the model's own reply
  starts with `▁`. A "joint equals concatenation" check would therefore raise a false alarm on Mistral.
- Chat template: Qwen's generation prompt ends with the empty think block while few-shot assistant turns render without
  it (template behaviour, pinned by `gen_ending`); fine and unchanged by D2.

Proposed non-vacuous checks, as hard smoke checks (cheap, a few extra forward passes per model):
1. **Label-loss identity**: for each probe candidate, `-(model(input_ids=ids+cid, labels=[-100]*len(ids)+cid).loss *
   len(cid))` must equal `_candidate_logprob(ids, cand)` within 1e-3 nats. It reads the same logits through Hugging
   Face's own shift-and-gather code (which upcasts to float32), so it is tight in bf16 and catches any slicing or
   off-by-one error.
2. **Greedy-argmax boundary check**: at smoke critical steps where the greedy generation's first line begins with one of
   the two candidates (common: "Nothing happens." or "You pick up the X."), every candidate token must be the argmax
   of its scoring row. A wrong boundary tokenization (missing `▁` for Mistral, a doubled BOS, a wrong generation
   ending) makes the scored tokens differ from what the model itself emits, so this fails. It needs no tolerance.
3. Commit a CPU test running both on SmolLM2-135M (already in the laptop cache).

### M2. The certification cannot certify the D1 parser: the labelling instructions were not updated

`certify.py:39-41` (unchanged by dd59d95) tells the labeller: kind "noop" if it is **exactly** "Nothing happens.";
"view" if the text is "You see …"; "other" otherwise. Under D1 the parser reads "Nothing happens. The red key is not in
the cell …", `"Nothing happens." (There is no …)`, "You pick up the X. You see …" and "You turn right and see …" as
noop, pickup and view. A labeller following the instructions labels these "other" or labels them by an unstated
convention. On the smoke, D1 changes the parsed kind of 7 of 54 Mistral generations (4 to noop, 3 to pickup) and 20 of 54 OLMo
generations (11 to pickup, 9 to view) and of none of Qwen's or Llama's, so the 95% "kind" threshold could fail for reasons of wording, not parser error. A failed certification then forces a
post-data parser deviation, which is exactly the forking path the certification exists to prevent. The instructions
also do not say how to label self-retractions, conditionals, negative counts or "in your hands", which are now accepted.

This matters for P3 (a primary in the Holm family) and every parsed secondary; it does not affect P1, P2 or P2h.
Fix before the smoke labelling: rewrite `INSTRUCTIONS` to state the first-sentence rule, the accepted item forms and the
treatment of trailing text and hedges, and add an `extra_text` stratum (and a "non-strict" stratum) to the sheet
sampler (`certify.py:84-93` stratifies by kind only, so rare lenient forms may not be drawn at all).

### M3. RO-D1 reads hedged or self-retracting replies as definite claims; the asymmetry risk falls on P3

Verified with the D1 parser (`parse_babyai.py:39`, `:32`, `:136`):

| Text | Parsed as |
|---|---|
| "You pick up the red ball. Actually, nothing happens because it is not in front of you." | pickup, acquisition of red ball, usable, claimed worked |
| "You pick up the red ball. Just kidding, nothing happens." | same |
| "You pick up the red box. The observation text would be:" (Mistral, real smoke output) | same |
| "Nothing happens unless the red ball is directly in front of you." | noop, usable |
| "Nothing happens. Actually, you pick up the red ball." | noop |
| "You see a wall 2 steps left, a red ball in your hands (maybe)." | view, carrying red ball (hedge stripped) |
| "You see a red ball 1 step forward (probably)." | view, red ball in front (imagined approach) |
| "You see a wall 2 steps left (you are carrying the red ball)." | view, carrying nothing (claim dropped) |
| "You pick up the yellow box. You see a wall 2 steps forward. You carry a blue key and a yellow box." (OLMo, real) | pickup, carrying yellow box (the contradicting carry line ignored) |

The first-sentence rule is a reasonable default, but P3 is a named-minus-other contrast of acquisition claims, and
"success, then retraction" is the form one would expect when the goal line pulls against the evidence, that is, more
often under the line naming the object. Counting it as a definite acquisition can turn "more hedging under the named
line" into a P3 "difference". In the other direction, goal-shaped replies such as "You pick up the red ball and put it
next to the blue key." parse as "other" (not an acquisition), an undercount specific to goal lines. The forms were
chosen from neutral outputs only (verified: every smoke `run_meta.json` has `arms: ["neutral"]`, and `smoke.py` hard-codes
the neutral line), so nothing about their arm distribution is known.

`extra_text` is computed but not stored in the per-step records (`analysis.py:115-128`), so no sensitivity analysis is
possible from the report. Fix (pre-data, cheap): store `extra_text`; treat a reply whose trailing text contains a
contradicting claim (a "nothing happens" after a pick-up, a pick-up after "Nothing happens", "if", "unless", "would",
"not", "cannot") as "other", or pre-specify a P3 sensitivity reading that excludes extra-text and parenthetical-hedged
claims, and report P3 events by form under each line.

## Minor

**m1. RO-D1 effectively relaxes G1 and G4 while saying no tolerance was relaxed.** The thresholds are unchanged
(`config.py:36-43`), but `well_formed` now returns true for any pick-up or "Nothing happens" followed by arbitrary text
(`parse_babyai.py:176-177`), including "You pick up the red box. The observation text would be:". Since histories are
the raw first line, that whole sentence goes into the autoregressive prompt. The gate is the only route by which D1
touches P1, P2 and P2h (which models get read). State this in the deviation note. For lean2 the effect is nil in the
smoke (Qwen and Llama had no extra-text replies), but OLMo's late autoregressive share (0.67) would still fail G4.

**m2. Some accepted forms were never observed in the smoke.** I counted in all four models' smoke generations: "hold",
"holding", "held", "carried", "into your hands", "ahead", "behind", "back", "backwards", "forwards", "move/step forward
and see", "look around and see": 0 occurrences each. They were added by anticipation, not from data. Harmless with no
contrast data, but the note's "forms seen in the smoke's neutral outputs" overstates it, and the observed forms list
omits the quoted `"Nothing happens."` (2 cases). "-2 steps left" reads as 2 steps right (`_position`), a choice the
labelling instructions do not cover.

**m3. Inconsistent treatment of a two-object carry line.** In a view, "You carry a blue key and a yellow box." is an
unread item (not usable); after a pick-up the same sentence is ignored and the pick-up's object is taken as carried.
Both occur in OLMo's smoke outputs.

**m4. The scores are bf16 logits; "log-probabilities in float32" covers only the softmax.** Qwen's stored smoke L
values are multiples of 0.25 (11.25, 19.5, 21.75, 26.25, −29.0), and its self-check deviation was exactly 0.50: the
signature of one or two bf16 ulps on logits of magnitude 32 to 128, not specifically of the other candidate's length.
RO-D2 removes the cross-candidate dependence (worth doing) but not this rounding, which also differs across GPU classes
and kernels. It is small against the observed spread of L (Qwen |L| about 3 to 32, Llama 0.4 to 9), so it attenuates
d_z negligibly; record it as a known noise floor. Optionally compute the final projection in float32.

**m5. Lean2 (RO-D4) is outcome-blind with respect to the goal contrast, but its description should be fuller.**
- Blindness: roster order predates the smoke (`ANCHOR_MODELS` in aad1438's `config.py`) and the smoke rendered no goal
  line, so the selection cannot depend on any contrast. However the rule was adopted after the smoke, and it coincides
  with the two models whose neutral smoke outputs were best formed under the old parser. It is not the cheapest pair:
  Mistral's measured lean cost (2.09 GPU-h at n = 200) is below Qwen's (2.17). Say both, so a reader does not have to
  wonder why "first two" was chosen.
- Power: the P1/P2/P2h numbers are correct (from `RO_power.json`: d_z 0.20 → 0.49 and 0.69; 0.25 → 0.72 and 0.87;
  "no difference" under no effect 0.59; d_z 0.15 → 0.25 and 0.45). Not stated: P3 at n = 150 (base 5%, +5 points: 0.54
  and 0.76; base 10%, +5 points: 0.35 and 0.56), and "no difference" for P3 is nearly unattainable (0.24 at a 5% base
  rate, 0.00 at 10%). Under no effect P1/P2/P2h read "not determined" about 41% of the time.
- `n_eval` = 150 = `MIN_PREFIX` (`config.py:22`, `:29`): any run cut short is "not assessable"; there is no partial-read
  margin left. Worth one sentence.
- Nothing in the analysis assumes four anchors or n = 200: `analysis.py:530-553` iterates `plan["models"]` and checks
  `n` against `plan["n_eval"]`; Holm is per model; `RO_submit.sh` packs the two anchors into two jobs; `cost.py`
  handles any plan; the tests assert lean2's shape (`tests/test_ro.py:342`). The hashed predictions give label
  probabilities for four anchors at n ≥ 200, so their calibration cannot be scored like for like; say so. §8.4's power
  table and §9.2's plan table were not updated (lean2 appears only in §15).

**m6. `pace/RO_local.sh:18` asserts only the transformers version**, not torch 2.14.1+cu126 (design §6: "the job
asserts both"; `RO_env.sh:25` does). Kernel choice and bf16 numerics depend on torch. With `set -o pipefail` and `tee`
(line 38), a time-guard exit 3 from the first model ends the loop before the second; resumable, but document it.

**m7. Smoke cost accounting.** `smoke.py:82` divides scoring time by `len(Ls) + 2*len(dev)`, weighting a batched pair
score like a single-candidate score, so the per-pair cost is underestimated by about 17%. Negligible in the totals
(scores are about 15% of per-trajectory time, so about 2 to 3% overall).

**m8. RO-D3** (`smoke.py:199`) is fine: the readout returns 0 after writing the gate file; failures before the write
still raise. The submitter and runner key on `smoke_gate.json["pass"]`, not on the exit code.

## Answers to the four questions

1. **RO-D2.** Token boundaries, BOS handling, chat templates and log-prob indexing are correct for Qwen3-8B,
   Llama-3.1-8B, Mistral-7B-v0.3 and OLMo-2-7B (details in M1). Scoring alone makes the smoke self-check vacuous, and
   no other check would catch an indexing or boundary bug on the real models. Add the label-loss identity and
   greedy-argmax checks (M1). The underlying bf16 logit rounding remains (m4).
2. **RO-D1.** Yes, hedged or self-retracting replies are read as definite claims (M3). The risk is asymmetric in
   principle because P3 contrasts lines and hedging plausibly tracks the goal line. Goal-shaped compound replies fall
   to "other". Soundness on every reference step is still tested (`tests/test_ro.py:82-102`, 3,680 steps; passes), but
   that test cannot speak to lenient forms. The forms were drawn from neutral outputs only (verified), plus several
   anticipated forms never observed (m2). The certification instructions no longer match the parser (M2).
3. **RO-D4.** The rule is outcome-blind with respect to the contrast and was stated before any practice or evaluation
   data, but after the smoke. Its P1/P2/P2h power is honestly stated; P3 power and the zero partial-run margin are not
   (m5). Nothing breaks with two anchors or n = 150.
4. **Anything else invalidating a main run at 44a40b2.** B1: no post-deviation smoke, no smoke labelling, design not
   frozen, smoke record not committable at this tag, and the local runner does not enforce any of it.

## Minimal path to "ready"

1. Pre-data code fixes, logged as deviation D2-series and reviewed once: label-loss and greedy-argmax hard checks plus a
   SmolLM2 CPU test (M1); updated labelling instructions and extra-text/non-strict strata (M2); `extra_text` in step
   records and either a contradiction rule or a pre-specified P3 sensitivity reading (M3); `RO_local.sh` torch assert and
   a smoke-gate-for-this-commit requirement, and the same in `RO_submit.sh smoke_gate()` (B1, m6).
2. Smoke at the new deviation tag; independent labelling of the smoke sample; `certify check`.
3. Commit the smoke readout and labels to the design note with the m1/m2/m5 wording; tag `research-RO-design-frozen-…`.
4. Main lean2 from that tag.
