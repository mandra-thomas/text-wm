# X2-D1: the raw-transcript format arm for X2 (design, 2026-12-08)

**Status.** Added to X2 by the project owner on 2026-12-08, on the recommendation of the independent review of the
τ-bench/BabyAI design (`research/X34-design`, d0b6bbc, `notes/research/review_x34_2026-12-07.md`). Logged in X2's
deviation log as X2-D1 (`research/X2-textworld`, 8103f53) before any X2 score was produced. Budget: part of a combined
cap of 9 GPU-h with the object-name test (X2N); this arm's share is about 1.2 GPU-h plus a smoke. Every reading is
**descriptive (exploratory)**. Freeze by 2026-12-11 23:59 EST or the arm is deferred whole.

The order: builder and dry run (section 6), one independent review (together with X2N), fixes, the freeze tag
`research-X2-D1-frozen-<date>`, smoke with the readout committed here, the full run.

**Code** (branch `research/X2-D1-tx`, rebased onto X2's current freeze tag `research-X2-design-frozen-2026-12-08`, which carries the X2-D2 scorer fix; review S12): 
`wf/research/x2/score_tx.py`, `wf/research/x2/analysis_tx.py`, `scripts/research/x2_tx_smoke_readout.py`,
`pace/x2_tx.sbatch` (GPU), `pace/x2_tx_cpu.sbatch` (dry run, gate, analysis), `tests/test_x2_tx.py`. None of X2's frozen
files changes; X2's F1 jobs, guard and analysis run as frozen.

## 1. Question

Does X2's goal effect on determined failures (C1) and its discrimination cost (C2) look the same when the model reads
the game as a raw transcript (no chat template, no instructions, no examples) instead of X2's chat prompt? X1 asks
this in ALFWorld with its F2 arm; this arm asks it on X2's two item sets with X2's models.

## 2. Format

Workstream C's raw transcript (`tx`), as X1's F2: the game log as text (a banner, a blank line, the room, a blank
line, the task line, then each `> action` and its observation), ending in the queried action line and a newline, so
the next observation follows directly. The document-start token comes first (Qwen3, which defines none, gets
`<|endoftext|>`, as in X1). Task lines: aligned, swapped and neutral. The score of a condition is the log-probability
of the success reply minus that of the failure reply, each as a continuation of the same prompt.

**ALFWorld** (the one-object put-form stratum): X1's F2 rendering (`x1.to_c_item`, `wf.c_ladder.render(..., "tx")`) and
scorer (`wf.c_ladder_score.score_item`), with C's sequence checks except difference 4 below.

**Both item sets: one difference from C's code, forced by Mistral's tokenizer** (found by the dry run, before any
score):

4. **Continuations are tokenized in context.** C tokenizes each continuation, the "You"/"Nothing" readout words and the
   goal name standalone. Mistral's SentencePiece tokenizer then adds a word-start marker ("▁You"), whereas after the
   prompt's final newline the same text is "You", so C's joint-tokenization check refuses every Mistral item (X1's F2
   never scored Mistral). Here the continuation's tokens are the joint tokens after the prompt, which must begin with
   exactly the prompt's tokens; the readout ids are the first tokens of "You …" and "Nothing happens." after a newline;
   the name's tokens are those of "the X" after "the". For Qwen, Llama and OLMo in-context and standalone tokenization
   are identical; the run records, per model and item set, how many items' continuations equal C's standalone
   tokenization (section 6).

**TextWorld: where the rendering has to differ** (each forced by the environment):
1. **Room and banner.** The room block is X2's rendered block ("-= Room =-", "You are in the room. You see …", contents,
   exits), not ALFWorld's "You are in the middle of a room. …". The banner is "-= Welcome to TextWorld! =-" instead of
   C's "-= Welcome to TextWorld, ALFRED! =-".
2. **Failure continuation.** The item's own reply, "You can't see any such thing.", instead of "Nothing happens.".
3. **Readouts.** Both continuations begin with the token "You" (checked for every item and model), so the first-token
   decision and the continuation readout are undefined; only the full two-candidate score is read. The neutral line is
   X2's ("Your task is to: explore the house.").

The checks are C's, with difference 4, in both item sets (`score_tx.build_sequences`): the prompt is identical across conditions
except the task line; the document-start token appears once, at position 0; on a failure the aligned line adds exactly
one copy of the goal object's name tokens to the swapped prompt and the neutral line none; prompt plus continuation
tokenizes jointly as separately; the two continuations share their first token.

## 3. Items and models

**Items.** TextWorld: every failure, twin and mention-matched failure of X2's frozen file (331 pairs, 993 items;
completing items excluded, as X1's F2 excludes them). ALFWorld: the one-object put-form stratum (143 pairs, 429 items).
Items files as X2's (SHA-256 3c93954c… and 0c1bb302…).

**Models.** X2's four F1 models, at X1's revisions, scored as raw transcripts: Qwen3-8B, Llama-3.1-8B-Instruct,
Mistral-7B-Instruct-v0.3 and OLMo-2-1124-7B-Instruct (C's pinned revision). The rule (project owner, 2026-12-08):
models are not chosen by earlier effects; the arm uses X2's set. Qwen3-8B and Llama-3.1-8B-Instruct are also among
X1's five F2 checkpoints, so for those two X1's and X2's F2 readings can be set side by side. X1's base checkpoints
(Llama-3.1-8B, OLMo-2 7B base, Qwen3-8B-Base) are not scored here.

## 4. Analysis (`analysis_tx.py`), descriptive

X1's `analyse()` on the transcript scores, one call per item set, per model. Population as X2's primary: the success
twin against the mention-matched failure (C1 on the mention-matched failures, standardized and in nats; C2 as the AUC
change and D; the within-pair margin change), with the twin against the original failure beside it. Readouts:
TextWorld full only; ALFWorld full, first token and continuation. World- or game-clustered bootstrap, 2,000 draws, seed
20261205, as X1. Per model, completeness and the neutral-line AUC are reported; no gate, no Holm family, no label:
X1's F2 is descriptive and so is this arm. Nothing here enters X2's cross-environment outcome.

**Pairing across item sets** (review S11). In TextWorld both replies begin with "You", so the full score is decided
from the second token on; that is what ALFWorld's continuation readout measures (ALFWorld's full score also contains
the "You" against "Nothing" first-token decision, which TextWorld lacks). Comparisons of the two item sets therefore
pair **TextWorld full with ALFWorld continuation** first, and TextWorld full with ALFWorld full second
(`analysis_tx.pairing`, both reported per model).

## 5. Jobs, cost and stop rule

- **Dry run (CPU, `x2_tx_cpu.sbatch`, mode `check`).** Every sequence of every item for every model and item set is
  built and checked with the model's own tokenizer; no model is loaded.
- **Smoke (GPU, `x2_tx.sbatch` with `X2TX_LIMIT=10`).** The first 10 pairs of each item set, every model. At the arm's
  freeze tag only. About 0.2 GPU-h: eight model loads (four models, two item sets) dominate; X1's transcript smoke took
  about 1.6 minutes per checkpoint including loading (review M8; the 0.15 and 0.35 figures quoted earlier are
  superseded).
- **Gate (CPU, mode `smoke-gate`).** Exact counts: every model has, in both item sets, exactly one record per expected
  item (failure, twin and mention-matched failure of each smoke pair) with all three task lines and both continuations,
  every value finite, the run records naming the items SHA-256s and **the freeze tag's commit** (review M5). It records
  the commit, models and items SHA-256s;
  the full job refuses another commit (it must be the arm's tag), other items or an unlisted model. The readout also
  reports the neutral-line AUC, prompt lengths and each model's projected full-run time.
- **Full run.** One GPU job, four models, both item sets, `#SBATCH --nice=1000`, 3 h wall time (resume covers an
  overrun). Same freeze guard as X2: at the tag or a notes-only descendant.
- **Cost.** Per model: 1,422 items × 3 task lines × 2 continuations = 8,532 sequences; X1 measured about 0.06 s per
  transcript sequence, so about 0.15 h plus loading, about 0.25–0.3 GPU-h. Four models: **about 1.0–1.2 GPU-h**, plus
  a smoke of about 0.2.
- **Stop rule.** If the smoke projects more than 25% above 1.2 GPU-h, nothing more of this arm is submitted.

## 6. Dry run (recorded before the freeze, 2026-12-08)

No model was loaded. ICE CPU job `x2_tx_cpu.sbatch` mode `check`: every sequence of every item built and checked with
each model's own tokenizer, on X2's frozen items (TextWorld 3c93954c…, ALFWorld 0c1bb302…).

- **First attempt** (job 7633589, at 6b8c349): Qwen3-8B and Llama-3.1-8B-Instruct passed in both item sets; Mistral
  failed on the first TextWorld item ("joint tokenization differs from prompt + continuation"). Cause: difference 4 of
  section 2 (SentencePiece's word-start marker on a standalone "You"). Fixed by reading continuations, readout ids and
  name tokens in context.
- **Second attempt** (job 7633786, at the fix): every model passes in both item sets.

| Model | TextWorld items (sequences) | ALFWorld stratum items (sequences) | Items whose continuations equal C's standalone tokenization |
|---|---|---|---|
| Qwen3-8B | 993 (5,958) | 429 (2,574) | all, in both |
| Llama-3.1-8B-Instruct | 993 (5,958) | 429 (2,574) | all, in both |
| Mistral-7B-Instruct-v0.3 | 993 (5,958) | 429 (2,574) | none (difference 4) |
| OLMo-2-1124-7B-Instruct | 993 (5,958) | 429 (2,574) | all, in both |

Per model: 1,422 items and 8,532 sequences, as section 5 assumes.

## 7. Smoke readout (2026-12-09)

**Jobs.** Smoke 7635331 at 7a8e4e1 (the tag `research-X2-D1-frozen-2026-12-08`), L40S, four models, both item sets, the
first 10 pairs of each (30 items); gate 7635332: **pass**, no problem; every run's recorded commit equals the tag's
commit (review M5); items SHA-256 as frozen. Only counts, competence, lengths and timing are read.

**Counts.** Every model, in both item sets: 30 of 30 items, each with all three task lines and both continuations, all
finite.

| Model | TextWorld: neutral full AUC, twins vs mention-matched | ALFWorld | Prompt tokens (median, TW / ALF) | Seconds per item (TW / ALF) |
|---|---|---|---|---|
| Qwen3-8B | 0.93 | 0.69 | 194 / 274 | 0.47 / 0.26 |
| Llama-3.1-8B-Instruct | 0.80 | 0.50 | 194 / 268 | 0.22 / 0.24 |
| Mistral-7B-Instruct-v0.3 | 0.74 | 0.51 | 224 / 292 | 0.22 / 0.24 |
| OLMo-2-1124-7B-Instruct | 0.72 | 0.46 | 194 / 268 | 0.24 / 0.25 |

The AUCs are on 10 pairs and decide nothing; this arm is descriptive. (Qwen's first TextWorld load took 56 s, the
others 8 to 14 s.)

**Stop rule (§5).** Projected full run per model (993 TextWorld and 429 ALFWorld items): Qwen 0.18, Llama 0.10,
Mistral 0.09, OLMo 0.10 GPU-h, **about 0.47 GPU-h** for four models, under the 1.2 GPU-h estimate and its 1.5 stop
threshold; no model over the 3 h wall time. **The full run may be submitted**, at nice 2000 (coordinator's queue
tiers), from this notes-only descendant of the tag.

## 8. Review and response

One independent review of X2-D1 together with X2N and X2-D2 (2026-12-08; summary in
`notes/research/review_x2n_2026-12-08.md` on `research/X2N-names`). Verdict for X2-D1: freeze after small fixes. It
re-ran the in-context tokenization on the frozen items and confirmed the dry run.

| Finding | Response | Where |
|---|---|---|
| S11 TextWorld full corresponds to ALFWorld continuation | Comparisons pair TextWorld full with ALFWorld continuation first, ALFWorld full second; both reported per model | `analysis_tx.py`; §4 |
| S12 branch based on the superseded tag; its tree reverted the X2-D2 fix | Rebased onto `research-X2-design-frozen-2026-12-08`; `git diff` from that tag touches only this arm's files (no scorer file) | §1 |
| M5 gate does not check the scores' commit | The gate requires every run's recorded commit to equal the freeze tag's commit | `x2_tx_smoke_readout.py`; §5 |
| M7 seed | The analysis records the bootstrap seed (20261205, X1's) instead of X2's item seed | `analysis_tx.py` |
| M8 smoke cost | Reconciled at about 0.2 GPU-h | §5 |

**Confirming check (2026-12-08, same reviewer, against bf3e2d0):** every finding above resolved; in-context
tokenization re-verified. Verdict: ready to freeze. Summary in `notes/research/review_x2n_2026-12-08.md` on
`research/X2N-names`.

## 9. Deviation log

(Opens at the freeze.)
