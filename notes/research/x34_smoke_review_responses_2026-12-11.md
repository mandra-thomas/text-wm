# Responses to the two reviews of a3835ff (2026-12-11)

The reviews are saved verbatim in `review_x34_smoke_impl_2026-12-11.md` and `review_x34_smoke_method_2026-12-11.md`.
"Fixed" means changed in code or text, with a test where one is possible. "Open" means it is carried as a milestone
or a flag in `x34_milestones.md`.

## Methodological review

| Finding | Response |
|---|---|
| R1 (fatal) rules-stated arm scored before its audit | Fixed: removed from the smoke; the scorer refuses it (X34-D2) |
| R2 (fatal) smoke may close option A | Not ours to decide: referred to the owner. Until a ruling, no X3 or X4 item is scored (X34-D1) |
| R3 (fatal) X4 balanced construction separable from its actions at 0.96 | Accepted; our "passes the control" claim was wrong and is withdrawn. Out of the smoke and not recommended. The control now includes action sequences |
| R4 (fatal) X3 balanced twin trades one cue for another | Accepted; withdrawn in the same way. The control now checks whether the test call's tool was already used |
| R5 the smoke's use rule is inadequate | Moot: the reduced smoke measures no competence |
| R6 smoke scores main-set X3 items | Moot: no X3 item is scored |
| R7 "deciding fact at 1.00" is not a positive control | Fixed: renamed a label-consistency check, with undecided items counted; the planted-cue tests are the positive controls |
| R8 cue features and thresholds | Fixed in part: action sequences, tool reuse, repeated view, occupied front cell and one-directional cues added; "does not separate" now reads "listed cues do not separate". Open: distance of X, a masked bag of words, and a bootstrap of the model's AUC minus the cue AUC |
| R9 F1 omits costs | Fixed: F1 rewritten |
| R10 the claim set is likely one model | Added as flag F6 |
| R11 swapped objects not drawn at random | Fixed: a seeded draw in both builders, as X2 does; all item files rebuilt. X4 items record whether Z is in the last view |
| R12 F4's reason wrong for the balanced twins | Accepted. Moot for that construction; F4 now speaks of decoy twins only |
| R13 X3's family gate can be bypassed | Fixed: both families are required, with a test |
| R14 overstated statuses | Fixed: the note is rewritten |
| R15 to R16 cost arithmetic | Fixed: the smoke is redesigned and the readout uses means |
| R17 the test tool always fails in X3's examples | Open: flag F7 |
| R18 the planted-null test is weak | Fixed: it now requires "about zero" or "not determined" |
| Better constructions | Symmetric X3: implemented as a candidate (M5c). Crossed X4: designed only |

## Implementation review

| Finding | Response |
|---|---|
| B1 (blocker) rules-stated arm before its audit | Fixed, as R1 |
| S1 two X3 failures have a second cause | Fixed: such candidates are rejected, and the next workable pair is used |
| S2 few-shot files not pinned | Fixed: read from the repository at the tag; a missing file is an error. The identity smoke uses none |
| S3 `logs/` must exist | Fixed: in the submission steps |
| S4 readout crashes on a truncated line | Fixed, with a test |
| S5 Z can be in front in the balanced twin | Fixed: both histories are checked, and the test covers both variants |
| S6 the matrix cannot be filled | Fixed: `matrix_cells` reads each environment's own gate-passing models, with a test |
| Minor 1, 2, 3 (outcome label, readability, family gate) | Fixed |
| Minor 4 (C2-set rule, swap-mention robustness, decoy flag) | Open: listed under M9 |
| Minor 5 (readout provenance) | Fixed: criterion I5 |
| Minor 6 (cost projection) | Moot |
| Minor 7 (tokenization job time) | Fixed: two hours, written after each model |
| Minor 8 (OLMo near its context on X4) | The tokenization check measures it |
| Minor 9 (X4 failure always turns left) | Fixed: a seeded direction |
| Minor 10 (example audit) | Fixed: run by the builder |
| Minor 11, 12 (text checker, prompt check) | Fixed |
| Minor 13 ("no competence" flag undefined) | Moot: removed |

## Confirming check (12f11d7)

Saved in `review_x34_smoke_confirming_2026-12-11.md`: clear to freeze, five minor notes. The expected item hash is now
pinned in the job scripts (N3) and the stopping rule restored (N5); N1 and N2 are followed in the submission steps. N4
(duplicate score rows, which the scorer never writes) is left.
