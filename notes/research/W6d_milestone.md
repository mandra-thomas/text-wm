# W6d: written up as a milestone, not run

2026-12-12. W6d was approved as the deciding test after W6c ([W6c_results.md](W6c_results.md)). It was designed, coded
and reviewed ([W6d_design.md](W6d_design.md); review verbatim in
[review_W6d_2026-12-12.md](review_W6d_2026-12-12.md)), but **not frozen or run**. The review, and one post hoc check on
W6c's archived scores, showed that W6d as designed could not answer its question. This note says why, and what would.
Everything here is post hoc.

## 1. The question

W6c taught failed retries with the object named, inside the privileged player's own episodes. A shift remained: the
privileged model still gave a settled retry a higher chance than the replayed model did when the task named the object.

**W6d asked whether that shift survives once recognition is taught on the same kinds of history that are probed, measured
on retries whose exact history the model never saw.**

## 2. Why W6d as designed would not answer it

**Where W6c's shift sits (post hoc).** Script `scripts/research/W6c_posthoc_length.py` (34dd679) reads only W6c's
archived scores. It gives privileged minus replayed on settled retries with retry copies, by whether the failed take was
the last step (adjacent) and by history length:

| W6c, retry copies | LR1 | LR9 |
|---|---|---|
| adjacent, 1 to 2 steps | +0.418 (62 probes) | +0.374 (54) |
| adjacent, 3 to 5 steps | +0.033 (41) | +0.079 (35) |
| not adjacent, 1 to 2 steps | +0.105 (29) | +0.078 (22) |
| not adjacent, 3 to 5 steps | +0.020 (102) | +0.029 (118) |

With nothing added, the same cells are +0.71, +0.26, +0.54 and +0.21 (LR1), and +0.80, +0.44, +0.61 and +0.29 (LR9).

So after W6c's retry copies, the shift on 3- to 5-step retries is already near the ±0.05 margin. What remains sits on
adjacent retries after only 1 to 2 steps.

**What W6d could hold out.** W6d's primary set was the retries whose exact history occurs in no training copy. In this
world every 1- and 2-step retry history occurs in the copies. The space of such histories is small, and W6d's added
copies cover it. So W6d's held-out items are all 3- to 5-step retries: exactly the kind where W6c's shift is already small.
W6d would have re-measured what W6c shows and said nothing about the 1- to 2-step region where the effect lives.

**A correction to W6c's reading.** [W6c_results.md](W6c_results.md) section 3 says the 1-step adjacent retries "were
never taught, in either arm". That is true only of the second training stage. The goal-free first stage shows each
1-step retry probe about 1,600 times (median), under all three task lines, with the failing reply supervised. The models
were taught those histories and then, after privileged play, still shifted them. This makes forgetting, or unlearning
during the second stage, a more likely reading of the 1- to 2-step residual than "never taught".

**Two defects the review found**, now moot:
- the look copies for the probe-kind data drew from the same random stream as the histories, so they did not share
  prefixes;
- two tests failed as written.

## 3. What would answer it (a costed design, not run)

**Hold out by box identity, not by history.** Teach retries with the object named only on histories whose failed take
involves boxes 1 to 3, at every length including 1 and 2 steps. Probe 1- and 2-step retries involving boxes 4 to 6.

The symbols for boxes are arbitrary IDs, so this tests whether recognition taught on some boxes transfers to others with
the object named, on the short histories where the effect sits. It needs a control that teaches boxes 4 to 6 (in
distribution) to show the transfer gap, beside W6c's look-copy exposure control and the replayed arm.

**The outcome table** would be W6c's, unchanged, computed on the boxes-4-to-6 short retries. Override still requires the
shift to persist on items the privileged model registers with the object named.

**Cost:** CPU only. About 4 arms × 2 plays × 2 generators × 60 seeds = 960 runs, about 2 hours of one node. Plus one round
of design, review and tests. It was not started because a clean design and review would not fit the remaining ICE
window with the margin the rules require.

## 4. What stands

The conclusions of [W6c_results.md](W6c_results.md) stand, with the correction above:
- override was never licensed;
- partial transfer was never cleanly tested;
- the residual shift sits on the shortest retries.
