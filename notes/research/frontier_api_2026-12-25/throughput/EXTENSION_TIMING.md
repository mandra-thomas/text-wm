# How much of the API campaign is left?

This snapshot at **11:49:16 UTC on 25 December 2026** updates the [earlier timing study](README.md). Both providers now have sealed core plans. Counts are unique requests still to dispatch, after checking each planned draw against every existing reservation. A truncated answer consumes its draw. It can fail a scientific screen even though its service time is counted. No estimates below require repeat calls.

## Work that can advance at the snapshot

**DeepSeek** has 15,680 released static core draws and 1,448 extension draws at the next eligible stages. The 17,128 combined draws take 1.17 h at the measured active service rate or 2.59 h at the observed elapsed rate. Both projections assume continued eligibility and funding.

**OpenAI** has 109 released static core draws and 0 extension draws at the next eligible stages. The 109 combined draws take 1.3 min at the measured active service rate or 1.7 min at the observed elapsed rate. Both projections assume continued eligibility and funding.

A released core panel has passed the prerequisite review for dispatch. An eligible extension is a pilot or the first unfinished stage after its preceding gate passed. It also fits the current financial screen. Calls for later stages remain conditional. The final column counts remaining calls in the household retrieval repair experiment under wording review. The held core column is the separate second retrieval tier. The two columns do not overlap.

| Model and reasoning | Released core | Held core | Eligible extension | Funding deferred | Later stages | Repair review |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek Flash, disabled | 3,052 | 64 | 200 | 0 | 420 | 1,608 |
| DeepSeek Flash, high | 3,506 | 64 | 104 | 0 | 4,868 | 1,808 |
| DeepSeek V4 Pro, disabled | 5,606 | 64 | 1,040 | 0 | 3,972 | 1,808 |
| DeepSeek V4 Pro, high | 3,516 | 64 | 104 | 0 | 4,868 | 1,808 |
| GPT-6 Luna, disabled | 36 | 64 | 0 | 104 | 4,868 | 1,808 |
| GPT-6 Luna, high | 38 | 64 | 0 | 104 | 4,868 | 1,808 |
| GPT-6.1 Terra, disabled | 4 | 0 | 0 | 104 | 4,868 | 1,808 |
| GPT-6.1 Terra, high | 7 | 0 | 0 | 104 | 4,868 | 1,808 |
| GPT-6.2 Sol, low | 4 | 0 | 0 | 104 | 4,868 | 1,808 |
| GPT-6.2 Sol, high | 8 | 0 | 0 | 104 | 4,868 | 1,808 |
| GPT-6.3 Astra, low | 4 | 0 | 0 | 104 | 4,868 | 1,808 |
| GPT-6.3 Astra, high | 8 | 0 | 0 | 104 | 4,868 | 1,808 |
| **DeepSeek total** | 15,680 | 256 | 1,448 | 0 | 14,128 | 7,032 |
| **OpenAI total** | 109 | 128 | 0 | 832 | 38,944 | 14,464 |

The released DeepSeek core contains 5,796 crafting, 7,788 source and 2,096 prediction draws. The released OpenAI core contains 74 retrieval, 23 decision and 12 prediction draws. All registered calls already committed to the main ledger reconcile to these panels or the extension panels, including completed stages.

The four original house score routes failed their technical or pilot checks. The separate DeepSeek measurement checks below supply no automatic promotion. Flash with reasoning disabled also failed its assignment-role screen and one wording screen. Their 4,224 and 128 later draws are excluded throughout. No time or funding is assigned to reopening failed routes.

## Service time and scheduling

Only main-study requests enter the rates. Active seconds are the union of recorded start-to-finish intervals within a provider, counting overlap once. Elapsed seconds run from its first main request through the snapshot, including work on other models, publication, pauses and waiting. Outstanding reservations count toward neither rate numerator nor remaining draws. The provider rates describe the observed mixture of models and reasoning settings. They do not measure each model in isolation.

| Provider | Timed calls | Truncated | Outstanding | Active seconds | Elapsed seconds | Active calls/s | Elapsed calls/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek | 4,144 | 411 | 0 | 1017.40 | 2252.90 | 4.07 | 1.84 |
| OpenAI | 719 | 0 | 4 | 526.07 | 668.56 | 1.37 | 1.08 |

Each time pair gives the active estimate first and the elapsed-rate estimate second. Review and deferred rows are scenarios only. A time pair applies after release and does not include the wait for approval or a new scientific decision.

| Study and status | DeepSeek calls | DeepSeek time | OpenAI calls | OpenAI time |
|---|---:|---:|---:|---:|
| Released core | 15,680 | 1.07 h / 2.37 h | 109 | 1.3 min / 1.7 min |
| Direct measurement validation | 424 | 1.7 min / 3.8 min | 0 | — |
| Assignment-role screens and controls | 840 | 3.4 min / 7.6 min | 0 | — |
| Poster screens and primary judgments | 184 | 0.8 min / 1.7 min | 0 | — |
| Second retrieval tier under review | 256 | 1.0 min / 2.3 min | 128 | 1.6 min / 2.0 min |
| Retrieval repair under review | 7,032 | 28.8 min / 1.06 h | 14,464 | 2.94 h / 3.74 h |
| Funding-deferred screens | 0 | — | 832 | 10.1 min / 12.9 min |
| Conditional assignment-role stages | 11,776 | 48.2 min / 1.78 h | 33,792 | 6.87 h / 8.73 h |
| Conditional poster stages | 2,352 | 9.6 min / 21.3 min | 5,152 | 1.05 h / 1.33 h |

The 3 consecutive intervals between the most recent completed archive checkpoints lasted 8.12, 2.44, 6.91 minutes. The median was 6.91 minutes. The small sample includes operational interruptions, so use this cadence only to test scheduling sensitivity.

The core controller allows 768 new calls per provider per cycle. The released DeepSeek core therefore needs at least 21 cycles, or about 2.42 h at the median cadence. The remaining eligible role and poster panels take 13 and 6 visits respectively at the current slice limits. These visits can share a cycle with the core. The two direct measurement checks can also advance separately each cycle. Adding the estimates for these lanes would double-count shared cycles.

If every subsequent stage passed, the assignment-role study would be the slowest static extension. It advances one panel slice per provider per cycle. A fresh panel begins with eight calls. Pilots can then use the regular slice immediately, while larger panels wait until the next visit. Regular limits are 64 calls for assignment roles and 32 for posters.

- DeepSeek would need 205 role visits and 86 poster visits. The longer sequence alone would take 23.59 h at the observed median cadence.
- OpenAI would need 560 role visits and 184 poster visits. The longer sequence alone would take 64.45 h at the observed median cadence.

Shorter cycles become possible as core work finishes. Slower model mixes, host downtime and off-peak scheduling can extend the calendar. A provider queue for future asynchronous jobs would add a separate delay. No unsubmitted Batch jobs are assumed here.

## Funding and adaptive games

The extension screen preserves each unfinished static core panel’s full forecast and any committed game envelopes before testing new work. The active DeepSeek stages collectively fit at the snapshot. Their summed admission estimates are USD 2.90. All conditional DeepSeek static stages together add USD 25.21, before any retrieval repair or new games. Adding the repair scenario still under review would exceed current uncommitted capacity. These admission estimates use the larger of the panel forecast and the next slice reservation. They are neither invoices nor a joint guarantee of future funding.

OpenAI has no free extension allocation under that screen. Its sixteen pilot panels alone have a combined admission estimate of USD 6.71. Their later stages depend on both scientific qualification and fresh financial checks. A completed core panel can release forecast protection. The controller still checks each real reservation separately. The deferred and conditional workloads have no funded completion date.

The sealed eight-game crafting study on DeepSeek has four settings. Each can require up to 192 new continuation calls. The opening checks cover DeepSeek Flash (disabled) 364 of 364, DeepSeek Flash (high) 108 of 364, DeepSeek V4 Pro (disabled) 106 of 364, DeepSeek V4 Pro (high) 103 of 364. No observed first-tier opening had an invalid answer at this snapshot. Strict opening completeness and sequential history still control the continuation. At most 768 additional draws remain, equivalent to 3.1 min / 7.0 min before sequential waits. The OpenAI plan contains no eight-game study.

Only after successful eight-game completion can a disabled-reasoning DeepSeek setting enter [the six-policy experiment](../rollout_extension/PROTOCOL.md). The 18-game development check uses a separate competence rule. The 36-game subset is mutually exclusive with the 180-game evaluation. Each phase must reserve its complete worst case before starting. The following maxima account for identical opening prompts. Service times use the provider mixture solely as a reference.

| Phase | Maximum distinct requests | DeepSeek time at maximum | Flash reserve USD | Pro reserve USD | Minimum cycles at maximum |
|---|---:|---:|---:|---:|---:|
| Development | 829 | 3.4 min / 7.5 min | 0.94 | 4.09 | 4 |
| 36 games | 9,396 | 38.4 min / 1.42 h | 10.69 | 46.66 | 37 |
| 180 games | 47,493 | 3.24 h / 7.17 h | 54.40 | 237.42 | 186 |

The 256-call slice can advance only one set of ready menus for a setting at a time. A new decision may require another cycle even if the preceding slice was small. At this snapshot both development envelopes and the Flash subset individually fit the protected margin. Neither full roster nor the Pro subset fits that margin. Recheck at admission because both charges and reserved amounts change. The original calibrated score experiment remains unassessable for these hosted models.

## Planning beyond inference

The registered panels already have executable implementations. No additional implementation delay is assumed for the eligible draws. For a genuinely new control or a required repair, allow 2–6 hours for implementation and fixture tests. After a decisive panel closes, allow 2–4 hours for an independent reconstruction, missingness checks and interpretation, then a further 4–8 hours to integrate and verify the manuscript. These are planning allowances in analyst hours, separate from measured service and checkpoint times. Review can overlap later inference. An unresolved wording issue, an unsuccessful pilot or a funding hold can remove an endpoint entirely.

The released static workload is compatible with same-day results under the measured conditions. A complete all-model campaign within three to five days cannot be promised. That scenario requires additional scientific passes, funding clearance and enough sequential visits. See the [current milestones](../extensions/RESULTS.md) for later changes.

Table checksum (SHA-256 over all lines beginning with a vertical bar, in order, each with a single line feed) is `143af1cf8c51ae5989d10948a44d05ca6f7ae8436ef88067ff186aae84997272`.
