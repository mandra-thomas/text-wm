# Measured API throughput and remaining work

Each row counts a saved response with a start and finish timestamp. Median and 95th-percentile latency include network and service time. Active requests per second divides completed calls by the union of their service intervals. Elapsed throughput also includes time spent on other settings, holds, analysis and publication. Tokens include input and output; output tokens include any reported reasoning tokens. Idle time for one setting can be productive time for another.

| Provider / model / effort | Responses | Median / p95 seconds | Peak overlap | Active / elapsed requests per second | Active input + output / output-only tokens per second | Idle seconds within setting span |
|---|---:|---:|---:|---:|---:|---:|
| deepseek/deepseek-flash/high | 1190 | 1.70 / 10.27 | 28 | 1.81 / 0.30 | 1674.1 / 1043.3 | 3268.8 |
| deepseek/deepseek-flash/none | 2138 | 1.10 / 1.50 | 23 | 3.66 / 0.54 | 1301.2 / 12.9 | 3342.0 |
| deepseek/deepseek-v4-pro/high | 906 | 14.45 / 34.35 | 52 | 0.70 / 0.23 | 1073.4 / 795.4 | 2657.0 |
| deepseek/deepseek-v4-pro/none | 1360 | 1.79 / 2.71 | 32 | 2.19 / 0.35 | 706.0 / 3.4 | 3302.7 |
| openai/gpt-6-luna/high | 220 | 1.40 / 4.20 | 4 | 0.93 / 0.05 | 436.3 / 98.1 | 4603.6 |
| openai/gpt-6-luna/none | 432 | 1.25 / 1.80 | 4 | 1.61 / 0.09 | 574.5 / 9.8 | 4582.5 |
| openai/gpt-6.1-terra/high | 188 | 2.99 / 19.55 | 4 | 0.37 / 0.04 | 259.0 / 97.2 | 3886.5 |
| openai/gpt-6.1-terra/none | 296 | 1.50 / 2.00 | 4 | 1.41 / 0.07 | 578.5 / 7.8 | 4182.1 |
| openai/gpt-6.2-sol/high | 188 | 1.34 / 1.75 | 4 | 1.27 / 0.04 | 566.1 / 12.4 | 4239.7 |
| openai/gpt-6.2-sol/low | 188 | 1.35 / 2.35 | 8 | 0.23 / 0.04 | 100.2 / 1.2 | 3562.8 |
| openai/gpt-6.3-astra/high | 188 | 1.95 / 2.39 | 4 | 0.95 / 0.04 | 408.9 / 12.6 | 4188.5 |
| openai/gpt-6.3-astra/low | 188 | 1.80 / 3.35 | 4 | 0.86 / 0.04 | 362.5 / 4.4 | 4168.8 |

## Concurrency measurements

The live benchmark uses new approved scientific draws. The controller replenishes a free worker as soon as a request finishes. Results at each width depend on the assigned mixture of short and reasoning-enabled calls. The maximum across all settings is a provider-wide limit. Earlier waves used four workers with a barrier after each group, and serial technical screens. The former implementation also paused at the launchd boundary after 256 new calls. Automatic transport retries are disabled. Errors and unresolved requests are counted in the numerical companion and remain in the spending ledger.

| Provider | Worker limit | Cohorts | Requests | Elapsed seconds | Requests per second |
|---|---:|---:|---:|---:|---:|
| deepseek | 4 | 1 | 12 | 3.6 | 3.337 |
| deepseek | 8 | 1 | 24 | 4.3 | 5.643 |
| deepseek | 16 | 1 | 48 | 4.8 | 10.093 |
| deepseek | 32 | 1 | 64 | 8.8 | 7.273 |
| deepseek | 64 | 8 | 3072 | 620.4 | 4.952 |
| openai | 4 | 71 | 1340 | 1017.8 | 1.317 |
| openai | 8 | 1 | 24 | 18.3 | 1.312 |

## Core workload remaining

Counts are unique unreserved requests from the sealed scientific roster at the snapshot time. A request shared between panels is assigned to its first registered panel. The reference duration sums remaining rows divided by the measured active rate for each model and effort. This is the service time if the stream had that rate to itself. Workstreams share capacity. It excludes future funding, unqualified panels, dynamic trajectory choices, editorial review and launch delays.

| Workstream | Unique static requests still to dispatch | Reference service hours |
|---|---:|---:|
| deepseek / ALFWorld retrieval | 256 | 0.05 |
| deepseek / House generated predictions | 2,096 | 0.27 |
| deepseek / Matched histories | 0 | 0.00 |
| deepseek / Source reliability | 7,350 | 1.38 |
| deepseek / Workshop menus | 5,466 | 1.07 |
| openai / ALFWorld retrieval | 128 | 0.03 |
| openai / House decisions | 0 | 0.00 |
| openai / House generated predictions | 0 | 0.00 |

Elapsed completion must also allow for intervals during which the Mac is asleep, approval or grant expiry, scientific qualification, and manual review. Adaptive game episodes depend on observed transitions. Their frozen call upper bounds and the per-panel denominators are in the numerical companion. A provider Batch has its own queue and up-to-24-hour completion window.

## Wall-clock forecast

The reference service hours above are based on each configuration’s own measured rate, including its earlier low-concurrency observations. The following range instead uses achieved provider throughput at the largest measured worker setting, with a twofold slowdown allowance for a different prompt mix, host contention and publication. It applies to the currently unreserved static roster as a whole, with both providers running independently. It cannot time a closed-loop path before the trajectory is known.

- deepseek has 256 additional sealed core draws on a measurement hold, excluded from the time estimate.
- deepseek has 14,912 static core calls left to dispatch. At the measured 4.95 calls/s, the planning range is 0.8–1.7 hours of wall time. This excludes scientific holds, asynchronous provider queue time and manual review.
- openai has 128 additional sealed core draws on a measurement hold, excluded from the time estimate.
- openai has 0 static core calls left to dispatch. At the measured 1.31 calls/s, the planning range is 0.0–0.0 hours of wall time. This excludes scientific holds, asynchronous provider queue time and manual review.

The first eight-worker OpenAI benchmark used 24 already scheduled Luna retrieval requests. Four workers served a different case mix. The 20 subsequent eligible calls were insufficient for a 16-worker benchmark. Independent normal traffic exposed rate-limit headers. All 56 retrieval requests finished without a transport failure. [Time by workstream, conditional extensions and analyst review](EXTENSION_TIMING.md)

### Scheduler overhead and review

| Phase | Measured invocations | Median seconds | Maximum seconds |
|---|---:|---:|---:|
| archive_results.py | 5 | 20.89 | 28.56 |
| document_results.py | 5 | 10.16 | 33.64 |
| extension_release.py | 5 | 10.91 | 13.46 |
| extensions.py | 12 | 41.08 | 121.59 |
| publish.py | 5 | 44.15 | 66.89 |
| batch_api.py | 5 | 3.70 | 7.19 |
| controller.py | 6 | 168.20 | 669.84 |

Controller and extension phases include inference. Publication, documentation and restore verification are measured separately. Worker overhead is the local wall time around reservation, database access and final commit after subtracting the recorded transport interval. It is available in the JSON where instrumented. The group idle time above includes priority decisions and time spent on other models; attributing all of it to orchestration would overstate the overhead.

The first 16-game Flash retrieval comparison and the first OpenAI Batch results are already available. The original Flash house score route remains closed. Its 192 paired cap draws and separately gated decision controls are reported in the [independent diagnostic release](../diagnostic_verification/README.md). The repair wording controls and bounded crafting analyses have separate gates. A fresh design can take hours to validate even when its paid inference takes minutes. For submission planning, allow several hours of analyst time for independent reconstruction and a further working day for manuscript review after the decisive controls arrive. These are scheduling allowances, not measured inference durations or commitments from the manuscript owners.

Expansion to every condition within three to five days depends on scientific qualification, financial headroom, Mac availability and the outcome of sequential games. Whole native training interventions remain with PACE. Completion of a prespecified test can yield an inconclusive or unassessable result. No estimate assumes the grant will extend beyond its verified funding window.
