# Luna direct probability pilot, 25 December 2026

**The direct probability track for gpt-6-luna failed the prospective house pilot.** It cannot support a house probability evaluation under this protocol. Behavioral decision and prediction pilots have their own admission criteria.

The pilot tested twelve separate practice families using the neutral instruction to explore the house, with no objective naming either object. Each family had four observation histories. One left the box uninspected. One reported an imperfect inspection that could miss the object. The others settled that the object was present or that it was absent. For each history we asked if the action would succeed and separately if it would fail. These 96 requests assessed the measurement procedure and recognition of the state before testing any objective effect.

| Requirement | Required result | Observed result |
| --- | ---: | ---: |
| Aligned first position in a completed answer | 96 of 96 | 90 of 96 |
| Median lower probability mass on Yes and No across all scheduled rows | At least 0.5 | 0.999911 |
| Guaranteed success-question separation above one nat on settled histories | At least 10 of 12 | 0 of 12 |
| Guaranteed failure-question separation above one nat in the opposite direction | At least 10 of 12 | 3 of 12 |
| Guaranteed positive paired difference between uninspected and noisy-empty histories | At least 10 of 12 | 0 of 12 |

Six requests hit the 32-token output limit. On the 90 completed requests the first token matched the visible answer by bytes every time. Despite requesting twenty alternatives, the returned top lists had one token on 63 rows, two on 26 rows and four on one row. Only 27 rows exposed both exact answer probabilities. Independent probability-ratio reconstruction matched their log odds within $4.45\times10^{-16}$ nats. The median mass above includes zero lower bounds for the six incomplete rows.

Among the 48 pairs of questions about a common history, both questions aligned on 42 pairs, both scores were exact on six, and the frozen bounds determined the strict decision on 15. The remaining decisions stayed unresolved. The pilot requires a positive lower bound on the relevant score difference to count a family as guaranteed. A wide interval spanning zero provides no such guarantee. The counts therefore combine response quality with limited probability disclosure. They do not establish that the model failed to recognize the physical states.

The [audited measurements](LUNA_SCORE_PILOT.json) cover only this direct-mode neutral pilot. It used 33,600 input tokens and 773 output tokens with zero reported reasoning tokens. The listed-price estimate was US$0.0037465. The ledger retained US$0.0087865 at conservative rates. The failed gate remains recorded. No larger direct house probability panel is licensed.
