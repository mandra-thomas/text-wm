# OpenAI Batch execution on the Sol practice panel

The first forty responses used the synchronous route. We reserved the eight remaining, previously unattempted low-effort Sol questions in the frozen 48-question house practice panel. One request tests the Batch route. The other seven can be sent only after the first response passes the identity, completion and usage checks. No earlier draw is repeated. The eight responses belong to the same practice panel and provide no independent replication.

| Scheduled questions | Upload HTTP | Create HTTP | Stage | Verified completions | Estimated Batch USD |
|---|---:|---:|---|---:|---:|
| 1 | 200 | 200 | reconciled | 1 | 0.00049100 |
| 7 | pending | pending | reserved | 0 | pending |

A successful creation response establishes submission permission. Only a reconciled result establishes execution and return of the expected model and usage. Reserved rows occupy the spending ledger before submission. While results are pending they contribute to the ledger’s unknown count. The core table retains the standard-rate estimate as a conservative comparison. The Batch amounts here replace the corresponding estimates when calculating a discounted projection. Do not add them again.

The [Sol pricing schedule](https://developers.openai.com/api/docs/models/gpt-6.2-sol) and [Batch guide](https://developers.openai.com/api/docs/guides/batch) give short-context Batch rates of $1 per million ordinary input tokens, $0.05 per million cached reads and $5 per million output tokens including reasoning. Cache writes can cost more. The campaign reserves the larger standard-price envelope and keeps any unresolved charge at its full reservation. Neither projection is an invoice.

The [audited counts](batch_receipt.json) include request-body digests for each ordered file, token counts and money in billionths of a US dollar. They omit provider identifiers, raw replies and credential details. Format compliance and scientific competence use the original full-panel rules after all responses return.
