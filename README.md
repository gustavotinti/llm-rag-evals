# llm-rag-evals

[![ci](https://github.com/gustavotinti/llm-rag-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/gustavotinti/llm-rag-evals/actions/workflows/ci.yml) ![Node 24](https://img.shields.io/badge/node-24-5FA04E?logo=nodedotjs&logoColor=white) ![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white) ![License: MIT](https://img.shields.io/badge/license-MIT-blue)

Retrieval-augmented answers with citations, a refusal guardrail, and an **evaluation harness that gates CI**.

The point of this repo is the loop most LLM demos skip: every change to retrieval, prompt or model is measured against a fixed eval set, and the build fails if answers get worse.

**Stack:** TypeScript on Node 24 (native type stripping, zero runtime dependencies) · BM25 retrieval · provider-agnostic LLM interface (deterministic mock for CI, Gemini over `fetch`) · `node:test` · GitHub Actions.

## What it does

```
question ──► BM25 retriever ──► guardrail ──► LLM ──► citation check ──► answer
                 top-k docs     score < min?    │      drop ids that were
                                refuse, no call │      not retrieved
                                                ▼
                                        eval harness (17 cases)
              retrieval hit@k · answer accuracy · groundedness · refusals · p50/p95 latency · cost
```

- **Citations are verified**, not trusted: an id the model invents is dropped and the answer counts as ungrounded.
- **Refusal guardrail:** when retrieval finds nothing relevant, the system answers "I don't know" without paying for a model call.
- **Cost and latency per run** come from the provider's token usage and a price table.
- **Thresholds in CI:** `npm run eval` exits non-zero below 85% accuracy, 95% groundedness or 90% refusal accuracy.

## Run it

```bash
npm test          # unit tests + eval suite with the deterministic mock
npm run eval      # prints the report and writes reports/<provider>.json
GEMINI_API_KEY=... npm run eval   # same eval set against a real model
```

## Current baseline (mock provider)

```
provider            mock-extractive
cases               17
retrieval hit@k     100.0%
answer accuracy     88.2%
groundedness        100.0%
refusal accuracy    94.1%

failed cases:
  refund-annual: I don't know based on the provided documents.
  webhook-retry: Webhook deliveries are signed with HMAC SHA-256 ...
```

The two failures are kept on purpose. They show what the harness is for:

- `refund-annual` is a **false refusal**: the right document was retrieved, but the extractive baseline found too little word overlap and declined.
- `webhook-retry` is a **wrong sentence from the right document**: retrieval was correct, answer selection was not.

Both are invisible if you only eyeball a few demo questions, and both are exactly the regressions a real model or prompt change can introduce.

While building it, the harness also caught a real bug on its first run: the mock was quoting the question line as if it were evidence, and accuracy came out at 29%. Restricting evidence to the context block brought it to 88%.

## Layout

```
src/retriever.ts   BM25 over the help-center docs
src/llm.ts         LlmProvider interface, MockProvider, GeminiProvider
src/rag.ts         retrieval, guardrail, prompt, citation verification
src/evals.ts       metrics and report
src/cli.ts         runs the suite, applies thresholds
data/docs.json     fictional SaaS help center (8 docs)
data/evalset.json  17 cases: 14 answerable, 3 that must be refused
```

## Next steps

- LLM-as-judge for answers that are correct but phrased differently, calibrated against the keyword checks.
- Hybrid retrieval (BM25 + embeddings) compared on the same eval set.
- Per-case history so a regression points at the commit that caused it.

## License

MIT
