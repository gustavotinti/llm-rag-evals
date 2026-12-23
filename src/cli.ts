// npm run eval            -> deterministic mock provider (runs in CI)
// GEMINI_API_KEY=... npm run eval -> same eval set against a real model
// Exits non-zero when a metric drops below its threshold, so a prompt or
// retrieval change that makes answers worse fails the build.

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { runEvals, formatReport, type EvalCase } from './evals.ts';
import { MockProvider, GeminiProvider, type LlmProvider } from './llm.ts';
import type { Doc } from './retriever.ts';

const docs: Doc[] = JSON.parse(readFileSync(new URL('../data/docs.json', import.meta.url), 'utf8'));
const cases: EvalCase[] = JSON.parse(readFileSync(new URL('../data/evalset.json', import.meta.url), 'utf8'));

const key = process.env.GEMINI_API_KEY;
const llm: LlmProvider = key ? new GeminiProvider(key) : new MockProvider();

const THRESHOLDS = { answerAccuracy: 0.85, groundedness: 0.95, refusalAccuracy: 0.9 };

const report = await runEvals(docs, cases, llm);
console.log(formatReport(report));

mkdirSync(new URL('../reports/', import.meta.url), { recursive: true });
writeFileSync(new URL(`../reports/${report.provider}.json`, import.meta.url), JSON.stringify(report, null, 2));

const failed = Object.entries(THRESHOLDS).filter(([k, min]) => (report as any)[k] < min);
if (failed.length) {
  console.error(`\nbelow threshold: ${failed.map(([k, min]) => `${k} < ${min}`).join(', ')}`);
  process.exit(1);
}
