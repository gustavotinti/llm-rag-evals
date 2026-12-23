import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Bm25Retriever, tokenize, type Doc } from '../src/retriever.ts';
import { answer, REFUSAL } from '../src/rag.ts';
import { runEvals, type EvalCase } from '../src/evals.ts';
import { MockProvider, type LlmProvider } from '../src/llm.ts';

const docs: Doc[] = JSON.parse(readFileSync(new URL('../data/docs.json', import.meta.url), 'utf8'));
const cases: EvalCase[] = JSON.parse(readFileSync(new URL('../data/evalset.json', import.meta.url), 'utf8'));

test('tokenize drops stop words and accents', () => {
  assert.deepEqual(tokenize('How do I rotate the API keys? Não'), ['rotate', 'api', 'keys', 'nao']);
});

test('retriever ranks the right document first', () => {
  const r = new Bm25Retriever(docs);
  assert.equal(r.search('webhook signature hmac')[0].doc.id, 'webhooks');
  assert.equal(r.search('refund annual plan')[0].doc.id, 'refunds');
});

test('guardrail refuses without calling the model when nothing relevant is retrieved', async () => {
  let calls = 0;
  const spy: LlmProvider = { name: 'spy', price: { input: 0, output: 0 }, complete: async () => { calls++; return { text: 'x', inputTokens: 0, outputTokens: 0, model: 'spy' }; } };
  const r = await answer('Is there an Android mobile app?', new Bm25Retriever(docs), spy);
  assert.equal(r.refused, true);
  assert.equal(r.answer, REFUSAL);
  assert.equal(calls, 0);
});

test('citations to documents that were not retrieved are dropped', async () => {
  const liar: LlmProvider = { name: 'liar', price: { input: 0, output: 0 }, complete: async () => ({ text: 'Yes [refunds] [made-up-doc]', inputTokens: 1, outputTokens: 1, model: 'liar' }) };
  const r = await answer('Can I get a refund on an annual plan?', new Bm25Retriever(docs), liar);
  assert.deepEqual(r.citations, ['refunds']);
});

test('the eval suite passes its thresholds with the mock provider', async () => {
  const report = await runEvals(docs, cases, new MockProvider());
  assert.equal(report.cases, cases.length);
  assert.ok(report.answerAccuracy >= 0.85, `accuracy ${report.answerAccuracy}`);
  assert.ok(report.groundedness >= 0.95, `groundedness ${report.groundedness}`);
  assert.ok(report.refusalAccuracy >= 0.9, `refusals ${report.refusalAccuracy}`);
});

test('a provider that always answers is caught by the refusal metric', async () => {
  const yes: LlmProvider = { name: 'always-yes', price: { input: 1, output: 1 }, complete: async () => ({ text: 'Yes, absolutely [refunds].', inputTokens: 100, outputTokens: 10, model: 'always-yes' }) };
  const report = await runEvals(docs, cases, yes, { minScore: 0 });
  assert.ok(report.answerAccuracy < 0.5);
  assert.ok(report.totalCostUsd > 0);
});
