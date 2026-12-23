import { Bm25Retriever, type Doc } from './retriever.ts';
import { answer, type RagOptions } from './rag.ts';
import type { LlmProvider } from './llm.ts';

export interface EvalCase {
  id: string;
  question: string;
  /** Doc that must be retrieved. Empty for questions the system must refuse. */
  expectedDoc?: string;
  /** Every keyword must appear in the answer (case-insensitive). */
  mustInclude?: string[];
  shouldRefuse?: boolean;
}

export interface CaseResult {
  id: string;
  retrievalHit: boolean;
  correct: boolean;
  grounded: boolean;
  refusalOk: boolean;
  latencyMs: number;
  costUsd: number;
  answer: string;
}

export interface Report {
  provider: string;
  cases: number;
  retrievalHitRate: number;
  answerAccuracy: number;
  groundedness: number;
  refusalAccuracy: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  totalCostUsd: number;
  results: CaseResult[];
}

const pct = (xs: boolean[]) => (xs.length ? xs.filter(Boolean).length / xs.length : 1);
const quantile = (xs: number[], q: number) => {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))];
};

export async function runEvals(docs: Doc[], cases: EvalCase[], llm: LlmProvider, opts: RagOptions = {}): Promise<Report> {
  const retriever = new Bm25Retriever(docs);
  const results: CaseResult[] = [];
  for (const c of cases) {
    const r = await answer(c.question, retriever, llm, opts);
    const text = r.answer.toLowerCase();
    const retrievalHit = c.shouldRefuse ? true : r.retrieved.some((h) => h.doc.id === c.expectedDoc);
    const correct = c.shouldRefuse ? r.refused : !r.refused && (c.mustInclude ?? []).every((k) => text.includes(k.toLowerCase()));
    const grounded = r.refused || r.citations.length > 0;
    const costUsd = r.completion
      ? (r.completion.inputTokens * llm.price.input + r.completion.outputTokens * llm.price.output) / 1e6
      : 0;
    results.push({ id: c.id, retrievalHit, correct, grounded, refusalOk: !!c.shouldRefuse === r.refused, latencyMs: r.latencyMs, costUsd, answer: r.answer });
  }
  const answerable = results.filter((_, i) => !cases[i].shouldRefuse);
  return {
    provider: llm.name,
    cases: cases.length,
    retrievalHitRate: pct(answerable.map((r) => r.retrievalHit)),
    answerAccuracy: pct(results.map((r) => r.correct)),
    groundedness: pct(results.map((r) => r.grounded)),
    refusalAccuracy: pct(results.map((r) => r.refusalOk)),
    p50LatencyMs: quantile(results.map((r) => r.latencyMs), 0.5),
    p95LatencyMs: quantile(results.map((r) => r.latencyMs), 0.95),
    totalCostUsd: results.reduce((a, r) => a + r.costUsd, 0),
    results,
  };
}

export function formatReport(r: Report): string {
  const p = (x: number) => `${(x * 100).toFixed(1)}%`;
  const lines = [
    `provider            ${r.provider}`,
    `cases               ${r.cases}`,
    `retrieval hit@k     ${p(r.retrievalHitRate)}`,
    `answer accuracy     ${p(r.answerAccuracy)}`,
    `groundedness        ${p(r.groundedness)}`,
    `refusal accuracy    ${p(r.refusalAccuracy)}`,
    `latency p50 / p95   ${r.p50LatencyMs.toFixed(1)} ms / ${r.p95LatencyMs.toFixed(1)} ms`,
    `total cost          $${r.totalCostUsd.toFixed(6)}`,
  ];
  const failed = r.results.filter((x) => !x.correct);
  if (failed.length) lines.push('', 'failed cases:', ...failed.map((f) => `  ${f.id}: ${f.answer}`));
  return lines.join('\n');
}
