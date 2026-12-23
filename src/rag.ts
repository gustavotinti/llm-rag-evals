import type { Bm25Retriever, Hit } from './retriever.ts';
import type { LlmProvider, Completion } from './llm.ts';

export const SYSTEM = [
  'You answer questions using ONLY the documents in the context.',
  'Cite every claim with the document id in square brackets, like [refunds].',
  "If the context does not contain the answer, reply exactly: I don't know based on the provided documents.",
].join(' ');

export const REFUSAL = "I don't know based on the provided documents.";

export interface RagAnswer {
  answer: string;
  citations: string[];
  retrieved: Hit[];
  refused: boolean;
  completion: Completion | null;
  latencyMs: number;
}

export interface RagOptions {
  k?: number;
  /** Guardrail: below this retrieval score we refuse without calling the model. */
  minScore?: number;
}

export async function answer(question: string, retriever: Bm25Retriever, llm: LlmProvider, opts: RagOptions = {}): Promise<RagAnswer> {
  const started = performance.now();
  const k = opts.k ?? 3;
  const minScore = opts.minScore ?? 1.0;
  const retrieved = retriever.search(question, k).filter((h) => h.score >= minScore);

  if (retrieved.length === 0) {
    return { answer: REFUSAL, citations: [], retrieved, refused: true, completion: null, latencyMs: performance.now() - started };
  }

  const context = retrieved.map((h) => `[${h.doc.id}] ${h.doc.text}`).join('\n');
  const completion = await llm.complete(SYSTEM, `Context:\n${context}\n\nQuestion: ${question}`);
  const allowed = new Set(retrieved.map((h) => h.doc.id));
  // Only citations that point at retrieved docs count; invented ids are dropped
  // and show up in the eval as ungrounded.
  const cited = [...completion.text.matchAll(/\[([a-z0-9-]+)\]/gi)].map((m) => m[1]);
  return {
    answer: completion.text,
    citations: [...new Set(cited)].filter((c) => allowed.has(c)),
    retrieved,
    refused: completion.text.trim().startsWith("I don't know"),
    completion,
    latencyMs: performance.now() - started,
  };
}
