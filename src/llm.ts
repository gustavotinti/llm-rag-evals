// Provider-agnostic LLM interface. The mock provider is deterministic so the
// eval suite runs in CI with no key; real providers plug in behind the same
// interface and the same eval set measures them.

export interface Completion {
  text: string;
  inputTokens: number;
  outputTokens: number;
  model: string;
}

export interface LlmProvider {
  readonly name: string;
  /** USD per 1M tokens, used for the cost column of the eval report. */
  readonly price: { input: number; output: number };
  complete(system: string, user: string): Promise<Completion>;
}

export const approxTokens = (s: string): number => Math.ceil(s.length / 4);

/**
 * Extractive mock: answers with the context sentence that best overlaps the
 * question, keeping its [doc-id] citation. Says it does not know when the
 * context is empty, which is exactly the behaviour the guardrail eval checks.
 */
export class MockProvider implements LlmProvider {
  readonly name = 'mock-extractive';
  readonly price = { input: 0, output: 0 };

  async complete(system: string, user: string): Promise<Completion> {
    const question = (user.match(/Question:\s*(.*)/i)?.[1] ?? '').toLowerCase();
    const qTerms = new Set(question.split(/[^a-z0-9]+/).filter((t) => t.length > 3));
    const sentences: { cite: string; s: string }[] = [];
    // Only the context is evidence. The question line must never be quoted back.
    const context = user.split(/\n\s*Question:/i)[0].replace(/^Context:\s*/i, '');
    for (const block of context.split(/\n(?=\[)/)) {
      const cite = block.match(/^\[([^\]]+)\]/)?.[1];
      if (!cite) continue;
      for (const s of block.replace(/^\[[^\]]+\]\s*/, '').split(/(?<=\.)\s+/)) sentences.push({ cite, s: s.trim() });
    }
    let best = { score: 0, text: '' };
    for (const { cite, s } of sentences) {
      const score = s.toLowerCase().split(/[^a-z0-9]+/).filter((t) => qTerms.has(t)).length;
      if (score > best.score) best = { score, text: `${s} [${cite}]` };
    }
    // One shared word is a coincidence, two is evidence.
    const text = best.score >= 2 ? best.text : "I don't know based on the provided documents.";
    return { text, inputTokens: approxTokens(system + user), outputTokens: approxTokens(text), model: this.name };
  }
}

/** Gemini over plain fetch. Used only when GEMINI_API_KEY is set. */
export class GeminiProvider implements LlmProvider {
  readonly name: string;
  readonly price = { input: 0.1, output: 0.4 };
  private readonly apiKey: string;

  constructor(apiKey: string, model = 'gemini-flash-latest') {
    this.apiKey = apiKey;
    this.name = model;
  }

  async complete(system: string, user: string): Promise<Completion> {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${this.name}:generateContent?key=${this.apiKey}`;
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: system }] },
        contents: [{ role: 'user', parts: [{ text: user }] }],
        generationConfig: { temperature: 0 },
      }),
    });
    if (!res.ok) throw new Error(`gemini ${res.status}: ${await res.text()}`);
    const json = (await res.json()) as any;
    const text: string = json.candidates?.[0]?.content?.parts?.map((p: any) => p.text).join('') ?? '';
    const usage = json.usageMetadata ?? {};
    return {
      text,
      inputTokens: usage.promptTokenCount ?? approxTokens(system + user),
      outputTokens: usage.candidatesTokenCount ?? approxTokens(text),
      model: this.name,
    };
  }
}
