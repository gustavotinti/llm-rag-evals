// Keyword retriever (BM25). Small on purpose: the point of this repo is the
// evaluation loop around retrieval, not the vector database.

export interface Doc {
  id: string;
  title: string;
  text: string;
}

export interface Hit {
  doc: Doc;
  score: number;
}

const STOP = new Set(['a', 'an', 'the', 'is', 'are', 'of', 'to', 'in', 'on', 'for', 'and', 'or', 'how', 'what', 'do', 'does', 'i', 'my', 'can', 'with', 'it', 'be', 'by', 'at', 'when', 'which', 'who']);

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length > 1 && !STOP.has(t));
}

export class Bm25Retriever {
  private readonly docs: Doc[];
  private readonly tf: Map<string, number>[];
  private readonly df = new Map<string, number>();
  private readonly lengths: number[];
  private readonly avgLen: number;
  private readonly k1: number;
  private readonly b: number;

  constructor(docs: Doc[], k1 = 1.4, b = 0.75) {
    this.docs = docs;
    this.k1 = k1;
    this.b = b;
    this.tf = docs.map((d) => {
      const m = new Map<string, number>();
      for (const t of tokenize(`${d.title} ${d.text}`)) m.set(t, (m.get(t) ?? 0) + 1);
      return m;
    });
    this.lengths = this.tf.map((m) => [...m.values()].reduce((a, c) => a + c, 0));
    this.avgLen = this.lengths.reduce((a, c) => a + c, 0) / Math.max(1, docs.length);
    for (const m of this.tf) for (const t of m.keys()) this.df.set(t, (this.df.get(t) ?? 0) + 1);
  }

  search(query: string, k = 3): Hit[] {
    const terms = tokenize(query);
    const n = this.docs.length;
    const hits = this.docs.map((doc, i) => {
      let score = 0;
      for (const t of terms) {
        const f = this.tf[i].get(t) ?? 0;
        if (!f) continue;
        const df = this.df.get(t) ?? 0;
        const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
        score += idf * ((f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + (this.b * this.lengths[i]) / this.avgLen)));
      }
      return { doc, score };
    });
    return hits.filter((h) => h.score > 0).sort((a, b) => b.score - a.score).slice(0, k);
  }
}
