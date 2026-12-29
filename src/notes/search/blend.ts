/**
 * Blends the word search with the search by meaning (src-tauri/src/embeddings.rs). Words are exact
 * about names and rare terms; meaning finds what was written in other words. Their scores can't be
 * compared, so only the places in the two lists count (reciprocal rank fusion).
 */

/** A note near a query in meaning. */
export interface NearNote {
  path: string;
  /** Cosine similarity of its best-matching section, -1 to 1. */
  score: number;
  /** The line of the note that section starts on, from 0. */
  line: number;
}

/** Similarity under which a note has nothing to do with the query. Tuned for all-MiniLM-L6-v2. */
const MIN_SIMILARITY = 0.3;
const MAX_NEAR = 10;
/** The usual constant: how little the very first places count over the ones after them. */
const RANK_OFFSET = 60;

/** The notes near enough to be results, nearest first. */
export function nearest(notes: readonly NearNote[]): NearNote[] {
  return notes
    .filter((n) => n.score >= MIN_SIMILARITY)
    .sort((a, b) => b.score - a.score || a.path.localeCompare(b.path))
    .slice(0, MAX_NEAR);
}

/** Two ranked lists as one, best first. What is high in both comes before what is high in one; the first list wins a tie. */
export function blend(first: readonly string[], second: readonly string[]): string[] {
  const scores = new Map<string, number>();
  for (const list of [first, second]) {
    list.forEach((path, i) => scores.set(path, (scores.get(path) ?? 0) + 1 / (RANK_OFFSET + i + 1)));
  }
  return [...scores].sort((a, b) => b[1] - a[1]).map(([path]) => path);
}
