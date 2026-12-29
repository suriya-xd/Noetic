import { stripMarkdownMarkers } from "../../canvas/plainText";
import { bestPassage, matchesIn, passagesIn } from "./textSearch";
import type { Range } from "./textSearch";

export interface Excerpt {
  text: string;
  /** Offsets in `text`. */
  matches: Range[];
}

const BEFORE_MATCH = 50;
const MAX_CHARS = 160;

/** The passage of a text that fits the query best, short and without Markdown; null when none does. */
export function excerptOf(text: string, query: string): Excerpt | null {
  const best = bestPassage(text, query);
  return best && shorten(text, best, query);
}

/** The passage at a line (from 0), or the first one after it; null when there is none. */
export function excerptAt(text: string, line: number, query: string): Excerpt | null {
  const start = text.split("\n").slice(0, line).join("\n").length;
  const passage = passagesIn(text).find((p) => p.to > start);
  if (!passage) return null;
  // The passage can begin above the line.
  const from = Math.max(passage.from, line > 0 ? start + 1 : 0);
  return from < passage.to ? shorten(text, { from, to: passage.to }, query) : null;
}

function shorten(text: string, best: Range, query: string): Excerpt {
  const lines = text.slice(best.from, best.to).split("\n");
  const joined = (list: string[]) => list.map((l) => l.trim()).filter(Boolean).join(" ");
  let shown = joined(lines.map(stripMarkdownMarkers));
  // The match can be in what was taken out, such as a link's address.
  if (!shown || (!matchesIn(shown, query).length && matchesIn(joined(lines), query).length)) shown = joined(lines);
  const first = matchesIn(shown, query)[0] ?? { from: 0, to: 0 };

  let from = 0;
  if (shown.length > MAX_CHARS && first.from > BEFORE_MATCH) {
    const space = shown.indexOf(" ", first.from - BEFORE_MATCH);
    from = space >= 0 && space < first.from ? space + 1 : first.from;
  }
  let to = shown.length;
  if (to - from > MAX_CHARS) {
    const space = shown.lastIndexOf(" ", from + MAX_CHARS);
    to = space > first.to ? space : Math.max(from + MAX_CHARS, first.to);
  }
  const cut = `${from > 0 ? "…" : ""}${shown.slice(from, to)}${to < shown.length ? "…" : ""}`;
  return { text: cut, matches: matchesIn(cut, query) };
}
