import { useDeferredValue, useEffect, useMemo, useState } from "react";
import { NoeticBridge } from "../../platform/noeticBridge";
import type { VaultEntry } from "../../platform/types";
import { nameOf } from "../paths";
import type { OpenFileOptions } from "../useNotes";
import type { NearNote } from "./blend";
import { noteIndex } from "./noteIndex";
import type { NoteHit } from "./noteIndex";

const MAX_FOLDERS = 6;
/** Results already shown follow the notes once typing pauses for this long. A new query never waits. */
const REFRESH_DELAY_MS = 400;

/** The search by meaning follows once typing pauses for this long. */
const MEANING_DELAY_MS = 150;
/** Shorter queries are the start of a word, which means nothing yet. */
const MIN_MEANING_CHARS = 3;

/** How to open what was found: at the match, unless only the name or folder matched. */
export const openOptions = (hit: NoteHit, query: string): OpenFileOptions =>
  hit.line !== undefined ? { line: hit.line } : hit.passage ? { find: query.trim() } : {};

const NONE: NearNote[] = [];

/** The notes near a query in meaning; none where the app has no model, as in a plain browser. */
function useNearNotes(query: string, workspace: string, hidden: boolean): NearNote[] {
  const [canSearch, setCanSearch] = useState(false);
  useEffect(() => void NoeticBridge.suggestionsAvailable().then(setCanSearch), []);
  const [found, setFound] = useState({ query: "", workspace: "", near: NONE });
  const typed = query.trim();
  const isWanted = canSearch && !hidden && typed.length >= MIN_MEANING_CHARS;
  useEffect(() => {
    if (!isWanted) return;
    let isCurrent = true;
    const timer = setTimeout(() => {
      NoeticBridge.searchByMeaning(workspace, typed)
        .catch((err) => {
          console.warn("Search by meaning:", err);
          return NONE;
        })
        .then((near) => isCurrent && setFound({ query: typed, workspace, near }));
    }, MEANING_DELAY_MS);
    return () => {
      isCurrent = false;
      clearTimeout(timer);
    };
  }, [isWanted, typed, workspace]);
  // While a query is typed on, what was found for its beginning stays, so results don't flicker.
  const applies = typed.length >= MIN_MEANING_CHARS && !!found.query && typed.startsWith(found.query);
  return applies && found.workspace === workspace ? found.near : NONE;
}

/**
 * What the notes search finds among the listed notes and folders, best first: by words at once, and
 * by meaning a moment later. `hidden`: the results are covered by a note, so they are only brought
 * up to date once they show again.
 */
export function useSearch(
  query: string,
  listed: VaultEntry[],
  workspace: string,
  hidden = false
): { folders: string[]; notes: NoteHit[] } {
  const [version, setVersion] = useState(noteIndex.version);
  useEffect(() => {
    if (hidden) return;
    const refresh = () => setVersion(noteIndex.version);
    refresh();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const unsubscribe = noteIndex.subscribe(() => {
      clearTimeout(timer);
      timer = setTimeout(refresh, REFRESH_DELAY_MS);
    });
    return () => {
      clearTimeout(timer);
      unsubscribe();
    };
  }, [hidden]);
  const wanted = useDeferredValue(query);
  const near = useNearNotes(wanted, workspace, hidden);
  return useMemo(() => {
    const typed = wanted.trim().toLowerCase();
    if (!typed) return { folders: [], notes: [] };
    const files = new Set(listed.filter((f) => !f.is_directory).map((f) => f.path));
    return {
      folders: listed
        .filter((f) => f.is_directory && nameOf(f.path).toLowerCase().includes(typed))
        .map((f) => f.path)
        .sort((a, b) => a.localeCompare(b))
        .slice(0, MAX_FOLDERS),
      notes: noteIndex.search(wanted, undefined, near).filter((hit) => files.has(hit.path)),
    };
    // `version`: the index changed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wanted, listed, near, version]);
}
