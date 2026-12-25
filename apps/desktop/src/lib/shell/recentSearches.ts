// The last searches made in the search window, newest first, for picking one again.
//
// Kept in the window's own storage (`localStorage`, per user, on this computer) like its other
// preferences, never sent to the engine or written into the library. One search, however it was
// capitalised, is one entry. Pure apart from the storage it is handed, so `npm test` reaches it.

import type { SnapshotStorage } from '../core/lastSession'

export const KEPT = 5
/** Shorter than this is a search barely begun. */
const MIN_CHARS = 2
/** A pasted page is not a search to list. */
const MAX_CHARS = 200
const KEY = 'recentSearches'

const same = (a: string, b: string): boolean => a.toLowerCase() === b.toLowerCase()

/** `list` with `query` at its head. */
export function withSearch(list: readonly string[], query: string): string[] {
  const q = query.trim().replace(/\s+/g, ' ')
  if (q.length < MIN_CHARS || q.length > MAX_CHARS) return [...list]
  return [q, ...list.filter((x) => !same(x, q))].slice(0, KEPT)
}

export function withoutSearch(list: readonly string[], query: string): string[] {
  return list.filter((x) => !same(x, query))
}

/** The kept list, or an empty one when nothing usable is stored. */
export function loadSearches(storage: SnapshotStorage | null): string[] {
  try {
    const v: unknown = JSON.parse(storage?.getItem(KEY) ?? '[]')
    if (!Array.isArray(v)) return []
    return v.filter((x): x is string => typeof x === 'string' && x !== '').slice(0, KEPT)
  } catch {
    return []
  }
}

/** Never throws: a full or closed store means the list lasts until the window closes. */
export function saveSearches(storage: SnapshotStorage | null, list: readonly string[]): void {
  try {
    if (list.length > 0) storage?.setItem(KEY, JSON.stringify(list))
    else storage?.removeItem(KEY)
  } catch {
    /* ignore: the list just won't persist */
  }
}
