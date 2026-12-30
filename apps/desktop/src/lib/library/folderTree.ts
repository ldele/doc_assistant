// The folders of the Library's sidebar, unfolded to their documents (ROADMAP 133): which are
// unfolded, and which rows an unfolded one shows. The state is `folderTree.svelte.ts`.

import type { LibraryDocument } from '../core/types'
import type { LibraryCollection } from './library'

/** The folders a person folded or unfolded with the arrow, by id. One not in here follows the
 *  paper: unfolded while a paper opened from it is on screen. */
export type HandFolds = Readonly<Record<string, boolean>>

/** `from` is the folder the open paper was opened from; null with no paper open. */
export function isUnfolded(hand: HandFolds, id: string, from: string | null): boolean {
  return hand[id] ?? id === from
}

/** The arrow was pressed. Only what differs from following the paper is kept, so a folder put back
 *  as it would be by itself follows the paper again. */
export function pressArrow(hand: HandFolds, id: string, from: string | null): HandFolds {
  const next = !isUnfolded(hand, id, from)
  const { [id]: _, ...rest } = hand
  return next === (id === from) ? rest : { ...rest, [id]: next }
}

/** What was kept from the last session; anything unreadable is nothing. */
export function readFolds(stored: string | null): HandFolds {
  try {
    const got: unknown = JSON.parse(stored ?? '{}')
    if (typeof got !== 'object' || got === null || Array.isArray(got)) return {}
    return Object.fromEntries(Object.entries(got).filter(([, v]) => typeof v === 'boolean'))
  } catch {
    return {}
  }
}

/** The folder a list belongs to: a folder's documents, or one of the lists made over a folder. */
export function folderOf(c: LibraryCollection): string | null {
  if (c.kind === 'folder') return c.value
  return 'folder' in c ? c.folder : null
}

/** A folder of up to this many documents shows them all. */
export const WHOLE_FOLDER = 10
/** A larger one shows this many, then *Show all*. */
export const LARGE_FOLDER_ROWS = 6

/** The rows of an unfolded folder, whose documents come in the list's order. In a large folder the
 *  open paper stands first and the ones after it follow, round to the start: pressing the next row
 *  goes through the whole folder. */
export function folderRows(
  ordered: readonly LibraryDocument[],
  paperId: string | null,
): { rows: LibraryDocument[]; all: boolean } {
  if (ordered.length <= WHOLE_FOLDER) return { rows: [...ordered], all: true }
  const at = Math.max(0, ordered.findIndex((d) => d.id === paperId))
  const rows = Array.from({ length: LARGE_FOLDER_ROWS }, (_, i) => ordered[(at + i) % ordered.length])
  return { rows, all: false }
}
