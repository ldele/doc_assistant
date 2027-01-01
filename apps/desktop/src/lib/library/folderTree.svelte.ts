// The Library sidebar's unfolded folders (ROADMAP 133), kept on this computer like the sidebar's
// width; the rules are `folderTree.ts`.

import { type Folds, openedFrom, pressArrow, readFolds } from './folderTree'

const KEY = 'libraryFolds'

function stored(): string | null {
  try {
    return localStorage.getItem(KEY)
  } catch {
    return null
  }
}

export const folderTree = $state({ folds: readFolds(stored()) as Folds })

function keep(next: Folds): void {
  folderTree.folds = next
  try {
    localStorage.setItem(KEY, JSON.stringify(next))
  } catch {
    /* ignore: the folders start folded next time */
  }
}

export function pressFolderArrow(id: string): void {
  keep(pressArrow($state.snapshot(folderTree.folds), id))
}

/** A paper was opened from a list of this folder; null for a list of the whole library. */
export function unfoldFor(id: string | null): void {
  keep(openedFrom($state.snapshot(folderTree.folds), id))
}
