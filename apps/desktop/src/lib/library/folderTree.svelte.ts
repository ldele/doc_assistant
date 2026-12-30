// The Library sidebar's unfolded folders (ROADMAP 133). What the arrows were set to is kept on this
// computer, like the sidebar's width; the rules are `folderTree.ts`.

import { type HandFolds, pressArrow, readFolds } from './folderTree'

const KEY = 'libraryFolds'

function stored(): string | null {
  try {
    return localStorage.getItem(KEY)
  } catch {
    return null
  }
}

export const folderTree = $state({
  hand: readFolds(stored()) as HandFolds,
  /** The folder the open paper was opened from, which unfolds for it. Null when it was opened from
   *  a search, a chat or another list: those unfold nothing. Read only while a paper is open. */
  from: null as string | null,
})

/** `from` as it counts now: null with no paper open. */
export function pressFolderArrow(id: string, from: string | null): void {
  folderTree.hand = pressArrow($state.snapshot(folderTree.hand), id, from)
  try {
    localStorage.setItem(KEY, JSON.stringify(folderTree.hand))
  } catch {
    /* ignore: the folders just start as they are by themselves */
  }
}
