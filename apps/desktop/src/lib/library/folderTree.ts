// The folders of the Library's sidebar, unfolded to their documents (ROADMAP 133): which are
// unfolded. The state is `folderTree.svelte.ts`; the rows are
// `shell/FolderPapers.svelte`. Nothing folds, unfolds or moves by itself but one thing: a folder
// nobody touched unfolds when a paper is opened from it, and then stays unfolded.

import type { LibraryCollection } from './library'

/** Folder id → unfolded or folded. A folder not in here is folded, and was never touched. */
export type Folds = Readonly<Record<string, boolean>>

export function isUnfolded(folds: Folds, id: string): boolean {
  return folds[id] === true
}

export function pressArrow(folds: Folds, id: string): Folds {
  return { ...folds, [id]: !isUnfolded(folds, id) }
}

/** A paper was opened from this folder: it unfolds, unless a person folded it. */
export function openedFrom(folds: Folds, id: string | null): Folds {
  return id === null || id in folds ? folds : { ...folds, [id]: true }
}

/** What was kept from the last session; anything unreadable is nothing. */
export function readFolds(stored: string | null): Folds {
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
