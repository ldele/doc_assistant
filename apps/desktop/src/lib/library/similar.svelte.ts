// The sidebar's *Similar papers* (ADR-080): whose list it is, the list, and how the block is folded.
// The rules are `similar.ts`. Folding is kept on this computer, like the folders'.

import { getSimilarPapers } from '../core/api'
import type { SimilarPapers } from '../core/types'
import { NOBODY, type Whose, nowOpen, openedElsewhere, pressedInList } from './similar'

const KEY = 'similarFolded'
/** How long to wait before asking again while the documents are being compared. */
const AGAIN_MS = 1500

function storedFold(): boolean {
  try {
    return localStorage.getItem(KEY) === 'true'
  } catch {
    return false
  }
}

export const similar = $state({
  whose: NOBODY as Whose,
  /** The list on screen, and the paper it is for: the one before, until the next one arrives. */
  shown: null as { of: string; list: SimilarPapers } | null,
  failed: false,
  folded: storedFold(),
  /** The nearest others are unfolded, for this list. */
  more: false,
})

function setWhose(next: Whose): void {
  if (next.of !== similar.whose.of) similar.more = false
  similar.whose = next
}

export function similarPressed(id: string): void {
  setWhose(pressedInList($state.snapshot(similar.whose) as Whose, id))
}

export function similarOpenedElsewhere(id: string): void {
  setWhose(openedElsewhere($state.snapshot(similar.whose) as Whose, id))
}

export function similarNowOpen(id: string): void {
  setWhose(nowOpen($state.snapshot(similar.whose) as Whose, id))
}

export function foldSimilar(): void {
  similar.folded = !similar.folded
  try {
    localStorage.setItem(KEY, String(similar.folded))
  } catch {
    /* ignore: the block starts unfolded next time */
  }
}

/** Read the list of this paper, again while it is being made. Returns what stops it. */
export function readSimilar(of: string): () => void {
  let stopped = false
  let timer: ReturnType<typeof setTimeout> | undefined
  async function read(): Promise<void> {
    try {
      const list = await getSimilarPapers(of)
      if (stopped) return
      similar.shown = { of, list }
      similar.failed = false
      if (list.state === 'working') timer = setTimeout(() => void read(), AGAIN_MS)
    } catch {
      if (stopped) return
      similar.shown = null
      similar.failed = true
    }
  }
  void read()
  return () => {
    stopped = true
    clearTimeout(timer)
  }
}
