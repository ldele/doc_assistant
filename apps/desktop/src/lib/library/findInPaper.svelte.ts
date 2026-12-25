// The sidebar's search with a paper open: what the engine found in it, asked as the words change,
// and the line the reader pressed, which the source pane opens on. The rules are `findInPaper.ts`.

import { untrack } from 'svelte'

import { findInDocument } from '../core/api/needsALook'
import type { DocumentFind, FoundLine } from '../core/types/findInDocument'
import { MAX_WORDS } from './findInPaper'

/** A press of a key is not a question: ask once the typing pauses. An answer takes a few ms. */
const PAUSE_MS = 120

export const paperFind = $state({
  /** The words `answer` is about. */
  words: '',
  answer: null as DocumentFind | null,
  failed: false,
  /** The line pressed; `nonce` lets the same one be asked for twice. */
  place: null as { docId: string; line: FoundLine; nonce: number } | null,
})

let nonce = 0

export function showLine(docId: string, line: FoundLine): void {
  paperFind.place = { docId, line, nonce: ++nonce }
}

/** Follow the open paper and the words typed. Called once from App's script (`$effect`). */
export function useFindInPaper(docId: () => string | null, words: () => string, ready: () => boolean): void {
  let token = 0
  const wanted = $derived(words().trim().slice(0, MAX_WORDS))
  $effect(() => {
    const id = docId()
    const asked = wanted
    const mine = ++token
    untrack(() => {
      paperFind.place = null
      if (paperFind.answer?.document_id !== id || asked === '') paperFind.answer = null
      paperFind.failed = false
    })
    if (id === null || asked === '' || !ready()) return
    const timer = setTimeout(() => {
      void findInDocument(id, asked)
        .then((answer) => {
          if (mine !== token) return
          paperFind.words = asked
          paperFind.answer = answer
        })
        .catch(() => {
          if (mine === token) paperFind.failed = true
        })
    }, PAUSE_MS)
    return () => clearTimeout(timer)
  })
}
