// The search window's own state: the last searches, and what the engine found for the words in the
// box: inside the chats, and the documents closest in meaning when that is switched on. The box itself and whether the window is open stay in `shell.svelte.ts`;
// the lists it matches by title are App's.
//
// A `.svelte.ts` rune module over two pure ones: `recentSearches.ts` and `asked.ts`.

import { closestDocuments, searchInsideChats } from '../core/api'
import { windowStorage } from '../core/lastSession'
import type { ChatSearch, CloseDocument } from '../core/types'
import { type Asked, createAsker } from './asked'
import { loadSearches, saveSearches, withSearch, withoutSearch } from './recentSearches'
import { shell } from './shell.svelte'

export const searchWindow = $state({
  recent: loadSearches(windowStorage()),
  inside: { state: 'idle' } as Asked<ChatSearch>,
  /** Rank documents by meaning instead of matching the words typed. Off at every start of the app:
   *  the literal search is the default. */
  byMeaning: false,
  close: { state: 'idle' } as Asked<CloseDocument[]>,
})

const insideChats = createAsker(searchInsideChats, (asked) => (searchWindow.inside = asked))
const closeDocuments = createAsker(closestDocuments, (asked) => (searchWindow.close = asked))

/** Fewer letters than this match nearly every chat, so the engine is not asked (its own bound). */
const MIN_CHARS = 2

function setRecent(list: string[]): void {
  searchWindow.recent = list
  saveSearches(windowStorage(), list)
}

/** Keep what is in the box: called when a result is opened or the window is closed. */
export function rememberSearch(): void {
  setRecent(withSearch(searchWindow.recent, shell.searchQuery))
}
export function removeSearch(text: string): void {
  setRecent(withoutSearch(searchWindow.recent, text))
}
export function removeAllSearches(): void {
  setRecent([])
}

/** Ask again for what failed. */
export function askAgain(): void {
  const text = shell.searchQuery.trim()
  if (searchWindow.inside.state === 'failed') insideChats.ask(text, true)
  if (searchWindow.close.state === 'failed') closeDocuments.ask(text, true)
}

/** Ask the engine as the words change. Called once from App's script (`$effect` needs its context). */
export function useAskedSearches(engineReady: () => boolean): void {
  const wanted = $derived(shell.searchOpen && engineReady() ? shell.searchQuery.trim() : '')
  $effect(() => {
    if (wanted.length >= MIN_CHARS) insideChats.ask(wanted)
    else insideChats.drop()
  })
  $effect(() => {
    if (searchWindow.byMeaning && wanted.length >= MIN_CHARS) closeDocuments.ask(wanted)
    else closeDocuments.drop()
  })
}
