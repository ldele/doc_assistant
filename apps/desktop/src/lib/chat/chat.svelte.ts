// Live chat-turn state (the answer path) + the two DOM refs the composer and transcript need.
//
// A `.svelte.ts` rune module. This is the domain step 4 flagged as most coupled, so the split is
// deliberately narrow: **state and the DOM-mechanics helpers live here; orchestration stays in
// App.svelte.** `send` needs the folder scope, `newConversation`/`resumeConversation`/`doExport`
// read and write conversation-view state (`viewing`, `viewedConvo`, `resumedHistory`) — all of
// which span domains, so they stay where that coupling is visible.
//
// The DOM refs are here rather than in the pane because *both* sides need them: `Chat` binds
// them, and App's own handlers (`newConversation`, `resumeConversation`) still call
// `chat.taEl?.focus()`. Keeping them module-level is what let the pane be extracted at all.

import { prepareSearch } from '../core/api'
import type { CompareResult, RagOverrides } from '../core/types'
import { END, chatKey, openingPlace, placeOf, rememberPlace } from '../shell/places'
import type { Queued } from './queue'
import type { TurnState } from './turn'

export function freshSessionId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

export const chat = $state({
  /** The sidebar's "current" marker and the citation-source derivation read this, so a fresh id
   *  from ↻ New must trigger updates. */
  sessionId: freshSessionId(),
  turns: [] as TurnState[],
  input: '',
  /** An answer is being written: a question sent now is queued. */
  sending: false,
  /** Sent meanwhile: they go one by one when the answer ends (App's effect, lib/chat/queue.ts). */
  queue: [] as Queued[],
  /** The last question failed, so the queue waits for the reader. */
  paused: false,
  /** Sent before the engine could answer (the library still opening): the question stays in the
   *  box and goes by itself once the engine is ready (App's `useWaitingQuestion`, lib/chat/waiting.ts). */
  waiting: false,

  /** ADR-010: the RAG-sandbox overrides for this app session. In-memory only — a fresh launch
   *  always starts from {} (locked defaults), never persisted to disk. */
  overrides: {} as RagOverrides,

  /** A/B-compare (U6): a per-turn retrieval diff. $0 — retrieval only, no answer generation.
   *  An ephemeral card, not a chat turn. */
  compareResult: null as CompareResult | null,
  compareEl: null as HTMLElement | null,
  compareFailed: false,
  comparing: false,

  /** Which citation panel is open — keyed by a turn *key* (a live turn's id as a string, or a
   *  past turn's record_id) so a click resolves against the right turn in either mode. `ns`, when
   *  a claim was clicked, is every passage it cites, in its order; `n` is the first of them. */
  activeCitation: null as { turnKey: string; n: number; ns?: number[] } | null,
  /** The claim whose passage is open (A8b): drawn darker. Same turn keys as `activeCitation`. */
  activeClaim: null as { turnKey: string; n: number } | null,

  // DOM refs, bound by Chat.
  convoEl: null as HTMLElement | null,
  taEl: null as HTMLTextAreaElement | null,
})

/** Monotonic turn id. Deliberately not reactive — nothing renders it; it only mints keys. */
let nextId = 0
export function nextTurnId(): number {
  return nextId++
}
export function resetTurnIds(): void {
  nextId = 0
}

/** Follow a streaming answer only while the reader is already at the bottom, so a long response
 *  never yanks them away from something they scrolled up to re-read. Not reactive: it is read
 *  inside the autoscroll effect, and making it $state would re-trigger that effect on every
 *  scroll event. */
let pinned = true
export function setPinned(v: boolean): void {
  pinned = v
}

/** The chat on screen, as `places.ts` keys it, and whether it is a past one. Set by the hook. */
let shownKey = ''
let shownPast = false

// A reader who has scrolled up to re-read is no longer pinned; snap back on once they return to
// the bottom (small slack so it engages just before the exact edge). Either way the place is
// remembered, for the next time this chat is on screen.
export function onConvoScroll(): void {
  const el = chat.convoEl
  if (!el) return
  if (shownPast) {
    rememberPlace(shownKey, el.scrollTop)
    return
  }
  pinned = el.scrollHeight - el.scrollTop - el.clientHeight < 80
  rememberPlace(shownKey, pinned ? END : el.scrollTop)
}

// Grow the composer with its content up to a cap, then let it scroll. Reset to the base height
// after a send (measuring `scrollHeight` on empty content would keep the tall size).
export function autogrow(): void {
  if (!chat.taEl) return
  chat.taEl.style.height = 'auto'
  chat.taEl.style.height = `${Math.min(chat.taEl.scrollHeight, 160)}px`
}
export function resetComposer(): void {
  if (chat.taEl) chat.taEl.style.height = 'auto'
}

/** Put a chat that just came on screen where the reader left it. */
function openAtPlace(el: HTMLElement, past: boolean): void {
  const left = placeOf(shownKey)
  if (past) {
    const top = el.getBoundingClientRect().top - el.scrollTop
    const turns = [...el.querySelectorAll('[data-exchange]')]
    el.scrollTop = left ?? openingPlace(turns.map((t) => t.getBoundingClientRect().top - top))
  } else if (left !== null && left !== END) {
    pinned = false
    el.scrollTop = left
  }
}

/** Ask the engine to get its search ready as each question is begun: the model that ranks passages
 *  takes seconds to load, and is not in memory after a launch or an indexing. Asked once a question,
 *  because the engine knows whether it is loaded. Called once from App's script, like the hook below. */
export function useSearchReady(open: () => boolean): void {
  const drafting = $derived(chat.input.trim() !== '')
  $effect(() => {
    // Nothing to tell the reader if it fails: the question then loads it, as before.
    if (drafting && open()) void prepareSearch().catch(() => {})
  })
}

// Where the transcript stands: each chat opens where the reader left it, a past chat not yet read
// this session opens at its latest question, and the live chat keeps the newest content in view as
// tokens stream in or a turn is added, but only while the reader is pinned to the bottom.
//
// The arguments are getters, not values: both are conversation-view state owned by App, and the
// effects must re-run when they change. `continuing` is true when the live chat shows a past one's
// exchanges above it; without them or a turn of its own, the pane holds the start screen, which is
// read from the top. Called once from App's script: `$effect` needs an active effect context and
// cannot run at module top level.
export function useChatScroll(viewing: () => string | null, continuing: () => boolean): void {
  $effect(() => {
    const el = chat.convoEl
    const past = viewing()
    shownKey = chatKey(past ?? chat.sessionId)
    shownPast = past !== null
    if (el) openAtPlace(el, shownPast)
  })
  $effect(() => {
    const last = chat.turns[chat.turns.length - 1]
    void last?.answer
    void last?.step // its line and the documents found take room too
    // So do a stopped or failed answer's note and *Resend*, and a queue takes room from the pane.
    void [last?.error, last?.stopped && last.result, chat.queue.length]
    const started = chat.turns.length > 0 || continuing()
    if (started && viewing() === null && pinned && chat.convoEl) {
      chat.convoEl.scrollTop = chat.convoEl.scrollHeight
    }
  })
}
