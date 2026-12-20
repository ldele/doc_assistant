// Where the reader was in each scrolling list, for THIS app session.
//
// A tab change takes the whole screen down and puts it up again, and opening a document takes its
// list down, so the browser forgets how far each one was scrolled. This remembers it under a key
// the screen chooses: a folder in one layout (`libraryKey`), or one chat (`chatKey`).
//
// Session-scoped on purpose, like `library/chunkmemory.ts`: a fresh launch starts at the top. One
// number per list the reader scrolled, so it needs no eviction.

const places = new Map<string, number>()

/** The end of the list, wherever that is by the time the reader is back: a live answer grows. */
export const END = Infinity

export function rememberPlace(key: string, top: number): void {
  places.set(key, top)
}

/** How far down the reader left this list; `null` when it was never scrolled. */
export function placeOf(key: string): number | null {
  return places.get(key) ?? null
}

/** Open this list from its start next time. */
export function forgetPlace(key: string): void {
  places.delete(key)
}

/** A Library list: one folder (or type, or date) in one layout, in one order. */
export function libraryKey(kind: string, value: string, layout: string, sort: string): string {
  return JSON.stringify(['library', kind, value, layout, sort])
}

export function chatKey(sessionId: string): string {
  return JSON.stringify(['chat', sessionId])
}

/** Space left above the question a past chat opens at, so it does not touch the top edge. */
const ABOVE_QUESTION = 8

/**
 * Where a past chat opens the first time: at its latest question, not at the end of the answer.
 * A chat with one question opens at the very top, where its mode and folders are named too.
 * `tops` are its exchanges' distances from the top of the list, in order.
 */
export function openingPlace(tops: number[]): number {
  if (tops.length < 2) return 0
  return Math.max(0, tops[tops.length - 1] - ABOVE_QUESTION)
}
