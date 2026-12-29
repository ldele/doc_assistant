// Marking a paper's reference list (ADR-077): the one mark under way. It starts from an *Edit* menu,
// a warning or *Needs a look*; `DocumentPage` opens *Source* where it asks, `SourceViewer` shows what
// can be pressed on the page it is on, and `MarkList` says the step and shows what was read. Nothing
// is kept before *Use this list*. The words are `marking.ts`.

import { getPageEntries, keepReferenceList, tryReferenceList } from '../core/api/referenceList'
import type { EntrySpot, PageEntries, PagePress, TriedList } from '../core/types/referenceList'

export type MarkStep = 'first' | 'last' | 'review'

const idle = () => ({
  docId: null as string | null,
  step: 'first' as MarkStep,
  /** The page *Source* should turn to. A new `nonce` is a new request. */
  ask: null as { page: number; nonce: number } | null,
  /** What can be pressed on the page *Source* shows. */
  entries: null as PageEntries | null,
  first: null as EntrySpot | null,
  /** How many columns the page of the first entry was read in: the others are read the same way,
   *  so a press means the same on each. */
  columns: null as number | null,
  /** The two places as they were pressed. A reading moves each onto the entry it falls in, which
   *  depends on the columns: another number of columns starts from these, never from the last reading. */
  pressed: null as { first: PagePress; last: PagePress } | null,
  tried: null as TriedList | null,
  busy: false,
  error: null as string | null,
})

export const marking = $state(idle())

let nonce = 0
let token = 0
let pageToken = 0

const said = (e: unknown): string => (e instanceof Error ? e.message : String(e))

/** *Mark the list…*, and *Mark it again*: from the page the list seems to start on. */
export async function startMarking(docId: string): Promise<void> {
  Object.assign(marking, idle(), { docId, busy: true })
  const mine = ++token
  try {
    const found = await getPageEntries(docId, null, null)
    if (mine !== token) return
    marking.entries = found
    turnTo(found.page)
  } catch (e) {
    if (mine === token) marking.error = said(e)
  } finally {
    if (mine === token) marking.busy = false
  }
}

export function stopMarking(): void {
  token++
  pageToken++
  Object.assign(marking, idle())
}

export function turnTo(page: number): void {
  marking.ask = { page, nonce: ++nonce }
}

/** The entries of the page *Source* turned to. */
export async function readPage(page: number): Promise<void> {
  const docId = marking.docId
  if (docId === null || marking.entries?.page === page) return
  const mine = ++pageToken
  marking.entries = null
  marking.error = null
  try {
    const found = await getPageEntries(docId, page, marking.columns)
    if (mine === pageToken) marking.entries = found
  } catch (e) {
    if (mine === pageToken) marking.error = said(e)
  }
}

export async function pressEntry(spot: EntrySpot): Promise<void> {
  if (marking.busy) return
  marking.error = null
  if (marking.step === 'first') {
    marking.columns = marking.entries?.columns ?? null
    marking.first = spot
    marking.step = 'last'
  } else if (marking.step === 'last' && marking.first) {
    marking.pressed = { first: marking.first.press, last: spot.press }
    await read(marking.columns)
  }
}

/** *Wrong count? Try another*: the same place, read in another number of columns. */
export async function readInColumns(columns: number): Promise<void> {
  if (!marking.busy) await read(columns)
}

async function read(columns: number | null): Promise<void> {
  const { docId, pressed } = marking
  if (docId === null || pressed === null) return
  const mine = ++token
  marking.busy = true
  marking.error = null
  try {
    const tried = await tryReferenceList(docId, pressed.first, pressed.last, columns)
    if (mine !== token) return
    marking.tried = tried
    marking.step = 'review'
  } catch (e) {
    if (mine === token) marking.error = said(e)
  } finally {
    if (mine === token) marking.busy = false
  }
}

/** *Choose the first again*. The page stays where it is. */
export function chooseFirstAgain(): void {
  marking.first = null
  marking.columns = null
  marking.step = 'first'
  marking.error = null
}

/** *Use this list*. True when it is kept, and then the mark under way is over. */
export async function keepList(): Promise<boolean> {
  const { docId, pressed, tried } = marking
  if (docId === null || pressed === null || tried === null || marking.busy) return false
  const mine = ++token
  marking.busy = true
  marking.error = null
  try {
    await keepReferenceList(docId, pressed.first, pressed.last, tried.columns)
    if (mine === token) stopMarking()
    return true
  } catch (e) {
    if (mine === token) {
      marking.error = said(e)
      marking.busy = false
    }
    return false
  }
}
