// *Needs a look* (ROADMAP 127): which papers a person should look at, asked beside the document
// list whenever that list is read, never as tiles are drawn. What is called fine stays on screen
// with an *Undo* until the list is asked for again. The words and counts are `needsALook.ts`.

import { getNeedsALook, readOlderAgain, settleLook } from '../core/api/needsALook'
import { getDocumentRerun } from '../core/api'
import { noteIngestStarted } from '../core/ingest.svelte'
import type { FieldCheck, LookedDocument, LookFinding, NeedsALook } from '../core/types/needsALook'
import { openEditMetadata } from './documents.svelte'
import { lookKey, looksLeft, offerShown, type Settled } from './needsALook'
import { startMarking } from './marking.svelte'
import { showOnPage } from './pageJump.svelte'
import { openRerunReport } from './reingest.svelte'

const NOT_NOW = 'olderPapersNotNow'

function storedNotNow(): string | null {
  try {
    return localStorage.getItem(NOT_NOW)
  } catch {
    return null
  }
}

export const looks = $state({
  documents: [] as LookedDocument[],
  /** The titles, authors and years to check, by paper. */
  metadata: [] as NeedsALook['metadata'],
  older: 0,
  offer: null as string | null,
  notNow: storedNotNow(),
  /** Findings called fine since the list was last read (`lookKey`). */
  fine: new Set<string>() as ReadonlySet<string>,
  /** The older papers are being put in the indexing list. */
  asking: false,
  error: null as string | null,
})

export function looksCount(): number {
  return looksLeft(looks.documents, looks.fine)
}

/** What is left to check in one paper's metadata. */
export function checksOf(documentId: string): FieldCheck[] {
  const fields = looks.metadata.find((m) => m.document_id === documentId)?.fields ?? []
  return fields.filter((f) => !looks.fine.has(lookKey(documentId, f)))
}

export function olderOffered(): boolean {
  return offerShown(looks.older, looks.offer, looks.notNow)
}

let token = 0

/** Ask again. A failure keeps what is on screen. */
export async function refreshLooks(): Promise<void> {
  const mine = ++token
  try {
    const got = await getNeedsALook()
    if (mine !== token) return
    looks.documents = got.documents
    looks.metadata = got.metadata
    looks.older = got.older
    looks.offer = got.offer
    looks.fine = new Set()
  } catch {
    // keep the prior list
  }
}

/** *It's fine*, or its *Undo*. Shown at once, and put back when the engine did not take it. */
export async function sayFine(documentId: string, f: Settled, fine: boolean): Promise<void> {
  const key = lookKey(documentId, f)
  const before = looks.fine
  const next = new Set(before)
  if (fine) next.add(key)
  else next.delete(key)
  looks.fine = next
  looks.error = null
  try {
    await settleLook(documentId, f, fine)
  } catch (e) {
    looks.fine = before
    looks.error = e instanceof Error ? e.message : String(e)
  }
}

export function olderNotNow(): void {
  looks.notNow = looks.offer
  try {
    if (looks.offer !== null) localStorage.setItem(NOT_NOW, looks.offer)
  } catch {
    // It is offered again at the next start.
  }
}

/** *Read them again*: they join the indexing list, which the status bar and its screen follow. */
export async function readOlder(): Promise<void> {
  if (looks.asking) return
  looks.asking = true
  looks.error = null
  try {
    const total = await readOlderAgain()
    looks.older = 0
    if (total > 0) noteIngestStarted()
  } catch (e) {
    looks.error = e instanceof Error ? e.message : String(e)
  } finally {
    looks.asking = false
  }
}

/** The button beside a finding. `open` shows the paper's page, for what is settled there. */
export async function settleBy(
  documentId: string,
  name: string,
  f: LookFinding,
  open: (id: string) => void,
): Promise<void> {
  if (f.action === 'metadata') openEditMetadata(documentId)
  else if (f.action === 'pages') {
    open(documentId)
    showOnPage({ docId: documentId, page: f.page })
  } else if (f.action === 'report') {
    const report = (await getDocumentRerun(documentId).catch(() => null))?.report ?? null
    // A re-run stopped before its end has no report to open: its page says so.
    if (report?.finished_at) openRerunReport({ name, finishedAt: report.finished_at, outcomes: report.outcomes })
    else open(documentId)
  } else if (f.action === 'mark') {
    open(documentId)
    void startMarking(documentId)
  } else {
    open(documentId)
    showOnPage({ docId: documentId, block: f.action === 'check' ? 'doc-textcheck' : 'doc-found' })
  }
}
