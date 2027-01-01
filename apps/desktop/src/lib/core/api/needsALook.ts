// Thin client for *Needs a look*, the older documents and *find in this paper*
// (apps/api/routers/library/needs_a_look.py).

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { DocumentFind } from '../types/findInDocument'
import type { PageMark } from '../types/library'
import type { NeedsALook } from '../types/needsALook'

export async function getNeedsALook(): Promise<NeedsALook> {
  const r = await apiFetch(`${API_BASE}/api/library/needs-a-look`)
  if (!r.ok) throw new Error(await errorDetail(r, 'what needs a look'))
  return (await r.json()) as NeedsALook
}

/** *It's fine* on one finding, or its undo (`fine` false). */
export async function settleLook(
  documentId: string,
  f: { kind: string; finding: string },
  fine: boolean,
): Promise<void> {
  const r = await apiFetch(`${API_BASE}/api/library/needs-a-look/settle`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ document_id: documentId, kind: f.kind, finding: f.finding, fine }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'your answer'))
}

/** Put every older document at the end of the indexing list; how many there were. */
export async function readOlderAgain(): Promise<number> {
  const r = await apiFetch(`${API_BASE}/api/library/older/read-again`, { method: 'POST' })
  if (!r.ok) throw new Error(await errorDetail(r, 'the older documents'))
  return ((await r.json()) as { total: number }).total
}

/** Every place of the words in one document; null for one that is gone (404). */
export async function findInDocument(id: string, words: string): Promise<DocumentFind | null> {
  const r = await apiFetch(
    `${API_BASE}/api/library/documents/${encodeURIComponent(id)}/find?q=${encodeURIComponent(words)}`,
  )
  if (r.status === 404) return null
  if (!r.ok) throw new Error(await errorDetail(r, 'the search in this paper'))
  return (await r.json()) as DocumentFind
}

/** The same words on one page's picture; null when that page cannot be shown (404). */
export async function findOnPage(id: string, page: number, words: string): Promise<PageMark | null> {
  const r = await apiFetch(
    `${API_BASE}/api/library/documents/${encodeURIComponent(id)}/find/pages/${page}?q=${encodeURIComponent(words)}`,
  )
  if (r.status === 404) return null
  if (!r.ok) throw new Error(await errorDetail(r, 'the places on this page'))
  return (await r.json()) as PageMark
}
