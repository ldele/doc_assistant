// Thin client for marking a paper's reference list (apps/api/routers/library/reference_list.py).

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { PageEntries, PagePress, TriedList } from '../types/referenceList'

const at = (id: string): string => `${API_BASE}/api/library/documents/${encodeURIComponent(id)}/reference-list`

function sent(method: string, body: object): RequestInit {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

/** What can be pressed on a page. `page` null: the one the list seems to start on; `columns` null:
 *  as many as the app sees. */
export async function getPageEntries(id: string, page: number | null, columns: number | null): Promise<PageEntries> {
  const q = new URLSearchParams()
  if (page !== null) q.set('page', String(page))
  if (columns !== null) q.set('columns', String(columns))
  const r = await apiFetch(`${at(id)}/entries?${q.toString()}`)
  if (!r.ok) throw new Error(await errorDetail(r, 'reading this page'))
  return (await r.json()) as PageEntries
}

/** The list between two entries. Keeps nothing. */
export async function tryReferenceList(
  id: string,
  first: PagePress,
  last: PagePress,
  columns: number | null,
): Promise<TriedList> {
  const r = await apiFetch(`${at(id)}/try`, sent('POST', { first, last, columns }))
  if (!r.ok) throw new Error(await errorDetail(r, 'reading the list'))
  return (await r.json()) as TriedList
}

export async function keepReferenceList(id: string, first: PagePress, last: PagePress, columns: number): Promise<void> {
  const r = await apiFetch(at(id), sent('PUT', { first, last, columns }))
  if (!r.ok) throw new Error(await errorDetail(r, 'keeping this list'))
}

/** Forget the place, and read the references as for any other paper. */
export async function useOwnReferenceList(id: string): Promise<void> {
  const r = await apiFetch(at(id), { method: 'DELETE' })
  if (!r.ok) throw new Error(await errorDetail(r, 'going back to the app’s own list'))
}
