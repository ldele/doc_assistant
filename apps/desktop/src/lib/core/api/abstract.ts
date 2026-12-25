// Thin `abstract` client for the desktop API: fetch + parsing only, no business logic.
// Pairs with apps/api/routers/library/abstract.py and apps/api/models/abstract.py.

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { DocumentAbstract } from '../types/abstract'

/** What a document says it is about. `null` for an unknown document (a 404). */
export async function getDocumentAbstract(docId: string): Promise<DocumentAbstract | null> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(docId)}/abstract`)
  if (r.status === 404) return null
  if (!r.ok) throw new Error(await errorDetail(r, 'read the abstract'))
  return (await r.json()) as DocumentAbstract
}
