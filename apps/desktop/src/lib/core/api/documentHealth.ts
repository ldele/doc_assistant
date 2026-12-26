// Thin client for the check behind *healthy* (apps/api/routers/library/document_health.py).

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { DocumentHealthReply, FlaggedHealth } from '../types/documentHealth'

/** One document's check with its reasons; null for a document that is gone (404). */
export async function getDocumentHealth(id: string): Promise<DocumentHealthReply | null> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(id)}/health`)
  if (r.status === 404) return null
  if (!r.ok) throw new Error(await errorDetail(r, 'the text check'))
  return (await r.json()) as DocumentHealthReply
}

/** What the words mean, and the flagged documents of the library or of one folder. */
export async function getFlaggedHealth(folderId: string | null = null): Promise<FlaggedHealth> {
  const query = folderId ? `?folder_id=${encodeURIComponent(folderId)}` : ''
  const r = await apiFetch(`${API_BASE}/api/library/flagged${query}`)
  if (!r.ok) throw new Error(await errorDetail(r, 'the flagged documents'))
  return (await r.json()) as FlaggedHealth
}
