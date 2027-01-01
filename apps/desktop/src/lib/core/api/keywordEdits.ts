// Thin client for the keywords a person edits (apps/api/routers/library/keyword_edits.py).

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { KeywordAdded, PaperKeywords } from '../types/keywordEdits'

const at = (id: string): string => `${API_BASE}/api/library/documents/${encodeURIComponent(id)}/keywords`

function post(body: object): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

export async function getPaperKeywords(id: string): Promise<PaperKeywords> {
  const r = await apiFetch(at(id))
  if (!r.ok) throw new Error(await errorDetail(r, 'reading the keywords'))
  return (await r.json()) as PaperKeywords
}

/** Put one word on one paper or several. */
export async function addKeyword(word: string, ids: string[]): Promise<KeywordAdded> {
  const r = await apiFetch(`${API_BASE}/api/library/keywords`, post({ word, document_ids: ids }))
  if (!r.ok) throw new Error(await errorDetail(r, 'adding the keyword'))
  return (await r.json()) as KeywordAdded
}

export async function removeKeyword(id: string, word: string): Promise<PaperKeywords> {
  const r = await apiFetch(`${at(id)}/remove`, post({ word }))
  if (!r.ok) throw new Error(await errorDetail(r, 'removing the keyword'))
  return (await r.json()) as PaperKeywords
}

export async function putBackKeyword(id: string, word: string): Promise<PaperKeywords> {
  const r = await apiFetch(`${at(id)}/put-back`, post({ word }))
  if (!r.ok) throw new Error(await errorDetail(r, 'putting the keyword back'))
  return (await r.json()) as PaperKeywords
}
