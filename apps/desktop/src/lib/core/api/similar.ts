// Thin `similar` client for the desktop API: fetch and parsing only.
// Pairs with apps/api/routers/library/documents.py and apps/api/models/similar.py.

import { API_BASE, apiFetch } from './_base'
import type { SimilarPapers } from '../types'

/** The papers that stand out as similar to one paper, closest first (ADR-080). */
export async function getSimilarPapers(docId: string): Promise<SimilarPapers> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(docId)}/similar`)
  if (!r.ok) throw new Error(`similar papers failed: ${r.status}`)
  return (await r.json()) as SimilarPapers
}
