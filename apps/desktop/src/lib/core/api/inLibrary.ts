// Thin client for *In your library?* (apps/api/routers/library/in_library.py).

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { InLibrary } from '../types/inLibrary'

/** Whether the library covers what was typed, with the nearest passages. Calls no model. */
export async function checkInLibrary(question: string): Promise<InLibrary> {
  const r = await apiFetch(`${API_BASE}/api/library/in-library`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'the check'))
  return (await r.json()) as InLibrary
}
