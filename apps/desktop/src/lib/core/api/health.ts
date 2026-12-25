// Thin `health` client for the desktop API — fetch + parsing only, no business logic.
// Pairs with apps/api/routers/health.py and apps/api/start.py; see
// docs/architecture.md, section "apps/ — the domain spine".

import { API_BASE, apiFetchAsSelf } from './_base'
import type { Health, LibraryOpening } from '../types'

/** The open library's facts, or how far the engine has got with opening it. Throws when nothing
 *  answered on the port. */
export async function getHealth(): Promise<Health | LibraryOpening> {
  const r = await apiFetchAsSelf(`${API_BASE}/api/health`)
  if (r.status === 503) {
    const body = (await r.json()) as LibraryOpening
    if (isOpening(body)) return body
  }
  if (!r.ok) throw new Error(`health failed: ${r.status}`)
  return (await r.json()) as Health
}

export function isOpening(h: Health | LibraryOpening): h is LibraryOpening {
  return h.status === 'starting' || h.status === 'repair'
}
