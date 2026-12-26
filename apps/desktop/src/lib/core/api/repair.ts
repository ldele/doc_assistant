// Thin `repair` client for the desktop API: fetch and parsing only.
// Pairs with apps/api/routers/repair.py (ADR-062). A repair itself is the shell's to ask for
// (`restartEngine`, lib/core/tauri.ts): an engine that is up holds the files it moves.

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { RepairState } from '../types'

/** What is wrong with the library and what can be done. Answered in every state of it. */
export async function getRepair(): Promise<RepairState> {
  const r = await apiFetch(`${API_BASE}/api/repair`)
  if (!r.ok) throw new Error(await errorDetail(r, 'repair'))
  return (await r.json()) as RepairState
}

/** Read the whole library for damage. Changes nothing in it. */
export async function checkLibrary(): Promise<RepairState> {
  const r = await apiFetch(`${API_BASE}/api/repair/check`, { method: 'POST' })
  if (!r.ok) throw new Error(await errorDetail(r, 'check the library'))
  return (await r.json()) as RepairState
}

/** Show something a repair set aside in the file manager. */
export async function showSetAside(path: string): Promise<void> {
  const r = await apiFetch(`${API_BASE}/api/repair/show`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'show the folder'))
}

/** Read again every document the library lists and search cannot reach. Returns how many. */
export async function indexUnindexed(): Promise<number> {
  const r = await apiFetch(`${API_BASE}/api/repair/index`, { method: 'POST' })
  if (!r.ok) throw new Error(await errorDetail(r, 'index the documents'))
  return ((await r.json()) as { queued: number }).queued
}
