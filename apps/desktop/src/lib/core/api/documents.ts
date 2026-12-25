// Thin `documents` client — fetch + parsing only, no business logic.
// Pairs with apps/api/routers/sources.py (AD2).

import { API_BASE, apiFetch, errorDetail } from './_base'
import type { Accepts, CatalogueScan, InspectResponse } from '../types/documents'

/** What an add accepts — formats and the enforced limits — for the uploader to state up front. */
export async function getAccepts(): Promise<Accepts> {
  const r = await apiFetch(`${API_BASE}/api/documents/accepts`)
  if (!r.ok) throw new Error(await errorDetail(r, 'read accepted formats'))
  return (await r.json()) as Accepts
}

/**
 * Ask what would happen to each candidate path. **Mutates nothing** — inspect and apply are two
 * endpoints precisely so that stays true (spec constraint 2).
 *
 * Directories are sent as-is: the server expands them, because the recursion rule belongs with
 * `registry.scan_sources` rather than in a second implementation here.
 */
export async function inspectDocuments(paths: string[]): Promise<InspectResponse> {
  const r = await apiFetch(`${API_BASE}/api/documents/inspect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paths }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'inspect documents'))
  return (await r.json()) as InspectResponse
}

/**
 * ADR-046 placement, **both modes built since AD3b**. `copy` puts the file in the Provenote
 * folder and the app owns it; `reference` registers it where it already lives and the app must
 * never delete it.
 */
export type AddMode = 'copy' | 'reference'

export interface AddOutcome {
  path: string
  name: string
  ok: boolean
  /** Where it landed, relative to its own root — for display. */
  rel_path: string | null
  /**
   * The identifier to send back for undo or indexing. Since AD3b a bare `rel_path` no longer
   * identifies a row: two roots may hold the same relative path, so always round-trip this.
   */
  key: string | null
  error: string | null
  /** The library already held this very file, without a document: it was used as it was, not
   *  copied. Undo takes back its document and leaves the file. */
  already_there: boolean
}

export interface AddResult {
  added: AddOutcome[]
  failed: AddOutcome | null
  /** Files after the failure. They were never touched — not skipped by choice. */
  not_attempted: string[]
  stopped_early: boolean
}

/**
 * Copy the chosen files into the library folder and register them. **Does not index** — that is
 * a separate call to `/api/ingest` with an explicit `paths` list, so the system has one ingest
 * path rather than two.
 *
 * 409 while an ingest is running.
 */
export async function addDocuments(
  paths: string[],
  mode: AddMode = 'copy',
  referenceRoots: string[] = [],
): Promise<AddResult> {
  const r = await apiFetch(`${API_BASE}/api/documents/add`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paths, mode, reference_roots: referenceRoots }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'add documents'))
  return (await r.json()) as AddResult
}

/**
 * Reverse a just-completed add. Drops the registry rows; deletes the file **only** when the app
 * made the copy itself — a referenced original is never touched.
 *
 * Takes the outcomes the add reported: each one's `key`, and whether the library already had it.
 */
export async function undoAddDocuments(added: AddOutcome[]): Promise<number> {
  const keys = (there: boolean): string[] =>
    added.filter((o) => o.already_there === there).flatMap((o) => (o.key ? [o.key] : []))
  const r = await apiFetch(`${API_BASE}/api/documents/undo-add`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ rel_paths: keys(false), already_there: keys(true) }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'undo add'))
  return ((await r.json()) as { undone: number }).undone
}

/** Index exactly these paths through the existing ingest endpoint (spec constraint 4). */
export async function indexPaths(paths: string[]): Promise<void> {
  const r = await apiFetch(`${API_BASE}/api/ingest`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paths }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'index documents'))
}

/**
 * Read the user's Zotero library and get back the files in it. **Stages nothing and adds
 * nothing** — the paths go through the same review sheet as a drag-and-drop, so the duplicate
 * check and the copy-or-reference choice are the ones the user already knows.
 *
 * `baseDir` is Zotero's *Linked Attachment Base Directory*, for the files it links from there.
 * `dataDir` null means "look where Zotero puts it" (`~/Zotero`). A 404 here is the ordinary
 * "no library there" answer, not a fault — its detail is a sentence written for the user.
 */
export async function scanZoteroLibrary(
  dataDir: string | null = null,
  baseDir: string | null = null,
): Promise<CatalogueScan> {
  const r = await apiFetch(`${API_BASE}/api/catalogue/zotero/scan`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data_dir: dataDir, base_dir: baseDir }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'read the Zotero library'))
  return (await r.json()) as CatalogueScan
}
