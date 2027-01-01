// Thin `library` client for the desktop API — fetch + parsing only, no business logic.
// Pairs with apps/api/routers/library.py and apps/api/models/library.py; see
// docs/architecture.md, section "apps/ — the domain spine".

import { API_BASE, apiFetch, errorDetail } from './_base'
import type {
  DocKind,
  DocumentRerun,
  ChunkContext,
  ChunkLocation,
  CloseDocument,
  ContentsLine,
  PassagePlace,
  DocReferences,
  LibraryDocumentFigures,
  LibraryDocument,
  LibraryDocumentChunks,
  MissingFiles,
  ReingestOptions,
  SourceDocumentView,
} from '../types'

/** List ingested documents for the Library browser (feature-library-browser.md, read-only). */
export async function listLibraryDocuments(): Promise<LibraryDocument[]> {
  const r = await apiFetch(`${API_BASE}/api/library/documents`)
  if (!r.ok) throw new Error(`library documents failed: ${r.status}`)
  return (await r.json()) as LibraryDocument[]
}
/** The documents closest in meaning to a few words, the closest first (ROADMAP 58). */
export async function closestDocuments(text: string, signal: AbortSignal): Promise<CloseDocument[]> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/by-meaning`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal,
  })
  if (!r.ok) throw new Error(`search by meaning failed: ${r.status}`)
  return (await r.json()) as CloseDocument[]
}
/** One document's chunks grouped into parent blocks (each expandable to its children). 404 unknown. */
export async function getLibraryDocument(docId: string): Promise<LibraryDocumentChunks> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(docId)}`)
  if (!r.ok) throw new Error(`library document failed: ${r.status}`)
  return (await r.json()) as LibraryDocumentChunks
}
/** Set a document's user metadata overrides (title/authors/year/kind). The editor sends the whole form;
 *  each effective value blank/equal-to-default clears that field's override (ADR-013). */
export async function updateDocumentMeta(
  docId: string,
  patch: { title?: string; authors?: string; year?: number | null; kind?: DocKind | null },
): Promise<void> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(docId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  })
  if (!r.ok) throw new Error(`update document metadata failed: ${r.status}`)
}
/** Reset a document's metadata to the auto-extracted defaults (drop the override). */
export async function resetDocumentMeta(docId: string): Promise<void> {
  const r = await apiFetch(
    `${API_BASE}/api/library/documents/${encodeURIComponent(docId)}/reset-metadata`,
    { method: 'POST' },
  )
  if (!r.ok) throw new Error(`reset document metadata failed: ${r.status}`)
}
/** The documents whose file is not where the library expects it, by id. Reads the disk, so it is
 *  asked beside the list, not with it. */
export async function listMissingFiles(): Promise<MissingFiles> {
  const r = await apiFetch(`${API_BASE}/api/library/missing-files`)
  if (!r.ok) throw new Error(`list missing files failed: ${r.status}`)
  return (await r.json()) as MissingFiles
}
/** Reveal a document's source file in the OS file manager (local desktop action). 404 if the file
 *  can't be located (moved/deleted since ingest). */
export async function revealDocument(docId: string): Promise<void> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(docId)}/reveal`, {
    method: 'POST',
  })
  if (!r.ok) throw new Error(`reveal document failed: ${r.status}`)
}
export interface DeleteResult {
  filename: string
  trashed_file: boolean
  chunks_removed: number
}
/** Safe-delete a document: source file → Recycle Bin, then drop its DB row + index chunks
 *  (ADR-014). Throws on failure (e.g. 409 when the file couldn't be moved to the Recycle Bin). */
/**
 * Remove a document from the library; bin its source file only if `deleteFile` is true.
 *
 * Defaults to the safe branch, matching the server (ADR-046 §2 amended ADR-014, which used to bin
 * the source unconditionally). The caller is asserting it showed the user the real path before
 * passing true — `getSourceDocumentView`'s `path` is the file the delete bins, so it can.
 */
export async function deleteDocument(docId: string, deleteFile = false): Promise<DeleteResult> {
  const q = deleteFile ? '?delete_file=true' : ''
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(docId)}${q}`, {
    method: 'DELETE',
  })
  if (!r.ok) throw new Error(`delete document failed: ${r.status}`)
  return (await r.json()) as DeleteResult
}

// Folders (ADR-025 F1, docs/specs/feature-corpus-folders.md). Manual Library organisation over
// the previously dormant Folder schema. Since F2 a folder can also scope a chat turn's
// retrieval — see `streamChat`'s `scopeFolderId`.

/** One document's figures (Library L1b) — a pure sidecar read, separate from its text chunks.
 *  404 for an unknown document; a document with no figures returns an empty list. */
export async function getDocumentFigures(docId: string): Promise<LibraryDocumentFigures> {
  const r = await apiFetch(
    `${API_BASE}/api/library/documents/${encodeURIComponent(docId)}/figures`,
  )
  if (!r.ok) throw new Error(`document figures failed: ${r.status}`)
  return (await r.json()) as LibraryDocumentFigures
}

/** One document's reference list — the paper's own bibliography, including the entries that
 *  resolved to nothing. 404 for an unknown document; never-extracted references come back as
 *  an empty list. */
export async function getDocumentReferences(docId: string): Promise<DocReferences> {
  const r = await apiFetch(
    `${API_BASE}/api/library/documents/${encodeURIComponent(docId)}/references`,
  )
  if (!r.ok) throw new Error(`document references failed: ${r.status}`)
  return (await r.json()) as DocReferences
}

/** What a re-run can do, and what it declines to do (ADR-048). */
export async function getReingestOptions(): Promise<ReingestOptions> {
  const r = await apiFetch(`${API_BASE}/api/library/reingest/options`)
  if (!r.ok) throw new Error(await errorDetail(r, 'load re-run options'))
  return (await r.json()) as ReingestOptions
}

/** Start a re-run. One document is ROADMAP 20; a selection is 21 — same call either way.
 *  202 + poll, like every other background job here. */
export async function startReingest(documentIds: string[], parts: string[]): Promise<void> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/reingest`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ document_ids: documentIds, parts }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'start the re-run'))
}

/** Where one document's re-run stands, and the report of its last one. */
export async function getDocumentRerun(id: string): Promise<DocumentRerun> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(id)}/rerun`)
  if (!r.ok) throw new Error(await errorDetail(r, 'read the re-run'))
  return (await r.json()) as DocumentRerun
}

/** Where a cited chunk sits in its source. `null` when it cannot be placed (a 404) — an
 *  unresolved span or a cache that is gone. Never an approximation. */
export async function getChunkContext(chunkKey: string, window = 700): Promise<ChunkContext | null> {
  const r = await apiFetch(
    `${API_BASE}/api/library/chunk-context?key=${encodeURIComponent(chunkKey)}&window=${window}`,
  )
  if (r.status === 404) return null
  if (!r.ok) throw new Error(await errorDetail(r, 'locate this passage'))
  return (await r.json()) as ChunkContext
}

/** Whether a document's own file can be shown, and how big it is (ROADMAP 18).
 *  `null` only for an unknown document (a 404). A file that has moved comes back as a normal
 *  answer carrying `available: false` and a reason — see ADR-050 D4. */
export async function getSourceDocumentView(documentId: string): Promise<SourceDocumentView | null> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(documentId)}/source`)
  if (r.status === 404) return null
  if (!r.ok) throw new Error(await errorDetail(r, 'open this document'))
  return (await r.json()) as SourceDocumentView
}

/** The contents the PDF itself carries; empty when it has none. */
export async function getSourceContents(documentId: string): Promise<ContentsLine[]> {
  const r = await apiFetch(`${API_BASE}/api/library/documents/${encodeURIComponent(documentId)}/contents`)
  if (!r.ok) throw new Error(await errorDetail(r, 'reading the contents'))
  return (await r.json()) as ContentsLine[]
}

/** The URL of one rendered page. Set as an `<img src>` — the browser does the fetching, so a
 *  page that fails renders the img's own error state and the pane reads `available` for the why. */
export function sourcePageUrl(
  documentId: string,
  page: number,
  dpi = 0,
  clip: number[] | null = null,
): string {
  const base = `${API_BASE}/api/library/documents/${encodeURIComponent(documentId)}/page/${page}`
  // Omitted rather than sent as the default, so the common URL stays stable and cacheable.
  const params: string[] = []
  if (dpi > 0) params.push(`dpi=${Math.round(dpi)}`)
  // A part of the page only: a letter-spaced run's crop (ADR-056 point 9), x0,y0,x1,y1 in points.
  if (clip && clip.length === 4) params.push(`clip=${clip.map((v) => v.toFixed(1)).join(',')}`)
  return params.length ? `${base}?${params.join('&')}` : base
}

/** Where a cited chunk is — its document, and its page when one can be said.
 *  `null` only for a key the chunk store does not know (a 404). A known chunk that cannot be
 *  *placed* comes back with `page: null`, and the viewer opens at page 1 claiming nothing. */
export async function locateChunk(chunkKey: string): Promise<ChunkLocation | null> {
  const r = await apiFetch(`${API_BASE}/api/library/chunk-page?key=${encodeURIComponent(chunkKey)}`)
  if (!r.ok) return null
  return (await r.json()) as ChunkLocation
}

/** Where a cited passage is printed, page by page, to mark on the page's picture (ROADMAP 24).
 *  `null` only for a key the chunk store does not know (a 404). */
export async function getPassagePlace(chunkKey: string): Promise<PassagePlace | null> {
  const r = await apiFetch(`${API_BASE}/api/library/passage-place?key=${encodeURIComponent(chunkKey)}`)
  if (r.status === 404) return null
  if (!r.ok) throw new Error(`passage-place: ${r.status}`)
  return (await r.json()) as PassagePlace
}
