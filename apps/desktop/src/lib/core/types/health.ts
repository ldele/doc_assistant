// TypeScript mirror of `/api/health`: a 200 with the open library's facts
// (apps/api/routers/health.py), or, until a library is open, a 503 whose body says how far the
// engine has got (`Opening.health`, apps/api/start.py). A change there and here belong in the same
// commit (apps/desktop/CLAUDE.md).

export interface Health {
  status: string
  chunk_count: number
  model: string
  embedding_model: string
  version: string
}

/** The engine answers, and the library is not open: still opening, or it could not be opened.
 *  Provider setup and the update check work in both. */
export interface LibraryOpening {
  status: 'starting' | 'repair'
  /** What it is doing (*loading the search tools*), or was when it failed. */
  stage: string
  /** Since the engine started. */
  seconds: number
  part: 'search tools' | 'database' | 'search index' | null
  /** Why the library could not be opened, as one sentence; `null` while it is opening. */
  reason: string | null
  model: string
  embedding_model: string
  version: string
}
