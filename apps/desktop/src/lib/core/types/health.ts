// TypeScript mirror of `/api/health`: a 200 with the open library's facts
// (apps/api/routers/health.py), or, until a library is open, a 503 whose body says how far the
// engine has got (`Opening.health`, apps/api/start.py). A change there and here belong in the same
// commit (apps/desktop/CLAUDE.md).

import type { LibraryFault } from './repair'

export interface Health {
  status: string
  /** Documents in the library; `null` when they could not be counted. */
  document_count: number | null
  chunk_count: number
  model: string
  /** Where an answer's text goes: worked out per model, a pinned reviewer included. */
  text_reach: 'this_computer' | 'local_network' | 'elsewhere'
  /** The host it goes to; empty when the address could not be read. */
  text_host: string
  /** The same as one sentence, the one Provider & model shows. */
  text_sentence: string
  embedding_model: string
  version: string
  /** Whether the request carried this launch's token; null for an engine started without one. */
  this_launch: boolean | null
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
  /** Which of the five faults it is (ADR-062 choice 4); `null` when it could not be sorted. */
  fault: LibraryFault | null
  /** Why the library could not be opened, as one sentence; `null` while it is opening. */
  reason: string | null
  model: string
  embedding_model: string
  version: string
  this_launch: boolean | null
}
