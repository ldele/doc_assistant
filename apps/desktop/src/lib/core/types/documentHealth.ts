// The check behind *healthy*, *marginal* and *broken*. Mirrors apps/api/models/document_health.py;
// every sentence is the backend's (`doc_assistant.ingest.health`).

export interface DocumentHealth {
  document_id: string
  name: string
  /** The verdict kept when the document was indexed; null when it was never checked. */
  status: string | null
  /** What the same passages give today; null when they could not be read. */
  now: string | null
  reasons: string[]
  measured: string[]
}

export interface HealthWords {
  about: string
  meanings: Record<string, string>
}

export interface DocumentHealthReply {
  words: HealthWords
  health: DocumentHealth
}

export interface FlaggedHealth {
  words: HealthWords
  total: number
  shown: DocumentHealth[]
}
