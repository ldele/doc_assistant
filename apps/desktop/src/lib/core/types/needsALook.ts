// *Needs a look* and the older documents (ROADMAP 127). Mirrors apps/api/models/needs_a_look.py.

export type LookAction = 'pages' | 'metadata' | 'report' | 'check' | 'health' | 'mark'

export interface LookFinding {
  kind: string
  /** What is wrong, then what it changes in an answer. */
  text: string
  effect: string
  action: LookAction
  /** Names what was found: *It's fine* is about this one, and a changed finding is a new one. */
  finding: string
  page: number | null
}

export interface LookedDocument {
  document_id: string
  findings: LookFinding[]
}

/** A title, authors or a year that is missing or does not read right. */
export interface FieldCheck {
  field: 'title' | 'authors' | 'year'
  missing: boolean
  /** The mark beside the value. */
  label: string
  /** With `kind`, names it for *It's fine*, as a finding's do. */
  kind: string
  finding: string
}

export interface NeedsALook {
  documents: LookedDocument[]
  metadata: { document_id: string; fields: FieldCheck[] }[]
  /** Documents an older version of the app read. */
  older: number
  /** Names the offer to read them again: this version, this library. *Not now* is kept under it. */
  offer: string
}
