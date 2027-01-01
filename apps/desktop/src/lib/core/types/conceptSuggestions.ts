// Wire types of the suggested concepts (ADR-080) and a concept's mentions (ADR-059); pairs with
// apps/api/models/concept_suggestions.py.

export type SuggestionSource = 'shared' | 'spelled_out' | 'named_by_paper'
export type SuggestionAnswer = 'taken' | 'not_concept'

export interface ConceptSuggestion {
  key: string
  label: string
  sources: SuggestionSource[]
  document_ids: string[]
  titles: number
  short_forms: string[]
  evidence: { document_id: string; chunk_key: string; sentence: string }[]
  /** Set when the vocabulary already holds it as a term: taking it on promotes that one. */
  term_id: string | null
}
export interface AnsweredSuggestion {
  key: string
  label: string
  answer: SuggestionAnswer
}
export interface ConceptSuggestionList {
  /** `null` until someone has looked for concepts in this library. */
  built_at: string | null
  waiting: ConceptSuggestion[]
  answered: AnsweredSuggestion[]
  /** Documents the library gained since the list was made. */
  n_documents_added?: number
}
export interface SuggestionRunStatus {
  state: 'idle' | 'running' | 'done' | 'error'
  message: string | null
}

export type MentionRole = 'counts' | 'proposes' | 'apart'
export interface MentionPlace {
  chunk_key: string
  role: MentionRole
  how: string
  before: string
  text: string
  after: string
  detail: string
  other_label: string | null
}
export interface DocumentMentions {
  document_id: string
  counted: number
  proposed: number
  apart: number
  /** May hold fewer places than the three counts add up to. */
  places: MentionPlace[]
}
export interface ConceptMentions {
  concept_id: string
  label: string
  documents: DocumentMentions[]
  found: { role: MentionRole; how: string; places: number }[]
  offset: number
  page_size: number
  documents_using: number
  /** The search index is not built, so nothing was read: not the same as nothing found. */
  index_missing: boolean
}
