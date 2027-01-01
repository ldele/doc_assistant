// Thin client for the suggested concepts (ADR-080) and a concept's mentions (ADR-059). Pairs with
// apps/api/routers/concept_suggestions.py. No model, nothing sent anywhere.

import { API_BASE, apiFetch, errorDetail } from './_base'
import type {
  ConceptMentions,
  ConceptSuggestionList,
  SuggestionAnswer,
  SuggestionRunStatus,
} from '../types'

export async function getConceptSuggestions(): Promise<ConceptSuggestionList> {
  const r = await apiFetch(`${API_BASE}/api/concepts/suggestions`)
  if (!r.ok) throw new Error(await errorDetail(r, 'suggested concepts'))
  return (await r.json()) as ConceptSuggestionList
}
/** Start looking (202); poll getSuggestionRun until it is done. */
export async function buildConceptSuggestions(): Promise<SuggestionRunStatus> {
  const r = await apiFetch(`${API_BASE}/api/concepts/suggestions/build`, { method: 'POST' })
  if (!r.ok) throw new Error(await errorDetail(r, 'look for concepts'))
  return (await r.json()) as SuggestionRunStatus
}
export async function getSuggestionRun(): Promise<SuggestionRunStatus> {
  const r = await apiFetch(`${API_BASE}/api/concepts/suggestions/build/status`)
  if (!r.ok) throw new Error(await errorDetail(r, 'look for concepts'))
  return (await r.json()) as SuggestionRunStatus
}
/** `null` takes the answer back. */
export async function answerSuggestion(key: string, answer: SuggestionAnswer | null): Promise<void> {
  const r = await apiFetch(`${API_BASE}/api/concepts/suggestions/answer`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ key, answer }),
  })
  if (!r.ok) throw new Error(await errorDetail(r, 'answer a suggestion'))
}
/** One page of the documents that use a concept, each with the places that mention it. */
export async function getConceptMentions(conceptId: string, offset: number): Promise<ConceptMentions> {
  const r = await apiFetch(
    `${API_BASE}/api/concepts/${encodeURIComponent(conceptId)}/mentions?offset=${offset}`,
  )
  if (!r.ok) throw new Error(await errorDetail(r, 'mentions'))
  return (await r.json()) as ConceptMentions
}
