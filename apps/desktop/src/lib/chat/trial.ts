// The trial settings in force (ADR-010: they end when the app restarts), said above the question box
// so a changed setting is never a surprise. Pure, so `node:test` runs it (trial.test.ts).
//
// An override holds a difference from the defaults only: *Settings › Retrieval* writes `null` when a
// control is put back where it was, so a set value is a real change.
import type { RagOverrides } from '../core/types'

const set = <T>(v: T | null | undefined): v is T => v !== null && v !== undefined

/** Each change in a few words, in the order Settings lists them. */
export function trialParts(o: RagOverrides): string[] {
  const parts: string[] = []
  if (set(o.top_k)) parts.push(`${o.top_k} ${o.top_k === 1 ? 'passage' : 'passages'} per answer`)
  if (set(o.synthesis_mode)) {
    parts.push(o.synthesis_mode === 'human' ? 'passages only, no written answer' : 'written answers')
  }
  if (set(o.use_multi_query)) {
    parts.push(o.use_multi_query ? 'also searching reworded questions' : 'no reworded questions')
  }
  if (set(o.reviewer_evidence_chars)) {
    parts.push(`the reviewer reads ${o.reviewer_evidence_chars.toLocaleString('en-US')} characters`)
  }
  if (set(o.epistemics_markers_enabled)) {
    parts.push(`contested and superseded chips ${o.epistemics_markers_enabled ? 'on' : 'off'}`)
  }
  return parts
}

/** Only these two change which passages are found, so only they have something to compare. */
export function changesSearch(o: RagOverrides): boolean {
  return set(o.top_k) || set(o.use_multi_query)
}

/** What a control writes: nothing when it is back at its default. */
export function difference<T>(value: T, fallback: T): T | null {
  return value === fallback ? null : value
}
