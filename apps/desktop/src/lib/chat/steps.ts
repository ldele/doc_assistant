// What the app says while an answer is prepared: one line that follows the turn's steps.
//
// The engine sends what it is doing (`step` events: reading, searching, found, checking); the words
// are here. The line is advisory, so a step this window does not know, or cannot read, leaves the
// line as it was rather than stopping the answer.

import type { LibraryDocument, TurnStep } from '../core/types'

/** One `step` event's data, or `null` when it is not a step this window knows. */
export function readStep(data: string): TurnStep | null {
  try {
    const raw = JSON.parse(data) as Partial<TurnStep> | null
    if (!raw || !(raw.phase && Object.hasOwn(LINES, raw.phase))) return null
    return {
      name: raw.name ?? '',
      status: raw.status ?? '',
      phase: raw.phase,
      scope_documents: raw.scope_documents ?? null,
      passages: raw.passages ?? null,
      documents: raw.documents ?? [],
      little: raw.little ?? false,
    }
  } catch {
    return null
  }
}

function count(n: number, one: string): string {
  return `${n.toLocaleString('en-US')} ${one}${n === 1 ? '' : 's'}`
}

const LINES: Record<string, (s: TurnStep, libraryCount: number) => string> = {
  reading: () => 'Reading the question with the chat so far…',
  searching: (s, libraryCount) => {
    const n = s.scope_documents ?? libraryCount
    return n > 0 ? `Searching ${count(n, 'document')}…` : 'Searching…'
  },
  found: (s) => {
    const n = s.passages ?? 0
    if (n === 0) return 'Found no passages'
    const where = s.documents.length > 0 ? ` in ${count(s.documents.length, 'document')}` : ''
    return `Found ${count(n, 'passage')}${where}, writing the answer…`
  },
  checking: () => 'Checking the claims…',
}

/** The line for a turn's latest step; before the first one, the question is on its way. */
export function stepLine(step: TurnStep | null, libraryCount: number): string {
  if (!step?.phase) return 'Sending the question…'
  return LINES[step.phase](step, libraryCount)
}

/** Whether the line is shown: until the first word, then again once the last one is in. While the
 *  answer is being written, the words themselves say so. */
export function showsStep(step: TurnStep | null, answer: string): boolean {
  return answer === '' || step?.phase === 'checking'
}

export interface FoundRow {
  key: string
  label: string
  passages: string
}

/** The documents found, as the Library names them: something to read before the first word. */
export function foundRows(step: TurnStep | null, documents: LibraryDocument[]): FoundRow[] {
  if (step?.phase !== 'found') return []
  const titles = new Map(documents.map((d) => [d.id, d.title]))
  return step.documents.map((d) => ({
    key: d.document_id ?? d.filename,
    label: (d.document_id && titles.get(d.document_id)) || d.filename,
    passages: count(d.passages, 'passage'),
  }))
}
