// Re-run control logic (ADR-048, ROADMAP 20/21) — pure, so it is testable under `node:test`.
//
// The component owns rendering and the fetch; everything here is the arithmetic that decides what
// the control *says*, which is the half worth guarding. The cost statement is the reason the parts
// are separate at all: they differ by four orders of magnitude, so a summary that quietly averaged
// them, or dropped the expensive one, would put the control back to four equivalent checkboxes.

import type { DocumentRerun, LibraryDocument, ReingestOptions, ReingestPart } from '../core/types'

/** What the dialog names when it re-runs one document: its title, else its file name. */
export function rerunLabel(doc: Pick<LibraryDocument, 'title' | 'filename'> | null): string {
  return doc?.title ?? doc?.filename ?? 'This document'
}

/** What the dialog names when it re-runs a selection: "1 document", "12 documents". */
export function selectionLabel(count: number): string {
  return count === 1 ? '1 document' : `${count} documents`
}

/** Selected parts, in registry order — never the order the user happened to click them in.
 *  The backend runs `text` last regardless; the control has to *say* the same order it does. */
export function orderedParts(options: ReingestOptions | null, selected: Set<string>): ReingestPart[] {
  return (options?.parts ?? []).filter((p) => selected.has(p.id))
}

/** Whether the run needs a confirmation rather than a plain button.
 *  True when any chosen part moves document identity — today that is `text` alone. */
export function needsConfirmation(parts: ReingestPart[]): boolean {
  return parts.some((p) => p.moves_identity)
}

/** What this run is about to spend, said before it runs.
 *
 * Deliberately quotes the **most expensive** part rather than summing or averaging: the parts span
 * milliseconds to minutes, so an average is a number that describes none of them, and a user
 * deciding whether to press the button cares about the ceiling. The document count is stated
 * separately because row 21 multiplies it. */
export function costSummary(parts: ReingestPart[], documentCount: number): string {
  if (parts.length === 0) return 'Nothing selected.'
  if (documentCount === 0) return 'No documents selected.'
  const dearest = parts[parts.length - 1] // registry order is cheapest-first
  const docs = documentCount === 1 ? '1 document' : `${documentCount} documents`
  const many = documentCount > 1
  // The cost strings are already whole phrases ('instant', 'about 10 seconds'), so the sentence is
  // built around them rather than prefixed onto them — 'about instant' was the first attempt.
  if (parts.length === 1) {
    return `${docs} · ${dearest.cost}${many ? ' each' : ''}.`
  }
  return `${docs} · the slowest part is ${dearest.cost}${many ? ', each' : ''}.`
}

/** Where a re-run stands, for the document page's line; null when there is nothing to say but
 *  what indexing found. `warn` marks what the reader may want to act on. */
export function rerunLine(r: DocumentRerun | null): { text: string; warn: boolean; busy: boolean } | null {
  const live = r?.live ?? null
  if (live?.state === 'running') {
    return { text: 'Re-running now. You can leave this page.', warn: false, busy: true }
  }
  if (live?.state === 'waiting') {
    const first = live.ahead === 1 ? '1 item runs' : `${live.ahead.toLocaleString('en-US')} items run`
    const text = live.ahead > 0 ? `Re-run waiting in the indexing list: ${first} first.` : 'Re-run starting…'
    return { text, warn: false, busy: true }
  }
  if (live?.state === 'not_started') {
    return { text: 'The re-run did not start: indexing was stopped first.', warn: true, busy: false }
  }
  if (live?.state === 'failed') {
    return { text: `The re-run failed: ${live.detail ?? 'no reason given'}`, warn: true, busy: false }
  }
  const report = r?.report ?? null
  if (report === null) return null
  if (report.finished_at === null) {
    return { text: 'The last re-run did not finish: the app closed during it. Run it again.', warn: true, busy: false }
  }
  const failed = report.outcomes.filter((o) => o.status === 'error').map((o) => o.label)
  if (failed.length > 0) {
    return { text: `The last re-run failed for ${failed.join(', ')}.`, warn: true, busy: false }
  }
  return null
}

/** The word before each line of the report, so the colour never says it alone. */
export function outcomeWord(status: string): string {
  if (status === 'ok') return 'Done'
  return status === 'skipped' ? 'Skipped' : 'Failed'
}

/** Which blocks of the document page a finished re-run may have changed: they are read again. */
export function changedBlocks(parts: string[]): { figures: boolean; references: boolean; chunks: boolean } {
  const text = parts.includes('text')
  return {
    figures: text || parts.includes('figures') || parts.includes('crops'),
    references: text || parts.includes('references'),
    // A figure's description is a passage, so the figures part can change them too.
    chunks: text || parts.includes('figures'),
  }
}
