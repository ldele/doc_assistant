// What *healthy* means, and why a document is or is not (ROADMAP 121): what the document page and
// the Library's Summary print around the backend's own sentences. Pure, tested under node:test.

import type { DocumentHealth } from '../core/types/documentHealth.ts'

/** The verdicts in the order they are explained. */
export const VERDICTS = ['healthy', 'marginal', 'broken'] as const

/** The line that names the verdict: the word, what it means, and any gap between then and now. */
export function verdictLine(h: DocumentHealth, meanings: Record<string, string>): string {
  if (h.status === null) {
    return h.now === null
      ? 'Not checked when this document was indexed.'
      : `Not checked when this document was indexed. Checked now, it is ${h.now}. ${meanings[h.now] ?? ''}`.trim()
  }
  const line = `This document is ${h.status}. ${meanings[h.status] ?? ''}`.trim()
  // The rules can change between two versions; the word the other screens show is the kept one.
  return h.now !== null && h.now !== h.status ? `${line} Checked again now, it is ${h.now}.` : line
}

/** What the list of reasons is called: a healthy document can have some, and stays healthy. */
export function reasonsLead(h: DocumentHealth): string | null {
  if (h.now === null) return 'Its passages could not be read just now, so the reasons are not known.'
  if (h.reasons.length === 0) return null
  return h.now === 'healthy' ? 'Noted, without changing the result:' : 'Why:'
}

/** "Measured: about 4,571 characters of text per page; 81 passages of about 621 characters." */
export function measuredLine(h: DocumentHealth): string | null {
  return h.measured.length === 0 ? null : `Measured: ${h.measured.join('; ')}.`
}

/** One flagged document in the Summary: its word, then why, or why that is not known. */
export function flaggedLine(h: DocumentHealth): string {
  const status = h.status ?? 'not checked'
  const word = `${status[0].toUpperCase()}${status.slice(1)}.`
  if (h.now === null) return `${word} Its passages could not be read just now, so the reasons are not known.`
  const again = h.now === h.status ? '' : `Checked again now, it is ${h.now}.`
  return [word, ...h.reasons, again].filter(Boolean).join(' ')
}

/** Under the flagged list: what it leaves out, or null when it shows them all. */
export function flaggedRest(total: number, shown: number): string | null {
  if (total <= shown) return null
  return `${(total - shown).toLocaleString('en-US')} more, the broken ones first. The row above lists them all.`
}
